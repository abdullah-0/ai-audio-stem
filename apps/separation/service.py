"""Orchestration for the separation feature: dispatch, the job pipeline, downloads."""

import asyncio
import io
import logging
import shutil
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from apps.separation import dsp
from apps.separation.dsp import (
    enhance_stem,
    get_model_and_device,
    load_audio,
    separate_sources,
    split_drums,
)
from apps.separation.jobs import JobManager, ModelState
from apps.separation.schemas import JobStatus
from core.config import get_settings

logger = logging.getLogger(__name__)

# The full POC stem set, in display order: vocals, the drum kit (full + kick/snare/hi-hats),
# bass, the two instruments (guitar/piano), and the residual.
FULL_STEM_ORDER = ["vocals", "drums", "kick", "snare", "hihats", "bass", "guitar", "piano", "other"]
# Stems that get the full restoration chain. The drum sub-stems are band-split products;
# further tonal processing smears their transients, so they are only peak-normalized.
ENHANCE_STEMS = frozenset({"vocals", "drums", "bass", "guitar", "piano", "other"})
MIN_REFERENCE_SAMPLES = 4096  # enough for a meaningful average spectrum


def prewarm_model(model_state: ModelState) -> None:
    """Download (first run) and load the model into memory, recording progress on model_state.

    Runs once on startup in a daemon thread so the server is responsive immediately and the
    upload page can show a 'preparing model' banner while the ~324 MB weights download. The
    upload stays gated until this sets ready=True.
    """
    try:
        if dsp.weights_cached():
            model_state.update(status="Loading model into memory…")
        else:
            model_state.update(
                status=(
                    f"Downloading model weights (one-time, ~{dsp.WEIGHTS_MB} MB). "
                    "Please wait, this can take several minutes…"
                )
            )
        _, device = get_model_and_device()  # htdemucs_ft: vocals / drums / bass / other
        get_model_and_device(get_settings().instruments_model)  # htdemucs_6s: guitar / piano
        model_state.update(ready=True, device=device, status="Model ready", error=None)
        logger.info("model.prewarm.ready device=%s", device)
    # Startup boundary: record the failure for the UI instead of crashing the thread.
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        model_state.update(
            ready=False,
            error=message,
            status=f"Model could not be loaded ({message}). Check your internet connection "
            "and restart the server.",
        )
        logger.exception("model.prewarm.failed")


def start_job(
    job_manager: JobManager,
    executor: ThreadPoolExecutor,
    jobs_root: Path,
    filename: str,
    contents: bytes,
    ref_window: tuple[float, float] | None,
) -> str:
    """Persist the upload and dispatch the heavy pipeline to the worker. Returns the job id."""
    job_id = job_manager.create(original_filename=filename)
    job_dir = jobs_root / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(filename).suffix.lower() or ".wav"
    input_path = job_dir / f"input{suffix}"
    input_path.write_bytes(contents)

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        executor, process_job, job_id, input_path, job_manager, jobs_root, ref_window
    )
    return job_id


def separate_all(
    input_path: Path,
    on_step: Callable[[float, str], None] | None = None,
    want_instruments: bool = True,
) -> tuple[dict[str, np.ndarray], int]:
    """Separate one file into the full POC stem set as raw (channels, samples) float32 arrays.

    htdemucs_ft gives vocals / drums / bass / other; htdemucs_6s adds guitar + piano (the
    2+ instruments); the drums stem is then DSP-split into kick / snare / hi-hats. Returns
    ({stem_name: array}, samplerate). on_step(progress_0_100, label) reports progress and is
    shared by the web job and the batch script. This is the single source of pipeline truth.
    """

    def step(progress: float, label: str) -> None:
        if on_step:
            on_step(progress, label)

    step(5.0, "Separating stems (HT-Demucs ft)")
    model, device = get_model_and_device()  # htdemucs_ft
    sr = model.samplerate
    wav = load_audio(input_path, sr, model.audio_channels)

    def on_ft_done(done: int, total: int) -> None:
        step(8.0 + done / total * 40.0, f"Separating stems ({done}/{total} models)")

    base = separate_sources(model, device, wav, on_ft_done)
    stems: dict[str, np.ndarray] = {
        name: base[name] for name in ("vocals", "drums", "bass", "other") if name in base
    }

    if want_instruments:
        step(50.0, "Separating instruments (HT-Demucs 6s)")
        imodel, idevice = get_model_and_device(get_settings().instruments_model)
        # 6s runs at the same rate/channels as ft, so the decoded mix is reused.
        same = imodel.samplerate == sr and imodel.audio_channels == model.audio_channels
        iwav = wav if same else load_audio(input_path, imodel.samplerate, imodel.audio_channels)
        six = separate_sources(imodel, idevice, iwav)
        for name in ("guitar", "piano"):
            if six.get(name) is not None:
                stems[name] = six[name]

    if "drums" in stems:
        step(64.0, "Splitting drums (kick / snare / hi-hats)")
        stems.update(split_drums(stems["drums"], sr))

    return stems, sr


def _safety_limit(audio: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    """Attenuate to avoid clipping, but never amplify. Used for the drum sub-stems, which skip
    the tonal chain. Keeps each part at its natural level so the kit's balance is preserved."""
    peak = float(np.max(np.abs(audio)))
    if peak > ceiling:
        return (audio * (ceiling / peak)).astype(np.float32)
    return audio.astype(np.float32)


def _finalize_stem(
    name: str, audio: np.ndarray, sr: int, reference: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw, enhanced) as channel-last arrays ready for sf.write.

    Tonal stems get the full restoration chain; drum sub-stems are only peak-normalized so
    their transients are not smeared by saturation/exciter processing.
    """
    raw_out = audio.T if audio.ndim == 2 else audio
    if name in ENHANCE_STEMS:
        enhanced = enhance_stem(audio, sr, name, reference=reference)
    else:
        enhanced = _safety_limit(audio)
    enh_out = enhanced.T if enhanced.ndim == 2 else enhanced
    return raw_out, enh_out


def process_job(
    job_id: str,
    input_path: Path,
    job_manager: JobManager,
    jobs_root: Path,
    ref_window: tuple[float, float] | None = None,
) -> None:
    """Full pipeline: separate -> enhance -> write stems. Runs in a worker thread."""
    stems_dir = jobs_root / job_id / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    try:
        job_manager.mark_processing(job_id, "Loading model & preparing")

        # Keep the original for before/after preview + download.
        orig_ext = input_path.suffix or ".wav"
        shutil.copy2(input_path, jobs_root / job_id / f"original{orig_ext}")

        raw_stems, sr = separate_all(
            input_path, on_step=lambda p, label: job_manager.update_progress(job_id, p, label)
        )

        stem_downloads = {"original": f"/download/{job_id}/original"}
        ref_label: str | None = None
        ref_s = ref_e = 0
        if ref_window is not None:
            ref_s, ref_e = int(ref_window[0] * sr), int(ref_window[1] * sr)
            ref_label = f"{ref_window[0]:.1f}s-{ref_window[1]:.1f}s"
        reference_applied = False

        present = [n for n in FULL_STEM_ORDER if raw_stems.get(n) is not None]
        for idx, name in enumerate(present):
            stem = raw_stems[name]  # (channels, samples) float32

            # Slice this stem's clean reference window (tonal stems only), clamped to length.
            reference = None
            if ref_window is not None and name in ENHANCE_STEMS:
                s, e = max(0, ref_s), min(stem.shape[-1], ref_e)
                if e - s >= MIN_REFERENCE_SAMPLES:
                    reference = stem[..., s:e]
                    reference_applied = True

            step = f"Enhancing {name}" + (" (reference-guided)" if reference is not None else "")
            job_manager.update_progress(job_id, 66.0 + idx / len(present) * 32.0, step)

            # Persist the raw (pre-enhancement) stem so the results page can A/B it against
            # the enhanced one (POC req 5: before/after preview). Kept out of the ZIP below.
            raw_out, enh_out = _finalize_stem(name, stem, sr, reference)
            sf.write(str(stems_dir / f"{name}_raw.wav"), raw_out, sr, subtype="PCM_24")
            sf.write(str(stems_dir / f"{name}.wav"), enh_out, sr, subtype="PCM_24")
            stem_downloads[name] = f"/download/{job_id}/{name}"

        if reference_applied:
            job_manager.update(job_id, reference_used=True, reference_window=ref_label)
        job_manager.mark_completed(job_id, stem_downloads)
        logger.info("job.completed id=%s stems=%s", job_id, list(stem_downloads))
    # Worker boundary: record the failure on the job rather than crash the thread.
    except Exception as exc:
        logger.exception("job.failed id=%s", job_id)
        job_manager.mark_failed(job_id, f"{type(exc).__name__}: {exc}")


# Every downloadable name: each enhanced stem, its raw A/B counterpart, and the original.
ALLOWED_DOWNLOADS = frozenset(
    {"original", *FULL_STEM_ORDER, *(f"{name}_raw" for name in FULL_STEM_ORDER)}
)


def cleanup_jobs(jobs_root: Path, job_manager: JobManager, retention_seconds: float) -> int:
    """Remove job dirs (and matching in-memory records) older than the retention window.

    Directory mtime is the age signal, so it survives a restart that wiped the in-memory
    store: orphaned dirs from a previous run are reclaimed too. Returns the count removed.
    """
    removed = 0
    cutoff = time.time() - retention_seconds
    if jobs_root.exists():
        for entry in jobs_root.iterdir():
            if not entry.is_dir():
                continue
            try:
                if entry.stat().st_mtime >= cutoff:
                    continue
                shutil.rmtree(entry, ignore_errors=True)
                job_manager.remove(entry.name)
                removed += 1
            except OSError as exc:  # racing download, perms: skip and try next sweep
                logger.warning("cleanup.skip dir=%s err=%s", entry.name, exc)
    # Evict any terminal in-memory job whose dir is already gone.
    for jid in job_manager.evict_terminal_older_than(cutoff):
        logger.debug("cleanup.evicted_record id=%s", jid)
    if removed:
        logger.info("cleanup.removed count=%d retention_s=%.0f", removed, retention_seconds)
    return removed


def run_cleanup_loop(
    jobs_root: Path,
    job_manager: JobManager,
    retention_seconds: float,
    interval_seconds: float,
    stop_event: threading.Event,
) -> None:
    """Sweep once on entry, then every interval until stop_event is set. Runs on a daemon thread."""
    while True:
        try:
            cleanup_jobs(jobs_root, job_manager, retention_seconds)
        except Exception:  # a sweep must never kill the loop
            logger.exception("cleanup.sweep_failed")
        if stop_event.wait(interval_seconds):
            return


def resolve_download(jobs_root: Path, job: JobStatus, stem: str) -> tuple[Path, str, str]:
    """Map a (job, stem) to (path, media_type, download_filename). Raises FileNotFoundError."""
    if stem not in ALLOWED_DOWNLOADS:
        raise FileNotFoundError("Unknown stem")
    job_dir = jobs_root / job.id
    if stem == "original":
        candidates = sorted(job_dir.glob("original*")) or sorted(job_dir.glob("input*"))
        if not candidates:
            raise FileNotFoundError("Original not found")
        path = candidates[0]
        media_type = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
        return path, media_type, f"original_{Path(job.original_filename).stem}{path.suffix}"

    path = job_dir / "stems" / f"{stem}.wav"
    if not path.exists():
        raise FileNotFoundError("Stem not found")
    return path, "audio/wav", f"{stem}.wav"


def build_stems_zip(jobs_root: Path, job: JobStatus) -> io.BytesIO:
    """Bundle all enhanced stems + the original into an in-memory ZIP."""
    job_dir = jobs_root / job.id
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((job_dir / "stems").glob("*.wav")):
            if p.stem.endswith("_raw"):
                continue  # raw stems are A/B previews only, not part of the deliverable
            zf.write(p, arcname=p.name)
        originals = sorted(job_dir.glob("original*"))
        if originals:
            zf.write(originals[0], arcname=Path(job.original_filename).name)
    mem.seek(0)
    return mem
