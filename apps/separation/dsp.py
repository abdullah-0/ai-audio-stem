"""Audio compute for the separation feature.

- HT-Demucs (htdemucs_ft) stem separation via the demucs 4.0.1 low-level API.
- Enhancement targeting Suno artifacts: spectral denoise, de-click, reference-guided
  spectral matching, harmonic exciter, multiband saturation.

Pure compute only: no job state, no HTTP. The caller (service.py) drives progress.
"""

import logging
import os

# Let any op MPS (Apple Silicon GPU) does not implement fall back to CPU instead of
# crashing. Must be set before torch initializes its MPS backend, hence before import.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import threading  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

import noisereduce as nr  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from demucs.apply import BagOfModels, apply_model  # noqa: E402
from demucs.audio import AudioFile, convert_audio  # noqa: E402
from demucs.pretrained import REMOTE_ROOT, get_model  # noqa: E402
from scipy import signal  # noqa: E402

from core.config import get_settings  # noqa: E402

logger = logging.getLogger(__name__)

# Default model htdemucs_ft is a bag of 4 signatures, ~81 MB each. Used only to size the
# one-time download message; the real readiness signal is the model load completing.
WEIGHTS_MB = 324

_model = None
_device: str | None = None
_load_lock = threading.Lock()


def _pick_device() -> str:
    """Best available compute: CUDA GPU, else Apple Silicon (MPS), else CPU.

    The MPS check is guarded so it cannot raise on platforms without it (it returns
    False off Apple hardware). CPU works everywhere; it is just slower.
    """
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def weights_cached() -> bool:
    """True if every weight file for the configured model is already in the torch-hub cache.

    Best-effort and side-effect free (never downloads): it reads the bag's signatures from
    demucs' bundled remote spec and checks the checkpoints dir. Any failure (non-bag model,
    missing spec, parse error) returns False, so the caller just shows the download message.
    """
    try:
        import yaml  # transitive via demucs; only needed to read the bag spec

        name = get_settings().demucs_model
        spec = yaml.safe_load((REMOTE_ROOT / f"{name}.yaml").read_text())
        signatures = spec.get("models") or []
        if not signatures:
            return False
        checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
        return all(any(checkpoints.glob(f"{sig}*.th")) for sig in signatures)
    except Exception:
        return False


def get_model_and_device():
    """Lazy-load the HT-Demucs fine-tuned bag once per process.

    demucs 4.0.1 on PyPI ships only the low-level API (no demucs.api), so separation
    uses get_model + apply_model directly. htdemucs_ft is a bag of 4 models, chosen for
    the best vocal quality the POC emphasizes. The lock makes the load idempotent so the
    startup pre-warm thread and a job can never download/load twice.
    """
    global _model, _device
    if _model is not None:
        return _model, _device

    with _load_lock:
        if _model is not None:  # another thread finished while we waited
            return _model, _device
        _device = _pick_device()
        name = get_settings().demucs_model
        logger.info("model.loading name=%s device=%s (first run downloads weights)", name, _device)
        model = get_model(name)
        model.to(_device)
        model.eval()
        _model = model
        return _model, _device


def load_audio(path: Path, samplerate: int, channels: int) -> torch.Tensor:
    """Decode any input to a (channels, samples) tensor at the model's rate.

    Prefers libsndfile (soundfile): WAV/FLAC/OGG/MP3 with no system dependency. Falls
    back to demucs' AudioFile (ffmpeg) for formats libsndfile cannot read, e.g. M4A.
    """
    try:
        data, in_sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, channels)
        wav = torch.from_numpy(data.T.copy())  # (channels, frames)
    except sf.LibsndfileError:
        logger.warning("audio.libsndfile_failed path=%s, falling back to ffmpeg", path.name)
        wav = AudioFile(str(path)).read(streams=0, samplerate=samplerate, channels=channels)
        in_sr = samplerate
    return convert_audio(wav, in_sr, samplerate, channels)


def separate_sources(
    model,
    device: str,
    wav: torch.Tensor,
    on_model_done: Callable[[int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run HT-Demucs on a (channels, samples) tensor; return {source: (channels, samples)}.

    Replicates demucs' own bag-of-models weighted averaging so the result is identical
    to demucs.apply.apply_model, while letting the caller observe per-model progress
    (apply_model in 4.0.1 exposes no progress callback).
    """
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    mix = wav[None]  # (1, channels, samples); apply_model moves chunks to device

    n_models = len(model.models) if isinstance(model, BagOfModels) else 1
    with torch.no_grad():
        if isinstance(model, BagOfModels):
            estimates = 0.0
            totals = [0.0] * len(model.sources)
            for i, (sub, weights) in enumerate(zip(model.models, model.weights, strict=False)):
                out = apply_model(sub, mix, shifts=1, split=True, overlap=0.25, device=device)
                for k, w in enumerate(weights):
                    out[:, k, :, :] *= w
                    totals[k] += w
                estimates = estimates + out
                del out
                if on_model_done:
                    on_model_done(i + 1, n_models)
            for k in range(estimates.shape[1]):
                estimates[:, k, :, :] /= totals[k]
        else:
            estimates = apply_model(model, mix, shifts=1, split=True, overlap=0.25, device=device)
            if on_model_done:
                on_model_done(1, 1)

    # Denormalize, then map demucs' source order -> numpy (channels, samples) per stem.
    rstd, rmean = float(ref.std()), float(ref.mean())
    sources = (estimates[0] * rstd + rmean).cpu().numpy()
    return {name: sources[i] for i, name in enumerate(model.sources)}


# ---- Enhancement (addresses the four POC requirements) ----


def _soft_saturate(x: np.ndarray, drive: float = 2.5) -> np.ndarray:
    """Gentle tanh saturation for harmonic density."""
    return np.tanh(x * drive) / drive


def _multiband_saturation(y: np.ndarray, sr: int) -> np.ndarray:
    """3-band split + per-band saturation (density, reduced muddiness/sparseness)."""
    nyq = sr / 2.0
    low = 250.0 / nyq
    mid = 3000.0 / nyq

    sos_low = signal.butter(4, low, btype="low", output="sos")
    sos_mid = signal.butter(4, [low, mid], btype="band", output="sos")
    sos_high = signal.butter(4, mid, btype="high", output="sos")

    low_b = signal.sosfilt(sos_low, y)
    mid_b = signal.sosfilt(sos_mid, y)
    high_b = signal.sosfilt(sos_high, y)

    # More drive on mids/highs for presence, controlled on lows.
    out = _soft_saturate(low_b, 1.8) + _soft_saturate(mid_b, 3.2) + _soft_saturate(high_b, 2.8)
    peak = np.max(np.abs(out)) or 1.0
    if peak > 0.98:
        out = out / (peak / 0.98)
    return out.astype(np.float32)


def _harmonic_exciter(y: np.ndarray, sr: int, amount: float = 0.25) -> np.ndarray:
    """Bandwidth extension / harmonic reconstruction for thin vocals or lost highs."""
    nyq = sr / 2.0
    cutoff = 4500.0 / nyq
    sos_hp = signal.butter(4, cutoff, btype="high", output="sos")
    highs = signal.sosfilt(sos_hp, y)

    excited = np.tanh(highs * 3.0) * 0.5  # nonlinear -> new harmonics
    sos_lp = signal.butter(4, cutoff * 1.6, btype="low", output="sos")
    excited = signal.sosfilt(sos_lp, excited)  # keep it musical

    out = y + amount * excited
    peak = np.max(np.abs(out)) or 1.0
    if peak > 0.98:
        out *= 0.98 / peak
    return out.astype(np.float32)


def _declick(y: np.ndarray, threshold: float = 0.08) -> np.ndarray:
    """Light spectral repair / de-click for Suno pops and gaps (crude but fast)."""
    diff = np.abs(np.diff(y, prepend=y[0]))
    mask = diff > threshold
    if not np.any(mask):
        return y
    kernel = np.ones(5, dtype=float) / 5
    smooth_mask = np.convolve(mask.astype(float), kernel, mode="same") > 0.2
    y_clean = y.copy()
    y_clean[smooth_mask] *= 0.15  # strong but localized duck (keeps energy)
    return y_clean.astype(np.float32)


def match_spectral_envelope(
    y: np.ndarray,
    reference: np.ndarray,
    sr: int,
    n_fft: int = 4096,
    max_gain_db: float = 12.0,
) -> np.ndarray:
    """Reference-guided enhancement (the POC bonus).

    Steers the long-term tonal balance of `y` toward that of `reference` (a clean
    section of the same stem). This is automatic EQ-matching: it lifts thin/lost
    bands and tames muddy/bloated ones so artifact-heavy regions inherit the tone of
    the clean part. Gains are smoothed in frequency and clamped to +/- max_gain_db so
    the match cannot introduce harsh resonances.
    """
    if reference is None or reference.size < n_fft or y.size < n_fft:
        return y

    noverlap = n_fft * 3 // 4

    def avg_mag(sig: np.ndarray) -> np.ndarray:
        _, _, spec = signal.stft(sig, fs=sr, nperseg=n_fft, noverlap=noverlap)
        return np.abs(spec).mean(axis=1) + 1e-9

    ref_mag = avg_mag(reference.astype(np.float32))
    cur_mag = avg_mag(y)

    # Per-band gain, clamped, then smoothed across frequency for a musical curve.
    gain_db = np.clip(20.0 * np.log10(ref_mag / cur_mag), -max_gain_db, max_gain_db)
    win = max(3, (len(gain_db) // 48) | 1)  # odd window ~ 1/48 of the spectrum
    kernel = np.hanning(win)
    kernel /= kernel.sum()
    gain_db = np.convolve(gain_db, kernel, mode="same")
    gain_lin = (10.0 ** (gain_db / 20.0)).astype(np.float32)

    # Apply the matching curve via STFT -> multiply -> inverse STFT.
    _, _, spec = signal.stft(y, fs=sr, nperseg=n_fft, noverlap=noverlap)
    spec *= gain_lin[:, None]
    _, out = signal.istft(spec, fs=sr, nperseg=n_fft, noverlap=noverlap)

    if len(out) >= len(y):
        out = out[: len(y)]
    else:
        out = np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32)


def enhance_stem(
    audio: np.ndarray,
    sr: int,
    stem_name: str,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Post-process one stem against Suno artifacts (vocals get the most help).

    1. Artifact reduction via spectral denoising (noisereduce).
    2. Spectral repair / de-click.
    3. Reference-guided spectral matching (bonus mode, when a reference is supplied).
    4. Harmonic reconstruction + bandwidth extension.
    5. Multiband saturation for density / reduced muddiness.
    """
    if audio.ndim == 2:
        # Stereo: process channels independently then stack (preserves imaging).
        # The reference is sliced per-channel so each side matches its own clean tone.
        chs = [
            enhance_stem(
                audio[c],
                sr,
                stem_name,
                reference[c] if reference is not None and reference.ndim == 2 else reference,
            )
            for c in range(audio.shape[0])
        ]
        return np.stack(chs, axis=0).astype(np.float32)

    y = audio.astype(np.float32)

    # 1. Artifact reduction / denoising (stronger on vocals/other).
    prop = 0.72 if stem_name in ("vocals", "other") else 0.45
    y = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=prop)

    # 2. Light de-click / repair for clicks and gaps.
    y = _declick(y, threshold=0.07 if stem_name == "vocals" else 0.12)

    # 3. Reference-guided matching toward the clean section (bonus mode, if supplied).
    if reference is not None and getattr(reference, "size", 0) > 0:
        y = match_spectral_envelope(y, np.asarray(reference, dtype=np.float32), sr)

    # 4. Harmonic reconstruction / bandwidth extension (esp. vocals).
    if stem_name in ("vocals", "other"):
        y = _harmonic_exciter(y, sr, amount=0.32 if stem_name == "vocals" else 0.18)

    # 5. Multiband saturation (fullness, reduced sparseness/muddiness).
    y = _multiband_saturation(y, sr)

    # Final safety clip + peak normalize.
    y = np.clip(y, -0.99, 0.99)
    peak = np.max(np.abs(y)) or 1.0
    if peak > 0.0:
        y = y / (peak / 0.96)
    return y.astype(np.float32)
