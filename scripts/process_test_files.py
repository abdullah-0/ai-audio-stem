"""Batch-process the two test tracks into the full POC stem set (Part 2 deliverable).

Reproducible, headless companion to the web app: it drives the exact same pipeline
(apps.separation.service.separate_all) over File A and File B and writes the separated +
enhanced stems, plus a per-file ZIP, under ./deliverables/.

Run from the repo root inside the project env:

    poetry run python scripts/process_test_files.py

By default it looks for the test files one level above the repo (audio1.mp3 = File A, the
clean track; audio2.mp3 = File B, the difficult track) and writes to ./deliverables/.
Override with --file-a / --file-b / --out. Each output folder holds:

    vocals.wav  vocals_raw.wav  drums.wav  kick.wav  snare.wav  hihats.wav
    bass.wav    guitar.wav      piano.wav  other.wav  original.<ext>  <name>_stems.zip

vocals_raw.wav is the pre-enhancement vocal, kept beside the enhanced one as the before/after
evidence for "improve the vocal stem quality".
"""

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from apps.separation.service import (  # noqa: E402  (path set above before import)
    FULL_STEM_ORDER,
    _finalize_stem,
    separate_all,
)


def _progress(progress: float, label: str) -> None:
    print(f"  [{progress:5.1f}%] {label}", flush=True)


def process_one(input_path: Path, out_dir: Path) -> Path:
    """Separate + enhance one track into out_dir; return the path to the per-file ZIP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {input_path.name} -> {out_dir} ===", flush=True)
    t0 = time.time()

    raw_stems, sr = separate_all(input_path, on_step=_progress)

    # Keep the original alongside the stems for context / the before-after listen.
    original_out = out_dir / f"original{input_path.suffix.lower() or '.wav'}"
    shutil.copy2(input_path, original_out)

    written: list[Path] = []
    for name in FULL_STEM_ORDER:
        stem = raw_stems.get(name)
        if stem is None:
            continue
        raw_out, enh_out = _finalize_stem(name, stem, sr, reference=None)
        enhanced_path = out_dir / f"{name}.wav"
        sf.write(str(enhanced_path), enh_out, sr, subtype="PCM_24")
        written.append(enhanced_path)
        # Keep the pre-enhancement vocal beside the enhanced one as before/after evidence.
        if name == "vocals":
            sf.write(str(out_dir / "vocals_raw.wav"), raw_out, sr, subtype="PCM_24")

    zip_path = out_dir / f"{input_path.stem}_stems.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in written:
            zf.write(p, arcname=p.name)
        zf.write(original_out, arcname=original_out.name)

    print(
        f"  done in {time.time() - t0:.1f}s -> {len(written)} stems + ZIP "
        f"({', '.join(p.stem for p in written)})",
        flush=True,
    )
    return zip_path


def main() -> int:
    default_a = REPO_ROOT.parent / "audio1.mp3"
    default_b = REPO_ROOT.parent / "audio2.mp3"

    parser = argparse.ArgumentParser(description="Process the two POC test files into stems.")
    parser.add_argument("--file-a", type=Path, default=default_a, help="File A: clean track")
    parser.add_argument("--file-b", type=Path, default=default_b, help="File B: difficult track")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "deliverables", help="output root")
    args = parser.parse_args()

    jobs = [("fileA_clean", args.file_a), ("fileB_difficult", args.file_b)]
    missing = [str(p) for _, p in jobs if not p.exists()]
    if missing:
        print("ERROR: input file(s) not found:\n  " + "\n  ".join(missing), file=sys.stderr)
        print("Pass --file-a / --file-b to point at the test tracks.", file=sys.stderr)
        return 1

    for label, path in jobs:
        process_one(path, args.out / label)

    print(f"\nAll done. Deliverables in: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
