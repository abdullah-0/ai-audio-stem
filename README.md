# AI Audio Platform — Stem Separation + Enhancement POC

Working prototype for the job task. **FastAPI + Jinja2 templates + Pydantic models**, organized
to the NoHeck Python/FastAPI house standard (`main.py` wiring, `core/` config, one `apps/` feature
package).

## What it does (matches the POC requirements)

1. **Audio Upload** — Web UI (FastAPI + Jinja). Accepts WAV/FLAC/OGG/MP3 up to 30 MB.
2. **Stem Separation** — HT-Demucs fine-tuned (`htdemucs_ft`, a bag of 4 models) into the four
   standard stems: **Vocals, Drums, Bass, Other**.
3. **Stem Enhancement / Restoration** — Post-processing aimed at common Suno artifacts:
   - Artifact reduction / spectral denoising (`noisereduce`).
   - Light spectral repair for clicks and gaps (derivative spike ducking).
   - Harmonic reconstruction + bandwidth extension (nonlinear exciter on highs).
   - Multiband saturation (3-band split + per-band soft saturation) for density and less mud.
4. **Reference-guided mode (bonus, implemented)** — Optional. Give the time range of a clean
   section of the track. Each stem's tone is matched toward that clean section's spectral envelope
   (automatic EQ-matching), lifting thin bands and taming muddy ones where artifacts cluster.
5. **Export** — Individual enhanced 24-bit WAV stems + one-click ZIP of all stems and the original.
6. **User Feedback** — Live progress bar + step text via polling. Progress ticks honestly between
   the 4 sub-models during the slow separation phase. Results page shows before/after players.

## How to run locally

Two ways to run, chosen by your hardware:

- **No NVIDIA GPU → run with Docker (CPU).** One command builds a self-contained CPU image; you
  need no local Python and no system libraries. This is the simplest path and the right one for a
  laptop or any CPU-only box. See **[Run with Docker (CPU)](#run-with-docker-cpu)**.
- **Have an NVIDIA GPU → run directly (native).** Running on the host (not in a container) lets the
  app auto-select your CUDA GPU, which is far faster. See
  **[Run directly (native, uses your GPU)](#run-directly-native-uses-your-gpu)**.

> Why CPU-only in Docker? CUDA passthrough into a container needs the NVIDIA Container Toolkit and
> a multi-GB CUDA base image, and it is host-specific. For a single-GPU machine, running native is
> simpler and just as fast, so the image is intentionally CPU-only and a GPU owner runs directly.

### Run with Docker (CPU)

Needs only Docker (Docker Desktop on macOS/Windows, Docker Engine on Linux). No local Python, no
libsndfile, no model pre-download.

```bash
# 1. Build the CPU image. It installs CPU-only torch from PyTorch's CPU index, so the multi-GB
#    CUDA wheels are never downloaded.
docker build -t aiaudio:cpu .

# 2. Run it. The named volume caches the ~324 MB model weights, so later starts are instant.
docker run --rm -p 8000:8000 -v aiaudio_torch:/cache/torch aiaudio:cpu
```

Open <http://localhost:8000>. On first run the page shows a "Preparing model…" banner while the
weights download into the volume; once ready the active device shows **CPU** and the **Separate**
button enables. If port 8000 is already in use, map another host port, e.g. `-p 8080:8000`, and
open <http://localhost:8080> instead.

### Run directly (native, uses your GPU)

Use this path if you have an NVIDIA GPU (the app auto-selects CUDA) or prefer a native install. It
works on **Linux, macOS, and Windows**, with two install sub-paths: **Poetry** (primary) and a
**pip + venv** fallback for machines without Poetry. Pick one.

### 0. Python 3.14 is required (the one hard prerequisite)

The project pins `requires-python = ">=3.14,<3.15"` because PyTorch first ships cp314 wheels at
torch 2.11. An older Python (3.11/3.12) cannot install the dependencies. Check with
`python --version` (or `python3 --version`). If it is not 3.14:

- **Windows / macOS**: install Python 3.14 from <https://www.python.org/downloads/>.
- **macOS (Homebrew)**: `brew install python@3.14`.
- **Linux**: use `pyenv` (`pyenv install 3.14 && pyenv local 3.14`) or the deadsnakes PPA on
  Ubuntu (`sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt-get install python3.14 python3.14-venv`).

### 1. System library (libsndfile)

Audio decoding uses libsndfile (via `soundfile`).

- **macOS and Windows**: nothing to do. The `soundfile` PyPI wheel bundles libsndfile.
- **Linux**: install it from the system package manager:
  - Debian/Ubuntu: `sudo apt-get update && sudo apt-get install -y libsndfile1`
  - Fedora/RHEL: `sudo dnf install -y libsndfile`
  - Arch: `sudo pacman -S libsndfile`

`ffmpeg` is optional. libsndfile already decodes WAV/FLAC/OGG/MP3; install ffmpeg only for exotic
formats such as M4A/WMA.

### 2. Install the dependencies

**Path A — Poetry (primary, all OSes):**

```bash
poetry install
poetry run uvicorn main:app --host 127.0.0.1 --port 8000
```

**Path B — pip + venv (no Poetry):**

```bash
# create and activate a virtual environment with Python 3.14
python -m venv .venv
# activate it:
#   macOS / Linux:        source .venv/bin/activate
#   Windows (PowerShell):  .venv\Scripts\Activate.ps1
#   Windows (cmd):         .venv\Scripts\activate.bat

pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

> CPU-only Linux tip: the default PyPI `torch` wheel bundles CUDA (a ~2-3 GB download) but still
> runs on CPU. To fetch the smaller CPU-only build instead:
> `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu` before
> `pip install -r requirements.txt`.

### 3. First run downloads the model weights (~324 MB, one-time)

On startup the server begins downloading and loading the HT-Demucs model. Open
http://localhost:8000 and the upload page shows a **"Preparing model…"** banner; the **Separate**
button stays disabled until the weights are ready. The first download is ~324 MB and can take a few
minutes; after that it is cached and every later start is instant.

- Cache location: `~/.cache/torch/hub/checkpoints/` (Linux/macOS),
  `C:\Users\<you>\.cache\torch\hub\checkpoints\` (Windows). Set `TORCH_HOME` to relocate it.
- The page also shows the active compute device once ready (CUDA GPU / Apple GPU / CPU).

### 4. Use it

When the **Separate** button enables, upload a short track, watch the live progress, then play and
download the enhanced stems.

**Compute / speed.** The device is auto-selected: **CUDA GPU → Apple Silicon (MPS) → CPU**. CPU
works everywhere and needs no configuration; it is just slower (a 3-4 minute track can take several
minutes). GPU is far faster.

## Project structure

```
main.py                      # Wiring only: settings, logging, CORS, static, router, /health
.env.example                 # Documented config defaults (copy to .env to override)
core/
  config.py                  # pydantic-settings Settings + get_settings()
  logging.py                 # setup_logging()
apps/
  separation/                # the one feature (audio stem separation + enhancement)
    schemas.py               # Pydantic DTOs: JobStatus, JobStatusEnum
    jobs.py                  # In-memory JobManager + process-lifetime singletons
    dsp.py                   # Pure compute: separation + enhancement + audio loading
    service.py               # Orchestration: dispatch, job pipeline, downloads, cleanup sweep
    routes.py                # Thin HTTP handlers
templates/                   # Jinja (base, index, results)
static/css/                  # Prebuilt, self-hosted Tailwind (app.css) + its input.css
data/jobs/                   # Per-job working dirs (input, original, stems/), auto-pruned by TTL
```

## Key technical decisions

- **Python 3.14 + torch 2.11**: The machine has only Python 3.14, and `torch 2.7.1` (the original
  pin) has no 3.14 wheels. torch first ships cp314 Linux wheels at 2.10, so the project pins a
  matched **torch 2.11 + torchaudio 2.11** pair and narrows `requires-python` to `>=3.14,<3.15`
  (torch's `triton` dependency requires `<3.15`).
- **demucs low-level API**: demucs `4.0.1` on PyPI ships only the low-level API (no `demucs.api`,
  which was added upstream after 4.0.1). Separation uses `get_model` + `apply_model` directly. The
  `htdemucs_ft` bag is run by replicating demucs' own weighted averaging across its 4 sub-models, so
  the result is identical to a single `apply_model` call while letting the UI report per-model
  progress.
- **Audio loading**: `soundfile`/libsndfile is the primary decoder (WAV/FLAC/OGG/MP3, no system
  dependency); demucs' ffmpeg-backed `AudioFile` is the fallback for formats libsndfile cannot read.
  This sidesteps torchaudio 2.11's new hard dependency on TorchCodec.
- **Enhancement**: Pragmatic DSP (`noisereduce` + `scipy`/`numpy`) rather than a second heavy neural
  model, tuned per stem (vocals get the most help). Reference-guided matching is STFT-domain EQ
  matching with frequency-smoothed, clamped (+/- 12 dB) gains so it cannot add harsh resonances.
- **Web stack**: FastAPI + Jinja2 + Pydantic, laid out to the NoHeck standard (thin routes, logic in
  `service.py`/`dsp.py`, config via `core/config.py`, `logging` not `print`, absolute imports,
  ruff-clean). DB/Celery/auth are deliberately omitted: there are no entities to persist, so an
  in-memory store + a single-worker `ThreadPoolExecutor` is the right tool for a POC.
- **Job handling**: In-memory store + `ThreadPoolExecutor(1)` + `run_in_executor` keep the long
  Demucs work off the event loop and serialize heavy jobs (GPU + memory safety).
- **Startup pre-warm + device selection**: the model is downloaded and loaded on startup in a
  daemon thread (FastAPI `lifespan`), so the ~324 MB first-run weight fetch is surfaced as a
  "preparing model" banner with the upload gated until ready (`/api/model/status`), not a frozen
  progress bar mid-job. Device is auto-selected CUDA → MPS (Apple Silicon) → CPU, with
  `PYTORCH_ENABLE_MPS_FALLBACK=1` so unsupported ops degrade to CPU on Macs instead of crashing.

## How this would scale (production thinking)

The POC is deliberately single-process. Real deployment would add:

- **Async job queue**: Celery / ARQ + Redis. Tiny web workers, dedicated GPU workers run the
  pipeline. The `apps/separation/service.py::process_job` body is already the natural task boundary.
- **GPU fleet**: Multiple CUDA workers, queue priority for short previews vs full tracks.
- **Storage**: S3 / GCS instead of local `data/`, with signed download URLs. Local TTL cleanup
  of job dirs is already implemented (`service.cleanup_jobs` / `run_cleanup_loop`, configured by
  `JOB_RETENTION_HOURS`); the remaining step is moving the bytes off local disk.
- **Progress & UX**: WebSockets / SSE pushed from the worker instead of polling.
- **Observability**: Structured logs are already wired (`core/logging.py`); add metrics (queue
  depth, GPU util, job latency by stem) and tracing.
- **Reliability**: Retries with backoff for transient CUDA OOM, chunked processing for long tracks,
  and content/AV scanning of uploads. Upload size limiting (a hard cap enforced during a streaming
  read, so an oversized POST is never buffered whole) is already implemented.
- **Cost / perf**: A model server (Triton) so the web tier does not load weights; ONNX/TensorRT.

The `core` / feature-package split makes these changes localized.

## Limitations observed

- **Enhancement is heuristic** (no learned restoration model). It improves thinness, mud, some
  metallic artifacts and clicks, but conservatively, to avoid introducing new problems.
- **Speed on CPU**: a 3-4 minute track can take several minutes on CPU. GPU is far faster.
- **Concurrency**: one job at a time (intentional for POC stability).
- **Persistence**: in-process memory + local disk. A restart loses in-flight jobs, but the startup
  cleanup sweep reclaims the orphaned job dirs they leave behind, and finished jobs are pruned once
  they pass `JOB_RETENTION_HOURS`.
- **Reference-guided mode** uses an in-track clean window (the POC's described case). A separate
  clean-reference-file upload would be a small extension of the same `match_spectral_envelope`.
- **Very long / high-res tracks** may hit VRAM limits on consumer GPUs (defaults used; `segment`
  tuning is not exposed in the UI).

## Verification status

Verified locally on this machine (RTX 4060, CUDA, Python 3.14, torch 2.11):

- End-to-end pipeline on synthetic audio (base and reference-guided): 4 stems, correct rate/length,
  24-bit WAV output.
- Full HTTP flow: `/health`, index render, `POST /upload` (303 redirect), live status polling to
  completion, results page, single-stem download (24-bit WAV), all-stems ZIP, and error states
  (404 unknown job, 404 unknown stem, 422 missing file).
- Startup model gate: warm cache reports `ready` instantly with the active device
  (`/api/model/status`); cold cache (temp `TORCH_HOME`) reports the "Downloading model weights
  (~324 MB)" state with the upload gated until ready.
- pip fallback path resolves on Python 3.14 (`pip install -r requirements.txt`, dry-run).
- `ruff check .` and `ruff format --check .`: clean.
- **Docker CPU image** (no GPU): `docker build` + `docker run` builds with CPU-only torch, loads
  the model on the **CPU** device, and runs the full upload → separate → enhance → 24-bit WAV
  stems → ZIP flow end to end; unknown-job/stem return 404. Weights persist in the cache volume,
  so restarts are instant.

Not yet run on a real Suno track (pending a provided test file). Run 2-3 files (including one
challenging Suno track) and record the Loom for submission.

## Deliverables checklist (for the job task)

- [x] Full source (clean, structured, commented, NoHeck-aligned, ruff-clean)
- [ ] Short Loom (3-7 min) — record after testing with real files
- [x] README: how to run, key decisions, scaling thoughts, limitations

## Quick dev commands

```bash
poetry run ruff check . && poetry run ruff format --check .
poetry run uvicorn main:app --host 127.0.0.1 --port 8000
```
