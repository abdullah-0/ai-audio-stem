# syntax=docker/dockerfile:1

# CPU-only image for the HT-Demucs stem-separation POC.
# Python 3.14 is required (torch ships cp314 wheels from 2.11). Debian slim so we can
# apt-get libsndfile1, which soundfile needs to decode WAV/FLAC/OGG/MP3 on Linux.
FROM python:3.14-slim

# libsndfile1: audio decoding for soundfile. ffmpeg is omitted on purpose; libsndfile
# already covers the POC formats (WAV/FLAC/OGG/MP3).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/cache/torch

WORKDIR /app

# Install CPU-only torch/torchaudio first from PyTorch's CPU index, so the default CUDA
# wheels (~2-3 GB) are never pulled. The rest of the deps then see torch already
# satisfied and install from PyPI.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.11,<2.12" "torchaudio>=2.11,<2.12"

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

# Drop root. Pre-create the writable dirs (model cache + job data) and hand them to the
# unprivileged user so first-run weight downloads and job output don't hit permission errors.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /cache/torch /app/data \
    && chown -R appuser:appuser /cache /app
USER appuser

# Model weights (~400 MB: htdemucs_ft + htdemucs_6s) download on first start into TORCH_HOME. Mount a volume here
# to persist them across container restarts and avoid re-downloading.
VOLUME ["/cache/torch"]

EXPOSE 8000

# /health answers as soon as uvicorn is up (before the model finishes warming), so a short
# start period is enough. start-period failures don't count against the retry budget.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys,urllib.request as u; sys.exit(0 if u.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# Bind 0.0.0.0 (not main.py's localhost) so the port is reachable from the host, and no
# --reload in a container. With no CUDA/MPS present the model auto-selects the CPU device.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
