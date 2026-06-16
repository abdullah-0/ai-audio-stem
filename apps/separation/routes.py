"""HTTP surface for the separation feature. Handlers stay thin: parse, delegate, return."""

import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from fastapi.templating import Jinja2Templates

from apps.separation import service
from apps.separation.jobs import executor, job_manager, model_state
from core.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@router.get("/api/model/status")
async def model_status_api():
    """Readiness of the separation model, polled by the upload page to gate uploads."""
    return JSONResponse(content=model_state.snapshot())


UPLOAD_CHUNK = 1024 * 1024  # 1 MiB


@router.post("/upload")
async def upload_audio(
    request: Request,
    file: UploadFile = File(...),
    # Optional reference-guided mode: a clean section (seconds) of THIS track whose
    # tonal balance the rest of each stem is matched toward. Empty -> base enhancement only.
    ref_start: float | None = Form(None),
    ref_end: float | None = Form(None),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    too_large = HTTPException(
        status_code=413, detail=f"File too large (limit {settings.max_upload_mb} MB)"
    )

    # Fast reject before reading a byte: the multipart body carries some overhead beyond the
    # file, so anything past 2x the cap is unambiguously too big and refused up front.
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes * 2:
        raise too_large

    # Stream the upload in chunks and stop the moment it exceeds the cap, so an oversized
    # POST can never be read whole into memory.
    buffer = bytearray()
    while chunk := await file.read(UPLOAD_CHUNK):
        buffer.extend(chunk)
        if len(buffer) > settings.max_upload_bytes:
            raise too_large
    contents = bytes(buffer)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    ref_window = None
    if ref_start is not None and ref_end is not None and ref_end > ref_start >= 0:
        ref_window = (float(ref_start), float(ref_end))

    job_id = service.start_job(
        job_manager, executor, settings.data_dir, file.filename, contents, ref_window
    )
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=303)


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
async def job_page(request: Request, job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return templates.TemplateResponse("results.html", {"request": request, "job": job})


@router.get("/api/jobs/{job_id}/status")
async def job_status_api(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content=job.model_dump())


# Registered before /download/{job_id}/{stem} so "zip" is not captured as a stem name.
@router.get("/download/{job_id}/zip")
async def download_all_zip(job_id: str):
    job = job_manager.get(job_id)
    if job is None or job.status != "completed":
        raise HTTPException(status_code=400, detail="Job not ready or not found")
    mem = service.build_stems_zip(settings.data_dir, job)
    zip_name = f"stems_{job_id[:8]}.zip"
    return StreamingResponse(
        mem,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )


@router.get("/download/{job_id}/{stem}")
async def download_stem(job_id: str, stem: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    try:
        path, media_type, filename = service.resolve_download(settings.data_dir, job, stem)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type=media_type, filename=filename)
