from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import settings
from .jobs import JobStatus, store
from .pipeline.orchestrator import run_job


app = FastAPI(title="Smart Video Cleaner", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


def _job_dir(job_id: str) -> Path:
    d = settings.storage_dir / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    smart_mode: bool = Form(True),
    transcribe: bool = Form(True),
) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _ALLOWED_EXT:
        raise HTTPException(415, f"unsupported extension: {suffix or '<none>'}")

    # Stream upload to disk; reject if it exceeds the configured cap.
    tmp_dir = settings.storage_dir / "_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = tmp_dir / f"{file.filename}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    with temp_path.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                f.close()
                temp_path.unlink(missing_ok=True)
                raise HTTPException(413, f"file exceeds {settings.max_upload_mb} MB")
            f.write(chunk)

    job = store.create(input_path=temp_path, smart_mode=smart_mode, transcribe=transcribe)

    # Move the upload into the job's working directory for tidiness.
    final_input = _job_dir(job.id) / f"input{suffix}"
    shutil.move(str(temp_path), final_input)
    job.input_path = final_input

    background_tasks.add_task(run_job, job.id)
    return _job_view(job.id)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _job_view(job_id)


@app.get("/api/jobs/{job_id}/video")
def download_video(job_id: str):
    job = store.get(job_id)
    if not job or not job.output_video or not job.output_video.exists():
        raise HTTPException(404, "video not ready")
    return FileResponse(
        job.output_video,
        media_type="video/mp4",
        filename="cleaned.mp4",
    )


@app.get("/api/jobs/{job_id}/srt")
def download_srt(job_id: str):
    job = store.get(job_id)
    if not job or not job.output_srt or not job.output_srt.exists():
        raise HTTPException(404, "srt not ready")
    return FileResponse(
        job.output_srt,
        media_type="application/x-subrip",
        filename="subtitles.srt",
    )


def _job_view(job_id: str) -> dict:
    job = store.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return {
        "id": job.id,
        "status": job.status.value if isinstance(job.status, JobStatus) else str(job.status),
        "progress": round(job.progress, 3),
        "message": job.message,
        "error": job.error,
        "smart_mode": job.smart_mode,
        "transcribe": job.transcribe,
        "video_ready": bool(job.output_video and job.output_video.exists()),
        "srt_ready": bool(job.output_srt and job.output_srt.exists()),
        "created_at": job.created_at,
    }


@app.exception_handler(Exception)
def _unhandled(_req, exc):  # pragma: no cover
    return JSONResponse(status_code=500, content={"error": str(exc)})
