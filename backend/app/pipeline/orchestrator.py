from __future__ import annotations

import traceback
from pathlib import Path

from ..config import settings
from ..jobs import JobStatus, store
from .detect import detect_text_regions
from .inpaint import inpaint_video
from .transcribe import transcribe_to_srt
from .video_io import extract_audio, write_video_with_audio


def _job_dir(job_id: str) -> Path:
    d = settings.storage_dir / job_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_job(job_id: str) -> None:
    job = store.get(job_id)
    if job is None:
        return

    work = _job_dir(job_id)
    silent = work / "clean.silent.mp4"
    final = work / "clean.mp4"
    srt = work / "subtitles.srt"
    audio = work / "audio.wav"

    try:
        # 1) Transcribe in parallel-friendly first step (so user can grab the SRT
        #    early in a future iteration). Sequential here to keep CPU sane.
        if job.transcribe:
            store.update(job_id, status=JobStatus.transcribing, message="Extracting audio", progress=0.02)
            try:
                extract_audio(job.input_path, audio)
                store.update(job_id, message="Transcribing speech", progress=0.05)
                transcribe_to_srt(audio, srt)
                store.update(job_id, output_srt=srt, progress=0.25)
            except Exception as e:
                # Transcription failure shouldn't kill the inpainting job.
                store.update(job_id, message=f"Transcription skipped: {e}")

        # 2) Detect text regions across frames.
        store.update(job_id, status=JobStatus.detecting, message="Scanning frames for text", progress=0.30)
        detection = detect_text_regions(
            job.input_path,
            progress_cb=lambda p: store.update(job_id, progress=0.30 + 0.20 * p),
        )

        # 3) Inpaint frame-by-frame.
        store.update(job_id, status=JobStatus.inpainting, message="Removing watermark / subtitles", progress=0.50)
        inpaint_video(
            job.input_path,
            detection,
            silent,
            progress_cb=lambda p: store.update(job_id, progress=0.50 + 0.40 * p),
        )

        # 4) Mux the original audio back in.
        store.update(job_id, status=JobStatus.muxing, message="Muxing audio", progress=0.92)
        write_video_with_audio(silent, job.input_path, final)

        store.update(
            job_id,
            status=JobStatus.done,
            message="Done",
            progress=1.0,
            output_video=final,
        )
    except Exception as e:
        store.update(
            job_id,
            status=JobStatus.failed,
            error=f"{e}\n{traceback.format_exc()}",
        )
