from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class JobStatus(str, Enum):
    queued = "queued"
    transcribing = "transcribing"
    detecting = "detecting"
    inpainting = "inpainting"
    muxing = "muxing"
    done = "done"
    failed = "failed"


@dataclass
class Job:
    id: str
    input_path: Path
    output_video: Optional[Path] = None
    output_srt: Optional[Path] = None
    status: JobStatus = JobStatus.queued
    progress: float = 0.0          # 0..1
    message: str = ""
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    smart_mode: bool = True
    transcribe: bool = True


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, input_path: Path, smart_mode: bool, transcribe: bool) -> Job:
        job = Job(
            id=uuid.uuid4().hex,
            input_path=input_path,
            smart_mode=smart_mode,
            transcribe=transcribe,
        )
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            for k, v in fields.items():
                setattr(job, k, v)


store = JobStore()
