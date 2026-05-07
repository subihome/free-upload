from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found in PATH")
    return path


def ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError("ffprobe not found in PATH")
    return path


def probe(video: Path) -> dict:
    out = subprocess.check_output(
        [
            ffprobe(),
            "-v", "error",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
            str(video),
        ]
    )
    return json.loads(out)


def has_audio(video: Path) -> bool:
    info = probe(video)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def extract_audio(video: Path, out_wav: Path) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg(), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_wav


def open_reader(video: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video}")
    return cap


def video_meta(video: Path) -> tuple[int, int, float, int]:
    cap = open_reader(video)
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return w, h, fps, n
    finally:
        cap.release()


def iter_frames(video: Path, stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    cap = open_reader(video)
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if idx % stride == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def write_video_with_audio(
    silent_video: Path, source_with_audio: Path, output: Path
) -> Path:
    """Mux audio from source onto the cleaned silent video."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if has_audio(source_with_audio):
        cmd = [
            ffmpeg(), "-y",
            "-i", str(silent_video),
            "-i", str(source_with_audio),
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(output),
        ]
    else:
        cmd = [
            ffmpeg(), "-y",
            "-i", str(silent_video),
            "-c:v", "copy",
            str(output),
        ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output
