from __future__ import annotations

from pathlib import Path
from typing import Iterable

from ..config import settings


def _format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms = 0
        s += 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: Iterable[tuple[float, float, str]]) -> str:
    lines: list[str] = []
    for i, (start, end, text) in enumerate(segments, 1):
        text = text.strip()
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{_format_timestamp(start)} --> {_format_timestamp(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def transcribe_to_srt(audio_path: Path, srt_out: Path) -> Path:
    """Run faster-whisper and write an .srt file. Returns the path."""
    from faster_whisper import WhisperModel  # lazy import (heavy)

    device = settings.whisper_device
    compute_type = settings.whisper_compute_type
    if device == "auto":
        try:
            import torch  # type: ignore
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    model = WhisperModel(settings.whisper_model, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(
        str(audio_path),
        vad_filter=True,
        beam_size=1,
    )

    triples = ((seg.start, seg.end, seg.text) for seg in segments)
    srt_out.parent.mkdir(parents=True, exist_ok=True)
    srt_out.write_text(segments_to_srt(triples), encoding="utf-8")
    return srt_out
