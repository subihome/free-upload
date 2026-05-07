from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..config import settings
from .detect import (
    DetectionResult,
    build_persistent_mask,
    build_transient_intervals,
)
from .video_io import open_reader, video_meta


def _try_load_lama():
    if not settings.use_lama_if_available:
        return None
    try:
        from simple_lama_inpainting import SimpleLama  # type: ignore
        return SimpleLama()
    except Exception:
        return None


def _inpaint_frame(frame: np.ndarray, mask: np.ndarray, lama) -> np.ndarray:
    if not mask.any():
        return frame
    if lama is not None:
        # SimpleLama expects PIL; convert.
        from PIL import Image  # type: ignore
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        m = Image.fromarray(mask)
        out = lama(img, m)
        out_np = np.array(out)
        return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def inpaint_video(
    src_video: Path,
    detection: DetectionResult,
    silent_out: Path,
    progress_cb=None,
) -> Path:
    """Apply per-frame masks (persistent + transient) and write a silent mp4.

    Audio is muxed back later in video_io.write_video_with_audio.
    """
    w, h, fps, n = video_meta(src_video)
    # Persistent mask is already dilated by build_persistent_mask.
    persistent_mask = build_persistent_mask(detection, dilation=settings.mask_dilation_px)
    intervals = build_transient_intervals(detection, fps=fps)
    intervals.sort(key=lambda x: x[0])

    dilation = settings.mask_dilation_px
    transient_kernel = (
        cv2.getStructuringElement(cv2.MORPH_RECT, (dilation * 2 + 1, dilation * 2 + 1))
        if dilation > 0
        else None
    )

    lama = _try_load_lama()

    silent_out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent_out), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open writer for {silent_out}")

    cap = open_reader(src_video)
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            mask = persistent_mask.copy()
            transient_mask = None
            for start, end, (x1, y1, x2, y2) in intervals:
                if start > idx:
                    break
                if start <= idx < end:
                    if transient_mask is None:
                        transient_mask = np.zeros_like(persistent_mask)
                    transient_mask[y1:y2, x1:x2] = 255
            if transient_mask is not None:
                if transient_kernel is not None:
                    transient_mask = cv2.dilate(transient_mask, transient_kernel)
                mask = cv2.bitwise_or(mask, transient_mask)

            out_frame = _inpaint_frame(frame, mask, lama)
            writer.write(out_frame)

            idx += 1
            if progress_cb and n > 0 and idx % 5 == 0:
                progress_cb(min(0.99, idx / n))
    finally:
        cap.release()
        writer.release()

    return silent_out
