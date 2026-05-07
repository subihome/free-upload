from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..config import settings
from .video_io import iter_frames, video_meta

# Lazy global reader so we only build the OCR model once per process.
_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr  # lazy
        try:
            import torch  # type: ignore
            gpu = bool(torch.cuda.is_available())
        except Exception:
            gpu = False
        _reader = easyocr.Reader(list(settings.ocr_languages), gpu=gpu, verbose=False)
    return _reader


@dataclass
class TextBox:
    """An axis-aligned bounding box in pixel space, with frame index it came from."""
    frame_idx: int
    x1: int
    y1: int
    x2: int
    y2: int
    text: str = ""

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def as_xyxy(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2


def _quad_to_aabb(quad) -> tuple[int, int, int, int]:
    pts = np.array(quad, dtype=np.float32).reshape(-1, 2)
    x1 = int(np.floor(pts[:, 0].min()))
    y1 = int(np.floor(pts[:, 1].min()))
    x2 = int(np.ceil(pts[:, 0].max()))
    y2 = int(np.ceil(pts[:, 1].max()))
    return x1, y1, x2, y2


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(1, union)


@dataclass
class Cluster:
    """A spatially-stable group of OCR boxes, possibly spanning many frames."""
    boxes: list[TextBox] = field(default_factory=list)

    def merged_aabb(self) -> tuple[int, int, int, int]:
        x1 = min(b.x1 for b in self.boxes)
        y1 = min(b.y1 for b in self.boxes)
        x2 = max(b.x2 for b in self.boxes)
        y2 = max(b.y2 for b in self.boxes)
        return x1, y1, x2, y2

    def frame_indices(self) -> set[int]:
        return {b.frame_idx for b in self.boxes}


@dataclass
class DetectionResult:
    width: int
    height: int
    persistent: list[Cluster]               # watermarks / channel logos
    transient: list[Cluster]                # subtitle-like text
    sampled_frame_indices: list[int]        # frames we ran OCR on


def detect_text_regions(video_path, progress_cb=None) -> DetectionResult:
    """Sample frames, run OCR, and cluster boxes into persistent vs transient."""
    w, h, fps, n = video_meta(video_path)
    if n <= 0:
        n = int(fps * 60)  # fallback estimate

    sample_every = max(1, int(round(fps / max(0.1, settings.ocr_sample_fps))))
    sampled: list[int] = []
    raw: list[TextBox] = []

    reader = _get_reader()
    frames_iter = iter_frames(video_path, stride=sample_every)
    total_samples_est = max(1, n // sample_every)

    for i, (idx, frame) in enumerate(frames_iter):
        # Downscale large frames to keep OCR fast.
        scale = 1.0
        if max(frame.shape[:2]) > 1280:
            scale = 1280 / max(frame.shape[:2])
            small = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
        else:
            small = frame

        try:
            results = reader.readtext(small, detail=1, paragraph=False)
        except Exception:
            results = []

        sampled.append(idx)
        for quad, text, conf in results:
            if conf is not None and conf < 0.3:
                continue
            x1, y1, x2, y2 = _quad_to_aabb(quad)
            if scale != 1.0:
                x1, y1, x2, y2 = (int(v / scale) for v in (x1, y1, x2, y2))
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w, x2))
            y2 = max(0, min(h, y2))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            raw.append(TextBox(frame_idx=idx, x1=x1, y1=y1, x2=x2, y2=y2, text=text or ""))

        if progress_cb:
            progress_cb(min(0.99, (i + 1) / total_samples_est))

    clusters = _cluster_boxes(raw, iou_threshold=settings.persistent_iou_threshold)

    persistent: list[Cluster] = []
    transient: list[Cluster] = []
    n_samples = max(1, len(sampled))
    for c in clusters:
        ratio = len(c.frame_indices()) / n_samples
        if ratio >= settings.persistent_min_ratio:
            persistent.append(c)
        else:
            transient.append(c)

    return DetectionResult(
        width=w,
        height=h,
        persistent=persistent,
        transient=transient,
        sampled_frame_indices=sampled,
    )


def _cluster_boxes(boxes: list[TextBox], iou_threshold: float) -> list[Cluster]:
    clusters: list[Cluster] = []
    for box in boxes:
        bb = box.as_xyxy()
        best: Optional[Cluster] = None
        best_iou = 0.0
        for c in clusters:
            i = _iou(bb, c.merged_aabb())
            if i > best_iou:
                best_iou = i
                best = c
        if best is not None and best_iou >= iou_threshold:
            best.boxes.append(box)
        else:
            clusters.append(Cluster(boxes=[box]))
    return clusters


def build_persistent_mask(detection: DetectionResult, dilation: int) -> np.ndarray:
    """A single mask applied to every frame (watermark / logo)."""
    mask = np.zeros((detection.height, detection.width), dtype=np.uint8)
    for c in detection.persistent:
        x1, y1, x2, y2 = c.merged_aabb()
        mask[y1:y2, x1:x2] = 255
    if dilation > 0 and mask.any():
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation * 2 + 1, dilation * 2 + 1))
        mask = cv2.dilate(mask, k)
    return mask


def build_transient_intervals(
    detection: DetectionResult, fps: float, hold_seconds: float = 1.0
) -> list[tuple[int, int, tuple[int, int, int, int]]]:
    """Time intervals during which subtitle-like boxes should be masked.

    Each entry is (start_frame_inclusive, end_frame_exclusive, (x1,y1,x2,y2)).
    We extend each detected sample by +/- hold_seconds so subs covering a few
    sampled frames are masked across their full visible duration.
    """
    hold = max(1, int(round(fps * hold_seconds)))
    intervals: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for c in detection.transient:
        bbox = c.merged_aabb()
        for f in sorted(c.frame_indices()):
            intervals.append((max(0, f - hold), f + hold, bbox))
    intervals.sort(key=lambda x: (x[2], x[0]))
    return intervals
