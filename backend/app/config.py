from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", env_file=".env", extra="ignore")

    storage_dir: Path = Path(__file__).resolve().parent.parent / "storage"

    # Whisper
    whisper_model: str = "base"          # tiny / base / small / medium / large-v3
    whisper_device: str = "auto"         # auto / cpu / cuda
    whisper_compute_type: str = "auto"   # auto / int8 / float16

    # OCR
    ocr_languages: tuple[str, ...] = ("ko", "en")
    ocr_sample_fps: float = 2.0          # frames per second to scan for text
    persistent_iou_threshold: float = 0.5
    persistent_min_ratio: float = 0.6    # box must appear in >=60% of samples to count as watermark

    # Inpainting
    mask_dilation_px: int = 8
    use_lama_if_available: bool = True

    # Limits
    max_upload_mb: int = 500


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
