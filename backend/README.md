# Smart Video Cleaner — backend

FastAPI service that, for an uploaded video:

1. Transcribes the speech with `faster-whisper` and emits an `.srt` file.
2. Samples frames, runs OCR (EasyOCR), clusters detected text boxes across time:
   - **Persistent** boxes (logo / watermark) → masked on every frame.
   - **Transient** boxes (subtitles) → masked only across the time window they appear.
3. Inpaints those masks frame-by-frame (OpenCV TELEA on CPU; LaMA if installed).
4. Muxes the original audio back onto the cleaned video.

The .srt is downloaded **separately** — subtitles are not burned into the video.

## Run

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# ffmpeg must be installed and on PATH

uvicorn app.main:app --reload --port 8000
```

## Endpoints

| Method | Path                          | What it does                           |
|--------|-------------------------------|----------------------------------------|
| POST   | `/api/jobs`                   | multipart upload → returns `{id,...}`  |
| GET    | `/api/jobs/{id}`              | job status + progress                  |
| GET    | `/api/jobs/{id}/video`        | cleaned `cleaned.mp4`                  |
| GET    | `/api/jobs/{id}/srt`          | generated `subtitles.srt`              |

Form fields on POST:

- `file` — the video (mp4/mov/mkv/webm/m4v/avi)
- `smart_mode` — `true` (default) — auto-detect watermark + subtitles
- `transcribe` — `true` (default) — also produce SRT

## Tuning

Configure via environment variables (prefix `APP_`) or `.env`:

| Var                            | Default     | Notes                                              |
|--------------------------------|-------------|----------------------------------------------------|
| `APP_WHISPER_MODEL`            | `base`      | `tiny` for speed, `large-v3` for quality           |
| `APP_WHISPER_DEVICE`           | `auto`      | `cpu` / `cuda`                                     |
| `APP_OCR_SAMPLE_FPS`           | `2.0`       | how densely to scan for text                       |
| `APP_PERSISTENT_MIN_RATIO`     | `0.6`       | fraction of samples a box must appear in to count  |
|                                |             | as a watermark                                     |
| `APP_MASK_DILATION_PX`         | `8`         | pad around detected boxes before inpainting        |
| `APP_USE_LAMA_IF_AVAILABLE`    | `true`      | use LaMA inpainter if `simple-lama-inpainting`     |
|                                |             | is installed (requires GPU for reasonable speed)   |

## Quality notes

- CPU-only inpainting via `cv2.inpaint` is fast but blurs textured backgrounds.
- For production-quality fills install `simple-lama-inpainting` (GPU) or replace
  `inpaint.py::_inpaint_frame` with E2FGVI / ProPainter (temporally coherent).
- Detection assumes the watermark stays in the same place. Animated watermarks
  need per-frame OCR (raise `APP_OCR_SAMPLE_FPS`) and a lower
  `APP_PERSISTENT_MIN_RATIO`.
