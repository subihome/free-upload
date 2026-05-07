# Smart Video Cleaner

vmake.ai의 watermark remover와 같은 흐름을 직접 구현한 오픈 스택입니다.
영상을 올리면 다음 두 가지를 동시에 처리합니다.

1. **워터마크 / 자막 자동 제거** — 프레임을 샘플링해서 OCR로 텍스트 영역을 찾고,
   같은 위치에서 자주 나타나면 워터마크, 잠깐만 나타나면 자막으로 분류한 뒤
   해당 영역을 인페인팅해서 채워 넣습니다.
2. **자막 자동 생성 (.srt)** — `faster-whisper`로 오디오를 STT 변환하여
   **별도 .srt 파일**로 다운받을 수 있습니다 (영상에 박히지 않습니다).

```
[upload]
   │
   ├─► faster-whisper ───────────────► subtitles.srt
   │
   └─► EasyOCR (sampled frames)
            │
            └─► persistent boxes  ──► always-mask  ─┐
                transient boxes   ──► time-mask    ─┴─► cv2.inpaint / LaMA
                                                        │
                                                        └─► cleaned.mp4
```

## 구성

- `backend/` — FastAPI 서비스 (Python 3.10+, ffmpeg 필요)
- `frontend/` — Next.js 14 업로드 UI

## 빠른 실행

터미널 두 개를 띄워 두 서비스를 모두 띄우면 됩니다.

```bash
# 1) 백엔드
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 2) 프런트
cd frontend
npm install
npm run dev   # http://localhost:3000
```

브라우저에서 `http://localhost:3000` 열고 영상을 업로드하면 진행 상황이 표시되고,
완료되면 `cleaned.mp4`와 `subtitles.srt`를 각각 받을 수 있습니다.

## 한계와 다음 단계

- CPU 인페인팅(`cv2.inpaint`)은 빠르지만 텍스처가 풍부한 배경에서는 흐리게 처리됩니다.
  더 좋은 결과는 GPU + LaMA, 혹은 시간적으로 일관된 ProPainter / E2FGVI 가 필요합니다.
- 움직이는 워터마크는 `APP_OCR_SAMPLE_FPS`를 올리고 `APP_PERSISTENT_MIN_RATIO`를
  내려서 다루세요.
- 작업 큐는 인메모리입니다. 다중 워커 / 영속 큐가 필요하면 Redis + RQ/Celery로 교체하세요.
- 자세한 백엔드 옵션은 `backend/README.md` 참고.
