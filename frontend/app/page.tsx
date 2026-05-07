"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Job = {
  id: string;
  status:
    | "queued"
    | "transcribing"
    | "detecting"
    | "inpainting"
    | "muxing"
    | "done"
    | "failed";
  progress: number;
  message: string;
  error: string | null;
  smart_mode: boolean;
  transcribe: boolean;
  video_ready: boolean;
  srt_ready: boolean;
};

const STATUS_LABEL: Record<Job["status"], string> = {
  queued: "대기 중",
  transcribing: "음성 → 자막 변환",
  detecting: "워터마크 / 자막 영역 검출",
  inpainting: "영상 복원 중",
  muxing: "오디오 결합",
  done: "완료",
  failed: "실패",
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [smartMode, setSmartMode] = useState(true);
  const [transcribe, setTranscribe] = useState(true);
  const [job, setJob] = useState<Job | null>(null);
  const [drag, setDrag] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Poll job status while in progress.
  useEffect(() => {
    if (!job) return;
    if (job.status === "done" || job.status === "failed") return;
    const t = setInterval(async () => {
      const r = await fetch(`/api/jobs/${job.id}`);
      if (!r.ok) return;
      setJob(await r.json());
    }, 1500);
    return () => clearInterval(t);
  }, [job]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (f) setFile(f);
  }, []);

  const submit = async () => {
    if (!file) return;
    setSubmitting(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("smart_mode", String(smartMode));
      fd.append("transcribe", String(transcribe));
      const r = await fetch("/api/jobs", { method: "POST", body: fd });
      if (!r.ok) {
        const t = await r.text();
        throw new Error(t || `HTTP ${r.status}`);
      }
      setJob(await r.json());
    } catch (e: any) {
      setError(e?.message ?? String(e));
    } finally {
      setSubmitting(false);
    }
  };

  const reset = () => {
    setJob(null);
    setFile(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const pillClass =
    job?.status === "done" ? "status-pill done"
    : job?.status === "failed" ? "status-pill failed"
    : "status-pill";

  return (
    <main>
      <div className="card">
        <h1>Smart Video Cleaner</h1>
        <p className="subtitle">
          영상 안의 워터마크와 자막을 자동으로 제거하고, 음성에서 별도 SRT 파일을 만들어 드려요.
        </p>

        {!job && (
          <>
            <label
              className={`dropzone ${drag ? "drag" : ""}`}
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
              onDragLeave={() => setDrag(false)}
              onDrop={onDrop}
            >
              <input
                ref={inputRef}
                type="file"
                accept="video/*"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
              {file ? (
                <div>
                  <strong>{file.name}</strong>
                  <div style={{ marginTop: 4, fontSize: 12 }}>
                    {(file.size / (1024 * 1024)).toFixed(1)} MB · 클릭하여 다른 파일 선택
                  </div>
                </div>
              ) : (
                <div>
                  <strong>영상을 끌어다 놓거나 클릭해서 업로드</strong>
                  <div style={{ marginTop: 4, fontSize: 12 }}>mp4 · mov · mkv · webm</div>
                </div>
              )}
            </label>

            <div className="options">
              <label>
                <input
                  type="checkbox"
                  checked={smartMode}
                  onChange={(e) => setSmartMode(e.target.checked)}
                />
                Smart 모드 (워터마크/자막 자동 검출)
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={transcribe}
                  onChange={(e) => setTranscribe(e.target.checked)}
                />
                .srt 자막 생성
              </label>
            </div>

            <div className="row">
              <button
                className="primary"
                disabled={!file || submitting}
                onClick={submit}
              >
                {submitting ? "업로드 중..." : "처리 시작"}
              </button>
              {error && <div className="error" style={{ flex: 1 }}>{error}</div>}
            </div>
          </>
        )}

        {job && (
          <div className="progress">
            <div className="statusline">
              <div>
                <span className={pillClass}>{STATUS_LABEL[job.status]}</span>
                {job.message && (
                  <span style={{ marginLeft: 8, color: "var(--muted)", fontSize: 12 }}>
                    {job.message}
                  </span>
                )}
              </div>
              <div style={{ color: "var(--muted)", fontSize: 12 }}>
                {Math.round(job.progress * 100)}%
              </div>
            </div>
            <div className="bar"><div style={{ width: `${job.progress * 100}%` }} /></div>

            {(job.video_ready || job.srt_ready || job.status === "done") && (
              <div className="downloads">
                <div className="download-card">
                  <h3>워터마크 제거 영상</h3>
                  <p>오디오는 원본 그대로 유지돼요.</p>
                  <a
                    href={job.video_ready ? `/api/jobs/${job.id}/video` : "#"}
                    className={job.video_ready ? "" : "disabled"}
                    download
                  >
                    cleaned.mp4 받기
                  </a>
                </div>
                <div className="download-card">
                  <h3>자막 (.srt)</h3>
                  <p>영상에 박지 않고 별도 파일로 제공돼요.</p>
                  <a
                    href={job.srt_ready ? `/api/jobs/${job.id}/srt` : "#"}
                    className={job.srt_ready ? "" : "disabled"}
                    download
                  >
                    subtitles.srt 받기
                  </a>
                </div>
              </div>
            )}

            {job.error && <div className="error">{job.error}</div>}

            <div style={{ marginTop: 16 }}>
              <button className="ghost" onClick={reset}>
                새 영상 처리
              </button>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
