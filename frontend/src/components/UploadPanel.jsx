import { useRef, useState } from 'react';

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadPanel({
  file,
  mediaType,
  loading,
  error,
  limits,
  onSelectFile,
  onClear,
  onAnalyse,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const maxImageMb = limits?.max_image_mb ?? 50;
  const maxVideoMb = limits?.max_video_mb ?? 500;

  function openFilePicker() {
    if (loading) return;
    inputRef.current?.click();
  }

  function handleInputChange(e) {
    const selected = e.target.files?.[0];
    if (selected) {
      onSelectFile(selected);
    }
    e.target.value = '';
  }

  function handleDragEnter(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!loading) setDragging(true);
  }

  function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!loading) setDragging(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!e.currentTarget.contains(e.relatedTarget)) {
      setDragging(false);
    }
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
    if (loading) return;
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) {
      onSelectFile(dropped);
    }
  }

  return (
    <section className="border border-hairline bg-surface" aria-label="Media upload workspace">
      <div className="border-b border-hairline px-4 py-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
          00 // MEDIA INGEST &amp; VERIFICATION
        </span>
        <span className="font-mono text-[11px] text-muted tabular-nums">
          IMG &lt;= {maxImageMb}MB · VID &lt;= {maxVideoMb}MB
        </span>
      </div>

      <input
        ref={inputRef}
        type="file"
        data-testid="media-file-input"
        aria-label="Upload image or video for deepfake analysis"
        accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,.jpg,.jpeg,.png,.webp,.mp4,.mov,.avi,.mkv"
        className="hidden"
        onChange={handleInputChange}
      />

      <div className="p-4 sm:p-5">
        <div
          role="button"
          tabIndex={loading ? -1 : 0}
          onClick={openFilePicker}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              openFilePicker();
            }
          }}
          onDragEnter={handleDragEnter}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`border px-4 py-7 sm:py-8 flex flex-col items-center justify-center text-center transition-colors duration-100 ${
            loading ? 'cursor-not-allowed opacity-60' : 'cursor-pointer'
          } ${
            dragging
              ? 'border-strong bg-subtle'
              : 'border-dashed border-hairline hover:border-strong bg-canvas'
          }`}
        >
          <div className="w-9 h-9 border border-hairline bg-surface flex items-center justify-center mb-3">
            <svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              aria-hidden="true"
              className="text-ink"
            >
              <path
                d="M8 11V3M8 3L4.5 6.5M8 3L11.5 6.5M2.5 13.5H13.5"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="square"
                strokeLinejoin="miter"
              />
            </svg>
          </div>

          <p className="font-sans font-medium text-sm text-ink m-0">
            {dragging ? 'Release file to stage for forensic inspection' : 'Drop portrait image or video stream here'}
          </p>
          <p className="font-mono text-[11px] text-secondary mt-1.5 mb-3.5 m-0">
            JPG · JPEG · PNG · WEBP · MP4 · MOV · AVI · MKV
          </p>

          <span className="inline-block border border-hairline bg-surface px-3.5 py-1.5 font-mono text-[11px] tracking-[0.12em] uppercase text-ink">
            BROWSE FILESYSTEM
          </span>
        </div>
      </div>

      {file && (
        <div className="border-t border-hairline bg-subtle px-4 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="border border-strong bg-canvas px-2 py-0.5 font-mono text-[10px] tracking-[0.12em] uppercase text-ink shrink-0">
              {mediaType === 'video' ? 'VIDEO' : 'IMAGE'}
            </span>
            <span className="font-mono text-xs text-ink truncate" title={file.name}>
              {file.name}
            </span>
            <span className="font-mono text-xs text-secondary tabular-nums shrink-0">
              {formatBytes(file.size)}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              disabled={loading}
              onClick={() => {
                if (inputRef.current) inputRef.current.value = '';
                onClear();
              }}
              className="border border-hairline hover:border-strong disabled:opacity-40 bg-canvas text-secondary hover:text-ink font-mono text-xs tracking-[0.1em] uppercase px-3.5 py-2 min-h-[38px] transition-colors duration-100 cursor-pointer disabled:cursor-not-allowed"
            >
              CLEAR
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={onAnalyse}
              className="bg-cta hover:bg-cta-hover disabled:opacity-40 text-cta-ink font-mono font-semibold text-xs tracking-[0.12em] uppercase px-5 py-2 min-h-[38px] transition-colors duration-100 cursor-pointer disabled:cursor-not-allowed"
            >
              {loading ? 'RUNNING...' : 'ANALYSE MEDIA'}
            </button>
          </div>
        </div>
      )}

      {loading && (
        <div className="border-t border-hairline bg-canvas">
          <div className="h-[2px] w-full bg-hairline overflow-hidden">
            <div className="forensic-scan-bar" />
          </div>
          <div className="px-4 py-2.5 flex items-center justify-between gap-2">
            <span className="font-mono text-[11px] tracking-[0.08em] text-secondary uppercase">
              {mediaType === 'video'
                ? 'SAMPLING FRAMES & RUNNING EFFICIENTNET-B2 + TOP-3 GRAD-CAM...'
                : 'EXTRACTING FACE & RUNNING EFFICIENTNET-B2 + GRAD-CAM...'}
            </span>
            <span className="font-mono text-[11px] text-muted uppercase shrink-0">
              ACTIVE
            </span>
          </div>
        </div>
      )}

      {error && !loading && (
        <div
          role="alert"
          className="border-t border-hairline border-l-2 border-l-fake bg-fake-bg px-4 py-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 mb-1">
            <span className="font-mono font-semibold text-[11px] tracking-[0.12em] text-fake uppercase">
              {error.codeLabel || 'ERROR'}
            </span>
            {error.requestId && (
              <span className="font-mono text-[11px] text-secondary tabular-nums">
                REQ ID: {error.requestId}
              </span>
            )}
          </div>
          <p className="font-sans text-xs sm:text-sm text-ink m-0 leading-relaxed">
            {error.detail}
          </p>
        </div>
      )}
    </section>
  );
}
