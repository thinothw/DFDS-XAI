import { useCallback, useEffect, useRef, useState } from 'react';
import {
  FALLBACK_MODEL_INFO,
  classifyAndValidateFile,
  fetchModelInfo,
  predictImage,
  predictVideo,
} from './api/client';
import Header from './components/Header';
import HeroTelemetry from './components/HeroTelemetry';
import ImageResultView from './components/ImageResultView';
import SpecSheet from './components/SpecSheet';
import UploadPanel from './components/UploadPanel';
import VideoResultView from './components/VideoResultView';

function getInitialTheme() {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
  }
  try {
    const saved = localStorage.getItem('dfds-theme');
    return saved === 'light' ? 'light' : 'dark';
  } catch {
    return 'dark';
  }
}

export default function App() {
  const [theme, setTheme] = useState(getInitialTheme);
  const [modelInfo, setModelInfo] = useState(FALLBACK_MODEL_INFO);
  const [engineStatus, setEngineStatus] = useState('checking');

  const [file, setFile] = useState(null);
  const [mediaType, setMediaType] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [resultMediaType, setResultMediaType] = useState(null);
  const [requestId, setRequestId] = useState(null);

  const resultSectionRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('dfds-theme', theme);
    } catch {
      // Ignore storage quota or private-mode errors
    }
  }, [theme]);

  useEffect(() => {
    let active = true;

    async function loadEngineMetadata() {
      try {
        const info = await fetchModelInfo();
        if (!active) return;
        setModelInfo(info);
        setEngineStatus('online');
      } catch {
        if (!active) return;
        setModelInfo(FALLBACK_MODEL_INFO);
        setEngineStatus('offline');
      }
    }

    loadEngineMetadata();
    return () => {
      active = false;
    };
  }, []);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const handleSelectFile = useCallback(
    (selectedFile) => {
      const check = classifyAndValidateFile(selectedFile, modelInfo.limits);
      setResult(null);
      setResultMediaType(null);
      setRequestId(null);

      if (check.error) {
        setFile(null);
        setMediaType(null);
        setError(check.error);
        return;
      }

      setFile(selectedFile);
      setMediaType(check.mediaType);
      setError(null);
    },
    [modelInfo.limits],
  );

  const handleReset = useCallback(() => {
    setFile(null);
    setMediaType(null);
    setLoading(false);
    setError(null);
    setResult(null);
    setResultMediaType(null);
    setRequestId(null);
  }, []);

  const handleAnalyse = useCallback(async () => {
    if (!file || !mediaType || loading) return;

    setLoading(true);
    setError(null);
    setResult(null);
    setResultMediaType(null);
    setRequestId(null);

    try {
      const response =
        mediaType === 'video' ? await predictVideo(file) : await predictImage(file);
      setResult(response.data);
      setResultMediaType(mediaType);
      setRequestId(response.requestId);
      setEngineStatus('online');
    } catch (err) {
      setError(err);
      if (err?.status === 0 || err?.status === 503) {
        setEngineStatus('offline');
      }
    } finally {
      setLoading(false);
    }
  }, [file, mediaType, loading]);

  useEffect(() => {
    if (result && resultSectionRef.current) {
      resultSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [result]);

  const deviceLabel = (modelInfo.device || 'CPU').toUpperCase();

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col">
      <Header
        theme={theme}
        onToggleTheme={handleToggleTheme}
        engineStatus={engineStatus}
        deviceLabel={deviceLabel}
      />

      <main className="w-full max-w-5xl mx-auto px-4 sm:px-6 flex-1">
        <HeroTelemetry modelInfo={modelInfo} />

        <div className="flex flex-col gap-5">
          <UploadPanel
            file={file}
            mediaType={mediaType}
            loading={loading}
            error={error}
            limits={modelInfo.limits}
            onSelectFile={handleSelectFile}
            onClear={handleReset}
            onAnalyse={handleAnalyse}
          />

          {result && resultMediaType === 'image' && (
            <div ref={resultSectionRef}>
              <ImageResultView
                result={result}
                requestId={requestId}
                modelInfo={modelInfo}
                deviceLabel={deviceLabel}
                onReset={handleReset}
              />
            </div>
          )}

          {result && resultMediaType === 'video' && (
            <div ref={resultSectionRef}>
              <VideoResultView
                result={result}
                requestId={requestId}
                modelInfo={modelInfo}
                deviceLabel={deviceLabel}
                onReset={handleReset}
              />
            </div>
          )}
        </div>

        <SpecSheet />
      </main>
    </div>
  );
}
