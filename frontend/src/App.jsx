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
import RevealBlock from './components/RevealBlock';
import SpecSheet from './components/SpecSheet';
import UploadPanel from './components/UploadPanel';
import VideoResultView from './components/VideoResultView';
import { useSmoothScroll } from './hooks/useSmoothScroll';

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
  const [overHero, setOverHero] = useState(true);
  const [modelInfo, setModelInfo] = useState(FALLBACK_MODEL_INFO);
  const [engineStatus, setEngineStatus] = useState('checking');

  const [file, setFile] = useState(null);
  const [mediaType, setMediaType] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [resultMediaType, setResultMediaType] = useState(null);
  const [requestId, setRequestId] = useState(null);

  const heroRef = useRef(null);
  const resultSectionRef = useRef(null);

  const { scrollToSection, scrollToTop } = useSmoothScroll();

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('dfds-theme', theme);
    } catch {
      // Ignore storage quota or private-mode errors
    }
  }, [theme]);

  useEffect(() => {
    const heroEl = heroRef.current;
    if (!heroEl || typeof IntersectionObserver === 'undefined') {
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        setOverHero(Boolean(entries[0]?.isIntersecting));
      },
      {
        rootMargin: '-65px 0px 0px 0px',
        threshold: 0,
      },
    );

    observer.observe(heroEl);
    return () => observer.disconnect();
  }, []);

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
      scrollToSection(resultSectionRef.current);
    }
  }, [result, scrollToSection]);

  const deviceLabel = (modelInfo.device || 'CPU').toUpperCase();
  const maxImageMb = modelInfo.limits?.max_image_mb ?? 50;
  const maxVideoMb = modelInfo.limits?.max_video_mb ?? 500;
  const maxSidePx = Math.round(Math.sqrt(modelInfo.limits?.max_image_pixels ?? 16777216));

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col">
      <Header
        theme={theme}
        overHero={overHero}
        onToggleTheme={handleToggleTheme}
        onNavigate={scrollToSection}
        onScrollTop={scrollToTop}
        engineStatus={engineStatus}
        deviceLabel={deviceLabel}
      />

      {/* Screen 1: Full-Viewport Electric Royal Blue Cover (100svh) */}
      <HeroTelemetry
        ref={heroRef}
        modelInfo={modelInfo}
        onStartVerification={() => scrollToSection('#workspace')}
      />

      {/* Screen 2: Calm Forensic Workspace */}
      <main className="w-full flex-1">
        <section id="workspace" aria-labelledby="workspace-band-heading" className="w-full border-b border-hairline">
          <div className="w-full max-w-[1280px] mx-auto border-x border-hairline">
            <RevealBlock>
              <div className="border-b border-hairline px-5 sm:px-8 lg:px-10 pt-14 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-4">
                <div>
                  <span className="font-mono text-xs tracking-[0.14em] text-secondary uppercase block">
                    [ 01 // MEDIA VERIFICATION ]
                  </span>
                  <h2
                    id="workspace-band-heading"
                    className="font-sans font-bold text-2xl sm:text-3xl tracking-[-0.025em] text-ink mt-2 m-0"
                  >
                    Inspect Portrait or Video Stream
                  </h2>
                </div>

                <div className="border border-hairline bg-surface px-3.5 py-2 font-mono text-[11px] tracking-[0.08em] text-secondary tabular-nums uppercase self-start md:self-auto">
                  IMG &lt;= {maxImageMb}MB  /  VID &lt;= {maxVideoMb}MB  /  &lt;= {maxSidePx}PX
                </div>
              </div>
            </RevealBlock>

            <RevealBlock delayMs={50}>
              <div className="p-5 sm:p-8 lg:p-10 flex flex-col gap-6">
                <UploadPanel
                  file={file}
                  mediaType={mediaType}
                  loading={loading}
                  error={error}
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
            </RevealBlock>
          </div>
        </section>

        {/* Screen 3: Interactive Brutalist Spec & Benchmark Matrix + Footer */}
        <SpecSheet onScrollTop={scrollToTop} />
      </main>
    </div>
  );
}
