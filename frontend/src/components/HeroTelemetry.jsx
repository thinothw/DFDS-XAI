import ForensicReticle from './ForensicReticle';

export default function HeroTelemetry({
  modelInfo,
  onLaunchVerification,
  onInspectBenchmarks,
}) {
  const { metrics } = modelInfo;
  const epochLabel = modelInfo.checkpoint_epoch ?? 19;
  const phaseLabel = modelInfo.checkpoint_phase ?? 2;

  const telemetryCells = [
    {
      value: `${(metrics.in_domain_accuracy * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ACC · N=${metrics.in_domain_test_samples.toLocaleString('en-US')}`,
      borderClass: 'border-r border-b lg:border-b-0 border-[rgba(255,255,255,0.24)]',
    },
    {
      value: `${(metrics.in_domain_roc_auc * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ROC-AUC · F1 ${metrics.in_domain_f1.toFixed(4)}`,
      borderClass: 'border-b lg:border-b-0 lg:border-r border-[rgba(255,255,255,0.24)]',
    },
    {
      value: `${(metrics.cross_domain_fintech_auc * 100).toFixed(2)}%`,
      sub: 'FINTECH X-DOMAIN AUC',
      borderClass: 'border-r border-[rgba(255,255,255,0.24)]',
    },
    {
      value: metrics.dataset_images.toLocaleString('en-US'),
      sub: 'GRAPH-ISOLATED FACES',
      borderClass: '',
    },
  ];

  return (
    <section
      id="hero"
      aria-label="Forensic system overview"
      className="w-full min-h-[100svh] bg-canvas text-ink pt-16 flex flex-col border-b border-hairline"
    >
      <div className="w-full max-w-[1280px] mx-auto flex-1 flex flex-col border-x border-hairline">
        {/* A. Main Asymmetric Split */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12">
          {/* Left Cell: Metadata, Monumental Display Headline, Description & Dual CTAs */}
          <div className="lg:col-span-7 lg:border-r border-b lg:border-b-0 border-hairline p-6 sm:p-10 lg:px-14 lg:py-11 flex flex-col justify-between gap-6">
            <div className="font-mono text-[11px] sm:text-xs tracking-[0.14em] text-secondary uppercase tabular-nums">
              [ ENGINE v2.0 // {(modelInfo.model_name || 'EFFICIENTNET-B2').toUpperCase()} · EP {epochLabel} · P{phaseLabel} ]
            </div>

            <div className="my-auto py-2">
              <h1
                className="font-sans font-black uppercase text-ink m-0"
                style={{
                  fontSize: 'clamp(2.75rem, 5.8vw, 5.25rem)',
                  lineHeight: 0.95,
                  letterSpacing: '-0.04em',
                }}
              >
                <span className="block">SYNTHETIC</span>
                <span className="block">MEDIA</span>
                <span className="block">
                  FORENSICS<span className="text-electric">.</span>
                </span>
              </h1>
            </div>

            <div>
              <p className="font-mono text-xs sm:text-[13px] leading-[1.65] text-secondary max-w-lg m-0">
                Identity-isolated deepfake verification for portrait images and video streams with
                pixel-level Grad-CAM spatial attribution.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-5">
                <button
                  type="button"
                  onClick={onLaunchVerification}
                  className="bg-electric hover:bg-electric-deep border border-electric hover:border-electric-deep text-on-electric px-5 sm:px-6 py-3.5 font-mono font-semibold text-xs tracking-[0.14em] uppercase transition-colors duration-200 cursor-pointer"
                >
                  LAUNCH VERIFICATION ↓
                </button>

                <button
                  type="button"
                  onClick={onInspectBenchmarks}
                  className="border border-strong bg-canvas hover:bg-cta text-ink hover:text-cta-ink px-5 sm:px-6 py-3.5 font-mono font-semibold text-xs tracking-[0.14em] uppercase transition-colors duration-200 cursor-pointer"
                >
                  INSPECT BENCHMARKS ↗
                </button>
              </div>
            </div>
          </div>

          {/* Right Cell: Coordinate Backdrop + Forensic Alignment Reticle */}
          <div className="lg:col-span-5 p-6 sm:p-10 flex items-center justify-center relative bg-canvas overflow-hidden">
            {/* Subtle Architectural Coordinate Hairlines */}
            <svg
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 w-full h-full text-hairline opacity-65"
              xmlns="http://www.w3.org/2000/svg"
            >
              <defs>
                <pattern
                  id="forensic-coord-grid"
                  width="32"
                  height="32"
                  patternUnits="userSpaceOnUse"
                >
                  <path
                    d="M 32 0 L 0 0 0 32"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="0.75"
                  />
                </pattern>
              </defs>
              <rect width="100%" height="100%" fill="url(#forensic-coord-grid)" />
            </svg>

            <ForensicReticle targetLayer={modelInfo.gradcam_target_layer || 'features.8.0'} />
          </div>
        </div>

        {/* B. Bottom Electric Royal Blue Telemetry Dock */}
        <div
          data-testid="hero-telemetry-dock"
          className="border-t border-hairline bg-electric text-on-electric grid grid-cols-2 lg:grid-cols-4"
        >
          {telemetryCells.map((cell) => (
            <div
              key={cell.sub}
              className={`px-5 sm:px-8 py-4 sm:py-5 flex flex-col justify-between gap-1.5 hover:bg-[rgba(255,255,255,0.12)] transition-colors duration-200 ${cell.borderClass}`}
            >
              <span className="font-mono font-bold text-2xl sm:text-3xl text-white tabular-nums tracking-[-0.02em] leading-none">
                {cell.value}
              </span>
              <span className="font-mono text-[10px] sm:text-[11px] tracking-[0.1em] text-white/85 uppercase tabular-nums">
                {cell.sub}
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
