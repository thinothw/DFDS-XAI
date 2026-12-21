function formatComputeValue(device, engineStatus) {
  if (engineStatus === 'offline') {
    return 'OFFLINE';
  }
  if (engineStatus === 'checking') {
    return 'CONNECTING';
  }
  const raw = (device || 'cpu').toLowerCase();
  if (raw === 'mps') return 'APPLE MPS - ONLINE';
  if (raw === 'cuda') return 'NVIDIA CUDA - ONLINE';
  return `${raw.toUpperCase()} - ONLINE`;
}

export default function HeroTelemetry({
  modelInfo,
  engineStatus,
  onLaunchVerification,
  onInspectBenchmarks,
}) {
  const { metrics } = modelInfo;
  const epochLabel = modelInfo.checkpoint_epoch ?? 19;
  const phaseLabel = modelInfo.checkpoint_phase ?? 2;
  const targetLayer = (modelInfo.gradcam_target_layer || 'features.8.0').toUpperCase();

  const ledgerRows = [
    ['MODEL', `${(modelInfo.model_name || 'EFFICIENTNET-B2').toUpperCase()} (RUN 5)`],
    ['CHECKPOINT', `PHASE ${phaseLabel} - EPOCH ${epochLabel}`],
    ['FACE DETECTOR', 'RETINAFACE >= 0.90 - 260x260'],
    ['ATTRIBUTION', `GRAD-CAM - ${targetLayer}`],
    ['COMPUTE', formatComputeValue(modelInfo.device, engineStatus)],
  ];

  const telemetryCells = [
    {
      testId: 'telemetry-col-1',
      value: `${(metrics.in_domain_accuracy * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ACC · N=${metrics.in_domain_test_samples.toLocaleString('en-US')}`,
      borderClass: 'border-r border-b lg:border-b-0 border-electric-line',
    },
    {
      testId: 'telemetry-col-2',
      value: `${(metrics.in_domain_roc_auc * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ROC-AUC · F1 ${metrics.in_domain_f1.toFixed(4)}`,
      borderClass: 'border-b lg:border-b-0 lg:border-r border-electric-line',
    },
    {
      testId: 'telemetry-col-3',
      value: `${(metrics.cross_domain_fintech_auc * 100).toFixed(2)}%`,
      sub: 'FINTECH X-DOMAIN AUC',
      borderClass: 'border-r border-electric-line',
    },
    {
      testId: 'telemetry-col-4',
      value: metrics.dataset_images.toLocaleString('en-US'),
      sub: 'GRAPH-ISOLATED FACES',
      borderClass: '',
    },
  ];

  return (
    <section
      id="hero"
      aria-label="Forensic system specification cover"
      className="w-full min-h-[calc(100svh-64px)] bg-electric text-on-electric flex flex-col border-b border-hairline"
    >
      <div
        data-testid="rail-hero"
        className="w-full max-w-[1280px] mx-auto flex-1 flex flex-col border-x border-electric-line box-border"
      >
        {/* 1. Top Full-Span Display Band */}
        <div className="border-b border-electric-line px-6 sm:px-10 py-10 lg:py-12">
          <p className="font-mono text-xs tracking-[0.14em] text-white/90 uppercase m-0 mb-4">
            [ DFDS-XAI // DEEPFAKE DETECTION ENGINE ]
          </p>
          <h1
            className="font-sans font-black uppercase text-white m-0"
            style={{
              fontSize: 'clamp(3rem, 6.8vw, 5.75rem)',
              lineHeight: 0.94,
              letterSpacing: '-0.04em',
            }}
          >
            <span className="block">SYNTHETIC MEDIA</span>
            <span className="block">FORENSICS.</span>
          </h1>
        </div>

        {/* 2. Middle 50/50 Functional Split on Unified 4-Column Master Grid */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-4">
          {/* Left 50% (col-span-2 -> exact 50% seam) */}
          <div
            data-testid="hero-split-left"
            className="lg:col-span-2 lg:border-r border-b lg:border-b-0 border-electric-line p-6 sm:p-10 flex flex-col justify-between gap-8"
          >
            <p className="font-mono text-sm sm:text-base leading-relaxed text-white/90 max-w-lg m-0">
              Detect deepfakes in images and videos with EfficientNet-B2 and Grad-CAM heatmaps
              showing which facial regions drove the verdict.
            </p>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onLaunchVerification}
                className="bg-white hover:bg-white/90 border border-white text-[#0038FF] px-5 sm:px-6 py-3.5 font-mono font-bold text-xs tracking-[0.14em] uppercase transition-colors duration-150 cursor-pointer"
              >
                LAUNCH VERIFICATION ↓
              </button>

              <button
                type="button"
                onClick={onInspectBenchmarks}
                className="bg-transparent hover:bg-[rgba(255,255,255,0.12)] border border-[rgba(255,255,255,0.45)] text-white px-5 sm:px-6 py-3.5 font-mono font-semibold text-xs tracking-[0.14em] uppercase transition-colors duration-150 cursor-pointer"
              >
                INSPECT BENCHMARKS ↗
              </button>
            </div>
          </div>

          {/* Right 50% (col-span-2): 5-Row Live Architectural Ledger */}
          <div
            data-testid="hero-split-right"
            className="lg:col-span-2 flex flex-col justify-between"
          >
            {ledgerRows.map(([label, value], idx) => (
              <div
                key={label}
                className={`flex-1 flex flex-wrap items-center justify-between gap-2 px-6 sm:px-10 py-3.5 font-mono text-xs uppercase tabular-nums ${
                  idx < ledgerRows.length - 1 ? 'border-b border-electric-line' : ''
                }`}
              >
                <span className="tracking-[0.12em] text-white/75">{label}</span>
                <span className="font-semibold tracking-[0.06em] text-white text-right">
                  {value}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* 3. Bottom 4-Column Live Telemetry Rail (0% / 25% / 50% / 75% / 100%) */}
        <div
          data-testid="hero-telemetry-dock"
          className="border-t border-electric-line grid grid-cols-2 lg:grid-cols-4"
        >
          {telemetryCells.map((cell) => (
            <div
              key={cell.testId}
              data-testid={cell.testId}
              className={`col-span-1 px-6 sm:px-8 py-5 flex flex-col justify-between gap-1.5 hover:bg-[rgba(255,255,255,0.10)] transition-colors duration-200 ${cell.borderClass}`}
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
