import { forwardRef } from 'react';

const HeroTelemetry = forwardRef(function HeroTelemetry({ modelInfo, onStartVerification }, ref) {
  const { metrics } = modelInfo;
  const epochLabel = modelInfo.checkpoint_epoch ?? 19;
  const phaseLabel = modelInfo.checkpoint_phase ?? 2;
  const targetLayer = (modelInfo.gradcam_target_layer || 'features.8.0').toUpperCase();

  const telemetryCells = [
    {
      value: `${(metrics.in_domain_accuracy * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ACC · N=${metrics.in_domain_test_samples.toLocaleString('en-US')}`,
      borderClass: 'border-r border-b lg:border-b-0 border-electric-line',
    },
    {
      value: `${(metrics.in_domain_roc_auc * 100).toFixed(2)}%`,
      sub: `IN-DOMAIN ROC-AUC · F1 ${metrics.in_domain_f1.toFixed(4)}`,
      borderClass: 'border-b lg:border-b-0 lg:border-r border-electric-line',
    },
    {
      value: `${(metrics.cross_domain_fintech_auc * 100).toFixed(2)}%`,
      sub: 'FINTECH X-DOMAIN AUC',
      borderClass: 'border-r border-electric-line',
    },
    {
      value: metrics.dataset_images.toLocaleString('en-US'),
      sub: 'GRAPH-ISOLATED FACES',
      borderClass: '',
    },
  ];

  return (
    <section
      ref={ref}
      id="hero"
      aria-label="Forensic system overview"
      className="w-full min-h-[100svh] bg-electric text-on-electric pt-16 flex flex-col border-b border-hairline"
    >
      <div className="w-full max-w-[1280px] mx-auto flex-1 flex flex-col border-x border-electric-line">
        {/* 1. Top System Readiness Band */}
        <div className="border-b border-electric-line grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-electric-line">
          <div className="px-5 sm:px-8 py-3 font-mono text-[11px] tracking-[0.12em] text-white/90 uppercase">
            [ SYSTEM // FINTECH KYC FORENSICS ]
          </div>
          <div className="px-5 sm:px-8 py-3 font-mono text-[11px] tracking-[0.12em] text-white/90 uppercase tabular-nums">
            [ ENGINE // {(modelInfo.model_name || 'EFFICIENTNET-B2').toUpperCase()} · EP {epochLabel} · P{phaseLabel} ]
          </div>
          <div className="px-5 sm:px-8 py-3 font-mono text-[11px] tracking-[0.12em] text-white/90 uppercase tabular-nums">
            [ XAI // GRAD-CAM {targetLayer} ]
          </div>
        </div>

        {/* 2. Center Monumental Split Grid */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12">
          {/* Left Cell: Monumental Display Headline */}
          <div className="lg:col-span-8 lg:border-r border-b lg:border-b-0 border-electric-line px-5 sm:px-8 lg:px-12 py-10 sm:py-14 flex flex-col justify-center">
            <h1
              className="font-sans font-black uppercase text-white m-0"
              style={{
                fontSize: 'clamp(2.75rem, 7.5vw, 6.5rem)',
                lineHeight: 0.94,
                letterSpacing: '-0.04em',
              }}
            >
              <span className="block">SYNTHETIC</span>
              <span className="block">MEDIA</span>
              <span className="block">FORENSICS.</span>
            </h1>
          </div>

          {/* Right Cell: Summary + Action Cell */}
          <div className="lg:col-span-4 flex flex-col justify-between">
            <div className="p-6 sm:p-8 lg:p-10 flex-1 flex flex-col justify-between gap-6">
              <span className="font-mono text-[11px] tracking-[0.14em] text-white/75 uppercase">
                [ 00 // OPERATIONAL BRIEF ]
              </span>
              <p className="font-mono text-xs sm:text-[13px] leading-[1.65] text-white/95 m-0">
                Identity-isolated deepfake verification for portrait images and video streams with
                pixel-level Grad-CAM attribution.
              </p>
            </div>

            <div className="border-t border-electric-line">
              <button
                type="button"
                onClick={onStartVerification}
                className="w-full px-6 sm:px-8 py-6 bg-transparent hover:bg-white text-white hover:text-[#0038FF] font-mono font-semibold text-xs sm:text-sm tracking-[0.16em] uppercase flex items-center justify-between transition-colors duration-[240ms] ease-[cubic-bezier(0.22,1,0.36,1)] cursor-pointer"
              >
                <span>START VERIFICATION ↓</span>
                <span className="font-mono text-[11px] tracking-[0.1em] opacity-80 tabular-nums">
                  01
                </span>
              </button>
            </div>
          </div>
        </div>

        {/* 3. Bottom Telemetry Rail */}
        <div className="border-t border-electric-line grid grid-cols-2 lg:grid-cols-4">
          {telemetryCells.map((cell) => (
            <div
              key={cell.sub}
              className={`px-5 sm:px-8 py-5 sm:py-6 flex flex-col justify-between gap-2 hover:bg-white/10 transition-colors duration-200 ${cell.borderClass}`}
            >
              <span className="font-mono font-bold text-2xl sm:text-3xl lg:text-4xl text-white tabular-nums tracking-[-0.02em] leading-none">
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
});

export default HeroTelemetry;
