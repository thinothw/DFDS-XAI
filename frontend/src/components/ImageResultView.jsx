export default function ImageResultView({ result, requestId, modelInfo, deviceLabel, onReset }) {
  const isFake = result.prediction === 'Fake';
  const confidencePct = (result.confidence * 100).toFixed(2);
  const fakePct = (result.fake_probability * 100).toFixed(2);
  const realPct = (result.real_probability * 100).toFixed(2);
  const latencySec = (result.inference_time_ms / 1000).toFixed(2);
  const modelAucPct = (modelInfo.metrics.in_domain_roc_auc * 100).toFixed(2);

  const metaCells = [
    ['FAKE PROB', `${fakePct}%`],
    ['REAL PROB', `${realPct}%`],
    ['LATENCY', `${latencySec} s`],
    ['COMPUTE', deviceLabel],
    ['TARGET LAYER', modelInfo.gradcam_target_layer || 'features.8.0'],
    ['MODEL AUC', `${modelAucPct}%`],
  ];

  return (
    <section aria-label="Single image forensic result">
      <div className="border border-hairline bg-surface grid grid-cols-1 lg:grid-cols-12">
        {/* Left Column: Verdict & Telemetry */}
        <div className="lg:col-span-5 border-b lg:border-b-0 lg:border-r border-hairline flex flex-col justify-between">
          <div>
            <div className="border-b border-hairline px-5 py-3 flex items-center justify-between gap-2">
              <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                VERDICT · SINGLE IMAGE
              </span>
              {requestId && (
                <span className="font-mono text-[11px] text-muted tabular-nums">
                  REQ {requestId}
                </span>
              )}
            </div>

            <div className="p-5 sm:p-6">
              <div className="flex items-baseline justify-between gap-3">
                <div
                  className={`inline-flex items-center gap-2 px-3 py-1 border ${
                    isFake
                      ? 'border-fake bg-fake-bg text-fake'
                      : 'border-real bg-real-bg text-real'
                  }`}
                >
                  <span className={`w-2 h-2 inline-block ${isFake ? 'bg-fake' : 'bg-real'}`} />
                  <span className="font-mono font-semibold text-sm tracking-[0.14em] uppercase">
                    {isFake ? 'FAKE' : 'REAL'}
                  </span>
                </div>

                <div className="text-right">
                  <div className="font-mono font-bold text-3xl sm:text-4xl text-ink tabular-nums tracking-[-0.02em] leading-none">
                    {confidencePct}%
                  </div>
                  <div className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase mt-1.5">
                    CLASS CONFIDENCE
                  </div>
                </div>
              </div>

              {/* Linear probability split bar */}
              <div className="mt-6">
                <div className="h-[6px] w-full bg-subtle border border-hairline flex overflow-hidden">
                  <div
                    className="h-full bg-fake-accent"
                    style={{ width: `${fakePct}%` }}
                  />
                  <div
                    className="h-full bg-real"
                    style={{ width: `${realPct}%` }}
                  />
                </div>
                <div className="flex items-center justify-between mt-2 font-mono text-[11px] tabular-nums">
                  <span className="text-secondary">
                    P(FAKE) <strong className="text-ink font-semibold">{fakePct}%</strong>
                  </span>
                  <span className="text-secondary">
                    P(REAL) <strong className="text-ink font-semibold">{realPct}%</strong>
                  </span>
                </div>
              </div>
            </div>
          </div>

          {/* 3x2 Metadata Grid */}
          <div className="grid grid-cols-2 border-t border-hairline bg-hairline gap-[1px]">
            {metaCells.map(([label, val]) => (
              <div key={label} className="bg-surface px-4 py-3 flex flex-col gap-0.5">
                <span className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase">
                  {label}
                </span>
                <span className="font-mono text-xs font-medium text-ink tabular-nums">
                  {val}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Right Column: Side-by-Side 260x260 Spatial Attribution */}
        <div className="lg:col-span-7 flex flex-col justify-between">
          <div>
            <div className="border-b border-hairline px-5 py-3 flex items-center justify-between gap-2">
              <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                SPATIAL ATTRIBUTION · ALIGNED 260x260 FACE
              </span>
              <span className="font-mono text-[11px] text-muted tabular-nums">
                1:1 NATIVE SCALE
              </span>
            </div>

            <div className="p-5 sm:p-6 grid grid-cols-1 sm:grid-cols-2 gap-5 items-start justify-items-center">
              <div className="w-full max-w-[260px]">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-mono text-[11px] tracking-[0.1em] text-secondary uppercase">
                    01 / RETINAFACE CROP
                  </span>
                  <span className="font-mono text-[10px] text-muted tabular-nums">
                    260x260
                  </span>
                </div>
                <div className="w-full max-w-[260px] aspect-square border border-hairline bg-canvas overflow-hidden">
                  <img
                    src={`data:image/png;base64,${result.cropped_face}`}
                    alt="Aligned 260x260 RetinaFace crop"
                    data-testid="cropped-face-img"
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>

              <div className="w-full max-w-[260px]">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-mono text-[11px] tracking-[0.1em] text-secondary uppercase">
                    02 / GRAD-CAM OVERLAY
                  </span>
                  <span className="font-mono text-[10px] text-muted tabular-nums">
                    JET · 0.45
                  </span>
                </div>
                <div className="w-full max-w-[260px] aspect-square border border-hairline bg-canvas overflow-hidden">
                  <img
                    src={`data:image/png;base64,${result.gradcam_heatmap}`}
                    alt="Grad-CAM spatial attribution overlay"
                    data-testid="gradcam-overlay-img"
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="border-t border-hairline px-5 py-3 bg-canvas">
            <p className="font-mono text-[11px] text-secondary m-0 leading-relaxed">
              ATTRIBUTION LEGEND: WARM REGIONS (RED / YELLOW) DENOTE PEAK GRADIENT ACTIVATION FOR THE PREDICTED CLASS.
            </p>
          </div>
        </div>
      </div>

      {/* Session Reset Bar */}
      <div className="border border-t-0 border-hairline bg-subtle px-5 py-3 flex items-center justify-between gap-3">
        <span className="font-mono text-[11px] tracking-[0.08em] text-secondary uppercase tabular-nums">
          INFERENCE COMPLETE · {latencySec}S · {deviceLabel}
        </span>
        <button
          type="button"
          onClick={onReset}
          className="border border-hairline hover:border-electric hover:bg-electric hover:text-white bg-canvas px-4 py-1.5 font-mono text-xs tracking-[0.12em] uppercase text-ink transition-colors duration-200 cursor-pointer"
        >
          NEW ANALYSIS
        </button>
      </div>
    </section>
  );
}
