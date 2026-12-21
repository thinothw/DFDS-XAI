export default function VideoResultView({ result, requestId, modelInfo, deviceLabel, onReset }) {
  const isFake = result.prediction === 'Fake';
  const threshold = modelInfo.decision_threshold ?? 0.5;
  const varianceLimit = modelInfo.limits?.variance_flag_threshold ?? 0.2;
  const sampledTarget = modelInfo.limits?.video_frames_sampled ?? 10;

  // Backend v2 returns result.confidence directly for the predicted class.
  const confidencePct = (result.confidence * 100).toFixed(2);
  const fakePct = (result.fake_probability * 100).toFixed(2);
  const realPct = (result.real_probability * 100).toFixed(2);
  const latencySec = (result.inference_time_ms / 1000).toFixed(2);
  const isHighVariance = result.risk_flag === 'high_variance';

  const stats = [
    ['WEIGHTED P(FAKE)', `${fakePct}%`],
    ['WEIGHTED P(REAL)', `${realPct}%`],
    ['FRAME STD DEV', result.variance.toFixed(4)],
    ['FRAMES ANALYZED', `${result.frames_analyzed} / ${sampledTarget}`],
    ['LATENCY', `${latencySec} s`],
  ];

  const heatmaps =
    Array.isArray(result.gradcam_heatmaps) && result.gradcam_heatmaps.length > 0
      ? result.gradcam_heatmaps
      : [result.gradcam_heatmap];

  return (
    <section aria-label="Video stream forensic result">
      <div className="border border-hairline bg-surface">
        {/* Top Bar */}
        <div className="border-b border-hairline px-5 py-3 flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
            VERDICT · TEMPORAL VIDEO STREAM
          </span>
          {requestId && (
            <span className="font-mono text-[11px] text-muted tabular-nums">
              REQ {requestId}
            </span>
          )}
        </div>

        {/* High Variance Warning Strip */}
        {isHighVariance && (
          <div
            role="status"
            className="border-b border-hairline border-l-2 border-l-warn bg-warn-bg px-5 py-3 flex flex-wrap items-center justify-between gap-2"
          >
            <span className="font-mono font-semibold text-xs tracking-[0.1em] text-warn uppercase">
              HIGH VARIANCE FLAG
            </span>
            <span className="font-mono text-[11px] text-ink tabular-nums">
              INTER-FRAME STD DEV ({result.variance.toFixed(4)}) EXCEEDED {varianceLimit.toFixed(2)} THRESHOLD - MANUAL REVIEW RECOMMENDED.
            </span>
          </div>
        )}

        {/* Verdict + Constrained Probability Bar */}
        <div className="p-5 sm:p-6 border-b border-hairline flex flex-col md:flex-row md:items-end md:justify-between gap-5">
          <div className="flex items-baseline gap-4">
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

            <div>
              <div className="font-mono font-bold text-3xl sm:text-4xl text-ink tabular-nums tracking-[-0.02em] leading-none">
                {confidencePct}%
              </div>
              <div className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase mt-1.5">
                WEIGHTED AGGREGATE CONFIDENCE
              </div>
            </div>
          </div>

          <div className="w-full md:max-w-md">
            <div className="h-[6px] w-full bg-subtle border border-hairline flex overflow-hidden">
              <div className="h-full bg-fake-accent" style={{ width: `${fakePct}%` }} />
              <div className="h-full bg-real" style={{ width: `${realPct}%` }} />
            </div>
            <div className="flex items-center justify-between mt-2 font-mono text-[11px] tabular-nums">
              <span className="text-secondary">
                WEIGHTED FAKE <strong className="text-ink font-semibold">{fakePct}%</strong>
              </span>
              <span className="text-secondary">
                WEIGHTED REAL <strong className="text-ink font-semibold">{realPct}%</strong>
              </span>
            </div>
          </div>
        </div>

        {/* 5-Cell Telemetry Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-5 bg-hairline gap-[1px] border-b border-hairline">
          {stats.map(([label, val]) => (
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

        {/* Temporal Frame Breakdown */}
        <div>
          <div className="border-b border-hairline px-5 py-3 flex flex-wrap items-center justify-between gap-2">
            <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
              TEMPORAL BREAKDOWN · SAMPLED FRAMES
            </span>
            <span className="font-mono text-[11px] text-muted tabular-nums uppercase">
              DECISION BOUNDARY &gt;= {(threshold * 100).toFixed(0)}% P(FAKE)
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 bg-hairline gap-[1px] border-b border-hairline">
            {result.per_frame_results.map((frame) => {
              const frameFake = frame.fake_prob >= threshold;
              return (
                <div
                  key={frame.frame_index}
                  className="bg-canvas hover:bg-surface p-3.5 flex flex-col justify-between gap-1.5 transition-colors duration-150"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-[11px] text-muted tabular-nums">
                      F{String(frame.frame_index + 1).padStart(2, '0')}
                    </span>
                    <span
                      className={`font-mono font-semibold text-[10px] tracking-[0.1em] px-1.5 py-0.5 border ${
                        frameFake
                          ? 'border-fake bg-fake-bg text-fake'
                          : 'border-real bg-real-bg text-real'
                      }`}
                    >
                      {frameFake ? 'FAKE' : 'REAL'}
                    </span>
                  </div>
                  <div className="font-mono text-xs text-ink tabular-nums">
                    P(FAKE) {(frame.fake_prob * 100).toFixed(1)}%
                  </div>
                  <div className="font-mono text-[10px] text-muted tabular-nums">
                    DET {(frame.face_detection_conf * 100).toFixed(1)}%
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Representative Grad-CAM Attribution Grid */}
        <div>
          <div className="border-b border-hairline px-5 py-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1">
            <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
              GRAD-CAM ATTRIBUTION · TOP {heatmaps.length} REPRESENTATIVE FRAMES
            </span>
            <span className="font-mono text-[10px] tracking-[0.1em] text-muted uppercase">
              FRAMES CLOSEST TO WEIGHTED AGGREGATE SCORE
            </span>
          </div>

          <div className="p-5 sm:p-6 grid grid-cols-1 sm:grid-cols-3 gap-5 justify-items-center">
            {heatmaps.map((b64, index) => (
              <div key={index} className="w-full max-w-[260px]">
                <div className="flex items-center justify-between mb-2">
                  <span className="font-mono text-[11px] tracking-[0.1em] text-secondary uppercase tabular-nums">
                    REP FRAME 0{index + 1}
                  </span>
                  <span className="font-mono text-[10px] text-muted tabular-nums">
                    260x260
                  </span>
                </div>
                <div className="w-full max-w-[260px] aspect-square border border-hairline bg-canvas overflow-hidden">
                  <img
                    src={`data:image/png;base64,${b64}`}
                    alt={`Representative frame ${index + 1} Grad-CAM overlay`}
                    className="w-full h-full object-contain block"
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Session Reset Bar */}
      <div className="border border-t-0 border-hairline bg-subtle px-5 py-3 flex items-center justify-between gap-3">
        <span className="font-mono text-[11px] tracking-[0.08em] text-secondary uppercase tabular-nums">
          VIDEO SESSION COMPLETE · {latencySec}S · {deviceLabel}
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
