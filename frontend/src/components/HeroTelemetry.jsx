export default function HeroTelemetry({ modelInfo }) {
  const { metrics } = modelInfo;
  const epochLabel = modelInfo.checkpoint_epoch ?? 19;
  const phaseLabel = modelInfo.checkpoint_phase ?? 2;

  const cells = [
    {
      label: 'ARCHITECTURE',
      value: modelInfo.model_name || 'EfficientNet-B2',
      sub: `EP ${epochLabel} · P${phaseLabel}`,
    },
    {
      label: 'IN-DOMAIN ACC',
      value: `${(metrics.in_domain_accuracy * 100).toFixed(2)}%`,
      sub: `N = ${metrics.in_domain_test_samples.toLocaleString('en-US')}`,
    },
    {
      label: 'IN-DOMAIN ROC-AUC',
      value: `${(metrics.in_domain_roc_auc * 100).toFixed(2)}%`,
      sub: `F1 ${metrics.in_domain_f1.toFixed(4)}`,
    },
    {
      label: 'FINTECH X-DOMAIN AUC',
      value: `${(metrics.cross_domain_fintech_auc * 100).toFixed(2)}%`,
      sub: `${metrics.dataset_images.toLocaleString('en-US')} IMGS`,
    },
  ];

  return (
    <section className="pt-6 pb-5">
      <div className="flex flex-col gap-1.5">
        <p className="font-mono text-[11px] tracking-[0.16em] text-secondary uppercase m-0">
          SPATIAL INTERPRETABILITY · FINTECH KYC
        </p>
        <h1 className="font-sans font-bold text-2xl sm:text-3xl tracking-[-0.025em] text-ink m-0">
          Synthetic Media Forensics.
        </h1>
        <p className="font-sans text-sm text-secondary leading-relaxed max-w-2xl m-0">
          Identity-isolated EfficientNet-B2 deepfake detection with last-layer Grad-CAM spatial
          attribution for single-image portraits and temporal video streams.
        </p>
      </div>

      <div className="mt-5 grid grid-cols-2 md:grid-cols-4 border-t border-l border-hairline bg-surface">
        {cells.map((cell) => (
          <div
            key={cell.label}
            className="border-r border-b border-hairline px-3.5 py-3 flex flex-col justify-between gap-1"
          >
            <span className="font-mono text-[10px] tracking-[0.12em] text-secondary uppercase">
              {cell.label}
            </span>
            <span className="font-mono font-semibold text-base sm:text-lg text-ink tabular-nums tracking-[-0.01em]">
              {cell.value}
            </span>
            <span className="font-mono text-[11px] text-muted tabular-nums uppercase">
              {cell.sub}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}
