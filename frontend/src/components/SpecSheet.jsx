const PIPELINE_STAGES = [
  {
    idx: '01',
    title: 'INGEST',
    spec: 'MAGIC-BYTE & SIZE GUARD',
    desc: 'Streaming chunk validation enforces 50 MB image / 500 MB video caps, header signatures, and a 4096x4096 pre-decode pixel ceiling.',
  },
  {
    idx: '02',
    title: 'FACE ISOLATION',
    spec: 'RETINAFACE >= 0.90 CONF',
    desc: 'Primary frontal face isolated with 50px minimum dimension threshold, 20px boundary-clamped margin, and BICUBIC 260x260 RGB alignment.',
  },
  {
    idx: '03',
    title: 'CLASSIFICATION',
    spec: 'EFFICIENTNET-B2 RUN 5',
    desc: 'Custom Dropout(0.3) -> Linear(1408, 2) head trained via two-phase transfer learning on identity-isolated face crops.',
  },
  {
    idx: '04',
    title: 'ATTRIBUTION',
    spec: 'FEATURES.8.0 GRAD-CAM',
    desc: 'Final Conv2d activation and backward gradient hooks generate 1:1 spatial attribution overlays for single portraits or top-3 video frames.',
  },
];

const DATASET_SPECS = [
  ['PUBLISHED DATASET VOLUME', '142,837 FACE CROPS'],
  ['PARTITION PROTOCOL', '70% TRAIN / 15% VAL / 15% TEST'],
  ['IDENTITY LEAKAGE GUARD', 'UNDIRECTED GRAPH · 0 CROSS-SPLIT OVERLAP'],
  ['MOTION BLUR FILTER', 'LAPLACIAN VARIANCE >= 25.0'],
  ['PERCEPTUAL DEDUPLICATION', 'BK-TREE PHASH HAMMING <= 2'],
  ['HELD-OUT IN-DOMAIN TEST', 'N = 21,324 · 96.00% ACC · 99.30% AUC'],
];

const CROSS_DOMAIN_ROWS = [
  { method: 'MidJourney', category: 'Diffusion EFS', n: 742, acc: '93.13%', auc: '0.9961' },
  { method: 'CollabDiff', category: 'Diffusion EFS', n: 800, acc: '83.13%', auc: '0.9709' },
  { method: 'StarGAN', category: 'GAN Attribute', n: 794, acc: '74.81%', auc: '0.8545' },
  { method: 'HeyGen', category: 'Face Swap', n: 800, acc: '70.50%', auc: '0.8172' },
  { method: 'DeepFaceLab', category: 'Face Swap', n: 702, acc: '69.37%', auc: '0.7692' },
];

export default function SpecSheet() {
  return (
    <div className="mt-10 pt-8 border-t border-hairline flex flex-col gap-10">
      {/* 01 // INFERENCE PIPELINE ARCHITECTURE */}
      <section aria-labelledby="spec-pipeline-heading">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <h2
            id="spec-pipeline-heading"
            className="font-mono font-semibold text-xs tracking-[0.14em] text-ink uppercase m-0"
          >
            01 // INFERENCE PIPELINE ARCHITECTURE
          </h2>
          <span className="font-mono text-[11px] text-muted uppercase">
            END-TO-END EXECUTION STAGES
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border-t border-l border-hairline bg-surface">
          {PIPELINE_STAGES.map((stage) => (
            <div
              key={stage.idx}
              className="border-r border-b border-hairline p-4 flex flex-col justify-between gap-3"
            >
              <div>
                <div className="flex items-center justify-between gap-2 mb-2">
                  <span className="font-mono text-[11px] font-semibold text-ink tabular-nums">
                    {stage.idx} / {stage.title}
                  </span>
                </div>
                <div className="font-mono text-[10px] tracking-[0.1em] text-secondary uppercase mb-2 pb-2 border-b border-hairline">
                  {stage.spec}
                </div>
                <p className="font-sans text-xs text-secondary leading-relaxed m-0">
                  {stage.desc}
                </p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 02 // VERIFIED RUN 5 BENCHMARKS & DATASET INTEGRITY */}
      <section aria-labelledby="spec-benchmarks-heading">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <h2
            id="spec-benchmarks-heading"
            className="font-mono font-semibold text-xs tracking-[0.14em] text-ink uppercase m-0"
          >
            02 // VERIFIED RUN 5 BENCHMARKS &amp; DATASET INTEGRITY
          </h2>
          <span className="font-mono text-[11px] text-muted uppercase">
            HELD-OUT &amp; ZERO-SHOT DF40 EVALUATION
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
          {/* Left: Dataset & Leakage-Prevention Spec Table */}
          <div className="border border-hairline bg-surface">
            <div className="border-b border-hairline px-4 py-2.5 flex items-center justify-between">
              <span className="font-mono text-[11px] tracking-[0.12em] text-secondary uppercase">
                CURATION &amp; LEAKAGE CONTROLS
              </span>
              <span className="font-mono text-[10px] text-muted uppercase">
                STRICT ISOLATION
              </span>
            </div>

            <div className="divide-y divide-hairline">
              {DATASET_SPECS.map(([key, value]) => (
                <div
                  key={key}
                  className="px-4 py-2.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1"
                >
                  <span className="font-mono text-[11px] text-secondary uppercase">
                    {key}
                  </span>
                  <span className="font-mono text-xs font-medium text-ink tabular-nums">
                    {value}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Right: Zero-Shot Cross-Domain Generalization Table */}
          <div className="border border-hairline bg-surface">
            <div className="border-b border-hairline px-4 py-2.5 flex items-center justify-between">
              <span className="font-mono text-[11px] tracking-[0.12em] text-secondary uppercase">
                ZERO-SHOT CROSS-DOMAIN SUBSETS
              </span>
              <span className="font-mono text-[10px] text-muted uppercase">
                UNSEEN GENERATORS
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr className="border-b border-hairline bg-canvas font-mono text-[10px] tracking-[0.1em] text-muted uppercase">
                    <th className="py-2 px-4 font-medium">METHOD</th>
                    <th className="py-2 px-3 font-medium">DOMAIN</th>
                    <th className="py-2 px-3 font-medium text-right">N</th>
                    <th className="py-2 px-3 font-medium text-right">ACC</th>
                    <th className="py-2 px-4 font-medium text-right">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline font-mono text-xs tabular-nums">
                  {CROSS_DOMAIN_ROWS.map((row) => (
                    <tr key={row.method}>
                      <td className="py-2 px-4 font-medium text-ink">{row.method}</td>
                      <td className="py-2 px-3 text-[11px] text-secondary">{row.category}</td>
                      <td className="py-2 px-3 text-right text-secondary">{row.n}</td>
                      <td className="py-2 px-3 text-right text-ink">{row.acc}</td>
                      <td className="py-2 px-4 text-right text-ink">{row.auc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="border-t border-hairline bg-subtle px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
              <span className="text-secondary uppercase">
                FINTECH-RELEVANT COMBINED (FS + EFS · N = 3,044)
              </span>
              <span className="font-semibold text-ink">
                WEIGHTED AUC 89.01%
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Minimal Architectural Footer */}
      <footer className="border-t border-hairline py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 font-mono text-[11px] tracking-[0.12em] text-muted uppercase">
        <span>DFDS-XAI · v2.0.0</span>
        <span>APACHE-2.0 LICENSE</span>
        <span>LOCAL INFERENCE WORKSPACE</span>
      </footer>
    </div>
  );
}
