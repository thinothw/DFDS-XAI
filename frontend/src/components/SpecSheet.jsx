import RevealBlock from './RevealBlock';

const PIPELINE_TILES = [
  {
    code: '01 // INGEST',
    title: 'Streaming Validation',
    rows: [
      ['CAPS', 'IMG <= 50 MB · VID <= 500 MB'],
      ['GUARDS', 'MAGIC-BYTE · <= 4096x4096 PX'],
      ['HYGIENE', 'TRY/FINALLY TEMP PURGE · NO-STORE'],
    ],
    cellBorders: 'border-b md:border-r border-hairline',
  },
  {
    code: '02 // ISOLATE',
    title: 'RetinaFace Alignment',
    rows: [
      ['DETECTOR', 'RETINAFACE CONF >= 0.90'],
      ['GEOMETRY', 'MIN >= 50 PX · +20 PX PADDING'],
      ['NORMALIZE', '260x260 BICUBIC · IMAGENET RGB'],
    ],
    cellBorders: 'border-b border-hairline',
  },
  {
    code: '03 // INFER',
    title: 'EfficientNet-B2 Run 5',
    rows: [
      ['HEAD', 'DROPOUT(0.3) -> LINEAR(1408, 2)'],
      ['TRAINING', '2-PHASE AWS SAGEMAKER · EP 19'],
      ['VIDEO AGG', '10 FRAMES · CONF-WEIGHTED · STD > 0.20'],
    ],
    cellBorders: 'border-b md:border-b-0 md:border-r border-hairline',
  },
  {
    code: '04 // EXPLAIN',
    title: 'Grad-CAM Attribution',
    rows: [
      ['HOOK LAYER', 'MODEL.FEATURES.8.0 (LAST CONV2D)'],
      ['SAFETY', 'RLOCK GUARDED · ZERO-GRAD CLEANUP'],
      ['OUTPUT', '1:1 CROP + HEATMAP / TOP-3 VIDEO'],
    ],
    cellBorders: '',
  },
];

const INTEGRITY_LEDGER = [
  ['CORPUS VOLUME', '142,837 FACES (260x260 RGB)'],
  ['SPLIT RATIO', '70 / 15 / 15 (99,910 / 21,611 / 21,316)'],
  ['IDENTITY LEAKAGE', '0 (UNDIRECTED GRAPH ISOLATION)'],
  ['BLUR FILTER', 'LAPLACIAN VAR >= 25.0'],
  ['DEDUPLICATION', 'BK-TREE PHASH HAMMING <= 2'],
  ['CHECKPOINT', 'BEST_EFFNETB2.PTH (WEIGHTS_ONLY)'],
];

const CROSS_DOMAIN_METHODS = [
  { method: 'MidJourney', domain: 'DIFFUSION EFS', n: 742, acc: 93.13, auc: '0.9961' },
  { method: 'CollabDiff', domain: 'DIFFUSION EFS', n: 800, acc: 83.13, auc: '0.9709' },
  { method: 'StarGAN', domain: 'GAN ATTRIBUTE', n: 794, acc: 74.81, auc: '0.8545' },
  { method: 'HeyGen', domain: 'FACE SWAP', n: 800, acc: 70.50, auc: '0.8172' },
  { method: 'DeepFaceLab', domain: 'FACE SWAP', n: 702, acc: 69.37, auc: '0.7692' },
];

export default function SpecSheet({ onScrollTop }) {
  return (
    <>
      {/* ================================================================ */}
      {/* BAND A: 02 // INFERENCE ARCHITECTURE                             */}
      {/* ================================================================ */}
      <section id="pipeline" aria-labelledby="pipeline-band-heading" className="w-full border-b border-hairline">
        <div className="w-full max-w-[1280px] mx-auto border-x border-hairline">
          <RevealBlock>
            <div className="border-b border-hairline px-5 sm:px-8 lg:px-10 pt-14 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-3">
              <div>
                <span className="font-mono text-xs tracking-[0.14em] text-secondary uppercase block">
                  [ 02 // INFERENCE ARCHITECTURE ]
                </span>
                <h2
                  id="pipeline-band-heading"
                  className="font-sans font-bold text-2xl sm:text-3xl tracking-[-0.025em] text-ink mt-2 m-0"
                >
                  Four-Stage Execution Matrix
                </h2>
              </div>
              <span className="font-mono text-[11px] tracking-[0.1em] text-muted uppercase">
                DETERMINISTIC · THREAD-LOCKED · ZERO-LEAK
              </span>
            </div>
          </RevealBlock>

          <RevealBlock delayMs={60}>
            <div className="grid grid-cols-1 md:grid-cols-2">
              {PIPELINE_TILES.map((tile) => (
                <article
                  key={tile.code}
                  className={`blueprint-flood-tile p-6 sm:p-8 lg:p-10 flex flex-col justify-between gap-8 ${tile.cellBorders}`}
                >
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <span className="flood-muted font-mono text-xs tracking-[0.14em] uppercase block">
                        {tile.code}
                      </span>
                      <h3 className="font-sans font-bold text-xl sm:text-2xl tracking-[-0.02em] mt-2 m-0">
                        {tile.title}
                      </h3>
                    </div>
                    <span
                      aria-hidden="true"
                      className="flood-arrow flood-muted font-mono text-base leading-none select-none"
                    >
                      ↗
                    </span>
                  </div>

                  <div className="border-t flood-divider divide-y">
                    {tile.rows.map(([key, val]) => (
                      <div
                        key={key}
                        className="flood-divider py-2.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 font-mono text-xs tabular-nums"
                      >
                        <span className="flood-muted tracking-[0.12em] uppercase shrink-0">
                          {key}
                        </span>
                        <span className="flood-secondary font-medium sm:text-right">
                          {val}
                        </span>
                      </div>
                    ))}
                  </div>
                </article>
              ))}
            </div>
          </RevealBlock>
        </div>
      </section>

      {/* ================================================================ */}
      {/* BAND B: 03 // VERIFIED RUN 5 TELEMETRY                           */}
      {/* ================================================================ */}
      <section id="benchmarks" aria-labelledby="benchmarks-band-heading" className="w-full border-b border-hairline">
        <div className="w-full max-w-[1280px] mx-auto border-x border-hairline">
          <RevealBlock>
            <div className="border-b border-hairline px-5 sm:px-8 lg:px-10 pt-14 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-3">
              <div>
                <span className="font-mono text-xs tracking-[0.14em] text-secondary uppercase block">
                  [ 03 // VERIFIED RUN 5 TELEMETRY ]
                </span>
                <h2
                  id="benchmarks-band-heading"
                  className="font-sans font-bold text-2xl sm:text-3xl tracking-[-0.025em] text-ink mt-2 m-0"
                >
                  Dataset Integrity &amp; Zero-Shot Matrix
                </h2>
              </div>
              <span className="font-mono text-[11px] tracking-[0.1em] text-muted uppercase tabular-nums">
                HELD-OUT N=21,324 · UNSEEN DF40 N=6,216
              </span>
            </div>
          </RevealBlock>

          <RevealBlock delayMs={60}>
            <div className="grid grid-cols-1 lg:grid-cols-2">
              {/* Left Column: Dataset Integrity Ledger */}
              <div className="border-b lg:border-b-0 lg:border-r border-hairline flex flex-col justify-between">
                <div>
                  <div className="border-b border-hairline bg-surface px-5 sm:px-8 py-3 flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                      DATASET INTEGRITY LEDGER
                    </span>
                    <span className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase">
                      STRICT ISOLATION
                    </span>
                  </div>

                  <div className="divide-y divide-hairline">
                    {INTEGRITY_LEDGER.map(([key, val]) => (
                      <div
                        key={key}
                        className="px-5 sm:px-8 py-4 border-l-2 border-l-transparent hover:border-l-electric hover:bg-surface flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 transition-colors duration-150"
                      >
                        <span className="font-mono text-xs tracking-[0.1em] text-secondary uppercase">
                          {key}
                        </span>
                        <span className="font-mono text-xs font-semibold text-ink tabular-nums">
                          {val}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="border-t border-hairline bg-surface px-5 sm:px-8 py-4 flex flex-wrap items-center justify-between gap-2 font-mono text-xs tabular-nums">
                  <span className="text-secondary uppercase tracking-[0.08em]">
                    IN-DOMAIN HELD-OUT BENCHMARK (N = 21,324)
                  </span>
                  <span className="font-semibold text-ink">
                    96.00% ACC · 99.30% ROC-AUC
                  </span>
                </div>
              </div>

              {/* Right Column: Zero-Shot Cross-Domain Generalization */}
              <div className="flex flex-col justify-between">
                <div>
                  <div className="border-b border-hairline bg-surface px-5 sm:px-8 py-3 flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                      ZERO-SHOT CROSS-DOMAIN (UNSEEN DF40)
                    </span>
                    <span className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase">
                      ACCURACY &amp; AUC
                    </span>
                  </div>

                  <div className="divide-y divide-hairline">
                    {CROSS_DOMAIN_METHODS.map((row) => (
                      <div
                        key={row.method}
                        className="px-5 sm:px-8 py-3.5 hover:bg-surface transition-colors duration-150"
                      >
                        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
                          <div className="flex items-baseline gap-2.5">
                            <span className="font-mono font-semibold text-xs text-ink">
                              {row.method}
                            </span>
                            <span className="font-mono text-[10px] tracking-[0.1em] text-muted uppercase">
                              {row.domain} · N={row.n}
                            </span>
                          </div>
                          <div className="font-mono text-xs tabular-nums flex items-baseline gap-3">
                            <span className="text-secondary">
                              AUC <strong className="text-ink font-medium">{row.auc}</strong>
                            </span>
                            <span className="font-bold text-ink">{row.acc.toFixed(2)}%</span>
                          </div>
                        </div>
                        <div className="h-[4px] w-full bg-subtle overflow-hidden">
                          <div
                            className="h-full bg-electric"
                            style={{ width: `${row.acc}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Interactive Electric-Blue Flood Summary Tile */}
                <div className="blueprint-flood-tile border-t border-hairline px-5 sm:px-8 py-5 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <span className="flood-muted font-mono text-[10px] tracking-[0.14em] uppercase block">
                      FINTECH-RELEVANT COMBINED SUBSET (EFS + FS · N = 3,044)
                    </span>
                    <span className="font-mono font-semibold text-xs sm:text-sm tracking-[0.06em] uppercase mt-0.5 block">
                      FINTECH-RELEVANT COMBINED AUC (EFS + FS)
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-bold text-2xl sm:text-3xl tabular-nums leading-none">
                      89.01%
                    </span>
                    <span aria-hidden="true" className="flood-arrow flood-muted font-mono text-sm">
                      ↗
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </RevealBlock>
        </div>
      </section>

      {/* ================================================================ */}
      {/* MINIMAL ARCHITECTURAL FOOTER                                     */}
      {/* ================================================================ */}
      <footer className="w-full bg-canvas">
        <div className="w-full max-w-[1280px] mx-auto border-x border-hairline px-5 sm:px-8 lg:px-10 py-6 flex flex-wrap items-center justify-between gap-4 font-mono text-[11px] tracking-[0.12em] text-muted uppercase">
          <span>DFDS—XAI · v2.0.0</span>
          <span>APACHE-2.0</span>
          <span>LOCAL INFERENCE WORKSPACE</span>
          <button
            type="button"
            onClick={onScrollTop}
            className="bg-transparent border border-hairline hover:border-electric hover:bg-electric hover:text-white px-3 py-1.5 font-mono text-[11px] tracking-[0.12em] uppercase text-ink transition-colors duration-200 cursor-pointer"
          >
            BACK TO TOP ↑
          </button>
        </div>
      </footer>
    </>
  );
}
