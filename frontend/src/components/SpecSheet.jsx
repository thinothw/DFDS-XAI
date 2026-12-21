import { Fragment } from 'react';
import RevealBlock from './RevealBlock';

function buildPipelineTiles(modelInfo) {
  const limits = modelInfo?.limits;
  const maxImageMb = limits?.max_image_mb ?? 50;
  const maxVideoMb = limits?.max_video_mb ?? 500;
  const maxPixels = limits?.max_image_pixels ?? 64000000;
  const maxMegapixels = Math.max(1, Math.round(maxPixels / 1_000_000));
  const epoch = modelInfo?.checkpoint_epoch ?? 19;
  const videoFrames = limits?.video_frames_sampled ?? 10;
  const varianceFlag = (limits?.variance_flag_threshold ?? 0.2).toFixed(2);
  const targetLayer = (modelInfo?.gradcam_target_layer || 'features.8.0').toUpperCase();

  return [
    {
      testId: 'pipeline-tile-1',
      code: '01 // INGEST',
      title: 'Streaming Validation',
      rows: [
        ['CAPS', `IMG MAX ${maxImageMb} MB · VID MAX ${maxVideoMb} MB`],
        ['GUARDS', `MAGIC-BYTE CHECK · MAX ${maxMegapixels} MP DECODE GUARD`],
        ['HYGIENE', 'TRY/FINALLY TEMP PURGE · NO-STORE'],
      ],
      cellBorders: 'border-b lg:border-r border-hairline',
    },
    {
      testId: 'pipeline-tile-2',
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
      testId: 'pipeline-tile-3',
      code: '03 // INFER',
      title: 'EfficientNet-B2 Run 5',
      rows: [
        ['HEAD', 'DROPOUT(0.3) -> LINEAR(1408, 2)'],
        ['TRAINING', `2-PHASE AWS SAGEMAKER · EP ${epoch}`],
        ['VIDEO AGG', `${videoFrames} FRAMES · CONF-WEIGHTED · STD > ${varianceFlag}`],
      ],
      cellBorders: 'border-b lg:border-b-0 lg:border-r border-hairline',
    },
    {
      testId: 'pipeline-tile-4',
      code: '04 // EXPLAIN',
      title: 'Grad-CAM Attribution',
      rows: [
        ['HOOK LAYER', `MODEL.${targetLayer} (LAST CONV2D)`],
        ['SAFETY', 'RLOCK GUARDED · ZERO-GRAD CLEANUP'],
        ['OUTPUT', '1:1 CROP + HEATMAP / TOP-3 VIDEO'],
      ],
      cellBorders: '',
    },
  ];
}

const PAIRED_BENCHMARK_ROWS = [
  {
    leftKey: 'CORPUS VOLUME',
    leftVal: '142,837 FACES (260x260 RGB)',
    method: 'MidJourney',
    domain: 'DIFFUSION EFS - N=742',
    acc: 93.13,
    auc: '0.9961',
  },
  {
    leftKey: 'SPLIT RATIO',
    leftVal: '70 / 15 / 15 (99,910 / 21,611 / 21,316)',
    method: 'CollabDiff',
    domain: 'DIFFUSION EFS - N=800',
    acc: 83.13,
    auc: '0.9709',
  },
  {
    leftKey: 'IDENTITY LEAKAGE',
    leftVal: '0 (UNDIRECTED GRAPH ISOLATION)',
    method: 'StarGAN',
    domain: 'GAN ATTRIBUTE - N=794',
    acc: 74.81,
    auc: '0.8545',
  },
  {
    leftKey: 'QUALITY & DEDUP',
    leftVal: 'LAPLACIAN >= 25.0 - PHASH <= 2',
    method: 'HeyGen',
    domain: 'FACE SWAP - N=800',
    acc: 70.50,
    auc: '0.8172',
  },
  {
    leftKey: 'CHECKPOINT',
    leftVal: 'BEST_EFFNETB2.PTH (WEIGHTS_ONLY)',
    method: 'DeepFaceLab',
    domain: 'FACE SWAP - N=702',
    acc: 69.37,
    auc: '0.7692',
  },
];

export default function SpecSheet({ modelInfo, onScrollTop }) {
  const pipelineTiles = buildPipelineTiles(modelInfo);

  return (
    <>
      {/* ================================================================ */}
      {/* BAND A: 02 // INFERENCE ARCHITECTURE                             */}
      {/* ================================================================ */}
      <section id="pipeline" aria-labelledby="pipeline-band-heading" className="w-full border-b border-hairline">
        <div
          data-testid="rail-pipeline"
          className="w-full max-w-[1280px] mx-auto border-x border-hairline box-border"
        >
          <RevealBlock>
            <div className="border-b border-hairline px-6 sm:px-10 pt-14 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-3">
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
            <div className="grid grid-cols-1 lg:grid-cols-4">
              {pipelineTiles.map((tile) => (
                <article
                  key={tile.code}
                  data-testid={tile.testId}
                  className={`lg:col-span-2 blueprint-flood-tile p-6 sm:p-10 flex flex-col justify-between gap-8 ${tile.cellBorders}`}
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
      {/* BAND B: 03 // VERIFIED RUN 5 TELEMETRY (SYNCHRONIZED ROW-LOCKED) */}
      {/* ================================================================ */}
      <section id="benchmarks" aria-labelledby="benchmarks-band-heading" className="w-full border-b border-hairline">
        <div
          data-testid="rail-benchmarks"
          className="w-full max-w-[1280px] mx-auto border-x border-hairline box-border"
        >
          <RevealBlock>
            <div className="border-b border-hairline px-6 sm:px-10 pt-14 pb-6 flex flex-col md:flex-row md:items-end md:justify-between gap-3">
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
            <div className="grid grid-cols-1 lg:grid-cols-4">
              {/* Row 0: Paired Subheaders */}
              <div
                data-testid="bench-subheader-left"
                className="bench-order-l-head lg:order-none lg:col-span-2 lg:border-r border-b border-hairline bg-surface px-6 sm:px-10 py-3.5 flex items-center justify-between gap-2"
              >
                <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                  DATASET INTEGRITY LEDGER
                </span>
                <span className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase">
                  STRICT ISOLATION
                </span>
              </div>

              <div
                data-testid="bench-subheader-right"
                className="bench-order-r-head lg:order-none lg:col-span-2 border-b border-hairline bg-surface px-6 sm:px-10 py-3.5 flex items-center justify-between gap-2"
              >
                <span className="font-mono text-[11px] tracking-[0.14em] text-secondary uppercase">
                  ZERO-SHOT CROSS-DOMAIN (UNSEEN DF40)
                </span>
                <span className="font-mono text-[10px] tracking-[0.12em] text-muted uppercase">
                  ACCURACY &amp; AUC
                </span>
              </div>

              {/* Rows 1-5: Paired Data Rows Sharing Exact Horizontal 1px Seams */}
              {PAIRED_BENCHMARK_ROWS.map((row, idx) => (
                <Fragment key={row.leftKey}>
                  <div
                    data-testid={`bench-left-row-${idx}`}
                    className={`bench-order-l-${idx} lg:order-none lg:col-span-2 lg:border-r border-b border-hairline min-h-[68px] px-6 sm:px-10 py-3.5 border-l-2 border-l-transparent hover:border-l-electric hover:bg-surface flex flex-col sm:flex-row sm:items-center sm:justify-between justify-center gap-1 transition-colors duration-150`}
                  >
                    <span className="font-mono text-xs tracking-[0.1em] text-secondary uppercase">
                      {row.leftKey}
                    </span>
                    <span className="font-mono text-xs font-semibold text-ink tabular-nums sm:text-right">
                      {row.leftVal}
                    </span>
                  </div>

                  <div
                    data-testid={`bench-right-row-${idx}`}
                    className={`bench-order-r-${idx} lg:order-none lg:col-span-2 border-b border-hairline min-h-[68px] px-6 sm:px-10 py-3.5 hover:bg-surface flex flex-col justify-center transition-colors duration-150`}
                  >
                    <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
                      <div className="flex items-baseline gap-2.5">
                        <span className="font-mono font-semibold text-xs text-ink">
                          {row.method}
                        </span>
                        <span className="font-mono text-[10px] tracking-[0.1em] text-muted uppercase">
                          {row.domain}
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
                </Fragment>
              ))}

              {/* Row 6: Matched Bottom Summary Band */}
              <div
                data-testid="bench-summary-left"
                className="bench-order-l-foot lg:order-none lg:col-span-2 lg:border-r border-b lg:border-b-0 border-hairline blueprint-flood-tile px-6 sm:px-10 py-6 flex flex-wrap items-center justify-between gap-3"
              >
                <div>
                  <span className="flood-muted font-mono text-[10px] tracking-[0.14em] uppercase block">
                    IN-DOMAIN HELD-OUT BENCHMARK (N = 21,324)
                  </span>
                  <span className="font-mono font-semibold text-xs sm:text-sm tracking-[0.06em] uppercase mt-1 block">
                    IN-DOMAIN TEST ROC-AUC
                  </span>
                </div>
                <div className="text-right">
                  <div className="flex items-center justify-end gap-2">
                    <span className="font-mono font-bold text-2xl sm:text-3xl tabular-nums leading-none">
                      99.30%
                    </span>
                    <span aria-hidden="true" className="flood-arrow flood-muted font-mono text-sm">
                      ↗
                    </span>
                  </div>
                  <span className="flood-secondary font-mono text-[10px] tracking-[0.1em] uppercase tabular-nums mt-1 block">
                    96.00% ACC - 0.9597 F1
                  </span>
                </div>
              </div>

              <div
                data-testid="bench-summary-right"
                className="bench-order-r-foot lg:order-none lg:col-span-2 blueprint-flood-tile px-6 sm:px-10 py-6 flex flex-wrap items-center justify-between gap-3"
              >
                <div>
                  <span className="flood-muted font-mono text-[10px] tracking-[0.14em] uppercase block">
                    FINTECH-RELEVANT COMBINED SUBSET (EFS + FS - N = 3,044)
                  </span>
                  <span className="font-mono font-semibold text-xs sm:text-sm tracking-[0.06em] uppercase mt-1 block">
                    FINTECH-RELEVANT COMBINED AUC (EFS + FS)
                  </span>
                </div>
                <div className="text-right">
                  <div className="flex items-center justify-end gap-2">
                    <span className="font-mono font-bold text-2xl sm:text-3xl tabular-nums leading-none">
                      89.01%
                    </span>
                    <span aria-hidden="true" className="flood-arrow flood-muted font-mono text-sm">
                      ↗
                    </span>
                  </div>
                  <span className="flood-secondary font-mono text-[10px] tracking-[0.1em] uppercase tabular-nums mt-1 block">
                    79.07% ACC - 4 METHODS
                  </span>
                </div>
              </div>
            </div>
          </RevealBlock>
        </div>
      </section>

      {/* ================================================================ */}
      {/* MINIMAL ARCHITECTURAL FOOTER (LOCKED TO 4-COL MASTER RAIL)       */}
      {/* ================================================================ */}
      <footer className="w-full bg-canvas">
        <div
          data-testid="rail-footer"
          className="w-full max-w-[1280px] mx-auto border-x border-hairline box-border grid grid-cols-1 lg:grid-cols-4 font-mono text-[11px] tracking-[0.12em] text-muted uppercase"
        >
          <div
            data-testid="footer-left"
            className="lg:col-span-2 lg:border-r border-b lg:border-b-0 border-hairline px-6 sm:px-10 py-5 flex flex-wrap items-center justify-between gap-3"
          >
            <span>DFDS-XAI · v2.0.0</span>
            <span>APACHE-2.0</span>
          </div>
          <div
            data-testid="footer-right"
            className="lg:col-span-2 px-6 sm:px-10 py-5 flex flex-wrap items-center justify-between gap-3"
          >
            <span>LOCAL INFERENCE WORKSPACE</span>
            <button
              type="button"
              onClick={onScrollTop}
              className="bg-transparent border border-hairline hover:border-electric hover:bg-electric hover:text-white px-3 py-1.5 font-mono text-[11px] tracking-[0.12em] uppercase text-ink transition-colors duration-150 cursor-pointer"
            >
              BACK TO TOP ↑
            </button>
          </div>
        </div>
      </footer>
    </>
  );
}
