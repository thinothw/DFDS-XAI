import { useState } from 'react';

/*
 * Deterministic 8x8 spatial activation weight preview modeling facial-region
 * Grad-CAM focus (periocular, nasal bridge, and perioral blending boundaries).
 */
const ACTIVATION_MATRIX = [
  [0.02, 0.04, 0.08, 0.11, 0.10, 0.07, 0.04, 0.02],
  [0.04, 0.16, 0.34, 0.24, 0.26, 0.36, 0.18, 0.05],
  [0.06, 0.38, 0.94, 0.42, 0.44, 0.98, 0.36, 0.06],
  [0.08, 0.24, 0.66, 0.72, 0.76, 0.64, 0.22, 0.07],
  [0.07, 0.20, 0.36, 0.68, 0.70, 0.38, 0.19, 0.06],
  [0.05, 0.18, 0.40, 0.88, 0.86, 0.42, 0.18, 0.05],
  [0.03, 0.12, 0.22, 0.38, 0.36, 0.24, 0.11, 0.03],
  [0.01, 0.04, 0.08, 0.12, 0.12, 0.09, 0.04, 0.01],
];

function getCellFillStyle(weight, isActive) {
  if (isActive) {
    return { backgroundColor: '#0038FF' };
  }
  if (weight >= 0.85) {
    return { backgroundColor: 'rgba(0, 56, 255, 1)' };
  }
  if (weight >= 0.60) {
    return { backgroundColor: 'rgba(0, 56, 255, 0.65)' };
  }
  if (weight >= 0.32) {
    return { backgroundColor: 'rgba(0, 56, 255, 0.35)' };
  }
  if (weight >= 0.16) {
    return { backgroundColor: 'rgba(0, 56, 255, 0.18)' };
  }
  return undefined;
}

export default function ForensicReticle({ targetLayer = 'features.8.0' }) {
  const [activeCell, setActiveCell] = useState(null);

  const displayRow = activeCell ? activeCell.row : 2;
  const displayCol = activeCell ? activeCell.col : 5;
  const displayWeight = activeCell
    ? activeCell.weight
    : ACTIVATION_MATRIX[2][5];

  const coordText = `CELL [${String(displayRow).padStart(2, '0')}, ${String(displayCol).padStart(2, '0')}] · WEIGHT ${displayWeight.toFixed(2)}`;

  return (
    <div
      data-testid="forensic-reticle"
      className="w-full max-w-[340px] border border-hairline bg-surface relative z-10"
    >
      {/* Top Instrument Bar */}
      <div className="border-b border-hairline px-3.5 py-2 flex items-center justify-between gap-2 font-mono text-[10px] tracking-[0.12em] text-secondary uppercase tabular-nums">
        <span>RETINAFACE · 260x260</span>
        <span>LAYER · {targetLayer.toUpperCase()}</span>
      </div>

      {/* Center Square Reticle Viewport */}
      <div className="p-4 bg-canvas">
        <div
          className="relative aspect-square w-full p-2.5 border border-hairline bg-canvas overflow-hidden"
          onMouseLeave={() => setActiveCell(null)}
        >
          {/* 12px Corner Alignment Brackets */}
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-0 left-0 w-3 h-3 border-t-2 border-l-2 border-electric z-20"
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-0 right-0 w-3 h-3 border-t-2 border-r-2 border-ink z-20"
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute bottom-0 left-0 w-3 h-3 border-b-2 border-l-2 border-ink z-20"
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute bottom-0 right-0 w-3 h-3 border-b-2 border-r-2 border-electric z-20"
          />

          {/* Internal 1px Crosshair Axes */}
          <span
            aria-hidden="true"
            className="pointer-events-none absolute left-0 right-0 top-1/2 h-[1px] bg-hairline z-10"
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute top-0 bottom-0 left-1/2 w-[1px] bg-hairline z-10"
          />

          {/* Calm Vertical Scanline Sweep */}
          <span
            aria-hidden="true"
            className="forensic-reticle-scanline pointer-events-none z-20"
          />

          {/* 8x8 Spatial Activation Grid */}
          <div
            role="grid"
            aria-label="Simulated 8 by 8 spatial activation preview"
            className="relative z-10 w-full h-full grid grid-cols-8 grid-rows-8 gap-[1px] bg-hairline border border-hairline"
          >
            {ACTIVATION_MATRIX.map((rowVals, rIdx) =>
              rowVals.map((weight, cIdx) => {
                const isActive =
                  activeCell?.row === rIdx && activeCell?.col === cIdx;
                return (
                  <button
                    key={`${rIdx}-${cIdx}`}
                    type="button"
                    aria-label={`Grid cell ${rIdx}, ${cIdx} activation weight ${weight.toFixed(2)}`}
                    onMouseEnter={() =>
                      setActiveCell({ row: rIdx, col: cIdx, weight })
                    }
                    onFocus={() =>
                      setActiveCell({ row: rIdx, col: cIdx, weight })
                    }
                    style={getCellFillStyle(weight, isActive)}
                    className={`w-full h-full p-0 border-0 bg-canvas transition-colors duration-100 cursor-crosshair ${
                      isActive ? 'ring-1 ring-inset ring-white' : ''
                    }`}
                  />
                );
              }),
            )}
          </div>
        </div>
      </div>

      {/* Live Coordinate Telemetry Strip */}
      <div className="border-t border-hairline bg-subtle px-3.5 py-2 flex items-center justify-between gap-2 font-mono text-[10px] tracking-[0.08em] tabular-nums">
        <span className="flex items-center gap-1.5 text-ink font-medium">
          <span className="w-1.5 h-1.5 inline-block bg-electric shrink-0" />
          <span>{coordText}</span>
        </span>
        <span className="text-muted uppercase">SIMULATED GRID PREVIEW</span>
      </div>

      {/* Bottom Instrument Footer */}
      <div className="border-t border-hairline bg-surface px-3.5 py-2 flex items-center justify-between gap-2 font-mono text-[10px] tracking-[0.1em] text-muted uppercase tabular-nums">
        <span>CONF &gt;= 0.90</span>
        <span>ZERO-LEAKAGE</span>
        <span>RGB BICUBIC</span>
      </div>
    </div>
  );
}
