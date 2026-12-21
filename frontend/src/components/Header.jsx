export default function Header({ theme, onToggleTheme, engineStatus, deviceLabel }) {
  const isOnline = engineStatus === 'online';
  const isChecking = engineStatus === 'checking';

  const statusDotClass = isOnline
    ? 'bg-real'
    : isChecking
      ? 'bg-warn'
      : 'bg-fake';

  const statusLabel = isOnline
    ? `ONLINE · ${deviceLabel}`
    : isChecking
      ? 'CONNECTING'
      : 'OFFLINE';

  return (
    <header className="w-full border-b border-hairline bg-canvas">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 h-12 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="font-sans font-bold text-sm tracking-[-0.02em] text-ink">
            DFDS-XAI
          </span>
          <span className="font-mono text-[11px] leading-none px-1.5 py-1 border border-hairline bg-surface text-secondary tabular-nums">
            v2.0
          </span>
          <span className="hidden sm:inline font-mono text-[11px] tracking-[0.14em] text-muted uppercase">
            FORENSIC ENGINE
          </span>
        </div>

        <div className="flex items-center gap-2 sm:gap-3 shrink-0">
          <div
            className="flex items-center gap-2 px-2.5 py-1.5 border border-hairline bg-surface"
            aria-live="polite"
          >
            <span className={`w-[6px] h-[6px] inline-block shrink-0 ${statusDotClass}`} />
            <span className="font-mono text-[11px] tracking-[0.08em] text-ink uppercase tabular-nums">
              {statusLabel}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className="flex items-center gap-1.5 px-2.5 py-1.5 border border-hairline hover:border-strong bg-surface text-ink font-mono text-[11px] tracking-[0.1em] uppercase transition-colors duration-100 cursor-pointer"
          >
            <svg
              width="12"
              height="12"
              viewBox="0 0 12 12"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect
                x="1"
                y="1"
                width="10"
                height="10"
                stroke="currentColor"
                strokeWidth="1.5"
              />
              <path d="M6 1V11H11V1H6Z" fill="currentColor" />
            </svg>
            <span>{theme === 'dark' ? 'LIGHT' : 'DARK'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
