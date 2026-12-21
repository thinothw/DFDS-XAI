const NAV_ITEMS = [
  { label: 'VERIFY', target: '#workspace' },
  { label: 'PIPELINE', target: '#pipeline' },
  { label: 'BENCHMARKS', target: '#benchmarks' },
];

export default function Header({
  theme,
  onToggleTheme,
  onNavigate,
  onScrollTop,
  engineStatus,
  deviceLabel,
}) {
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
    <header className="sticky top-0 z-50 w-full h-16 bg-canvas text-ink border-b border-hairline">
      <div
        data-testid="rail-header"
        className="w-full max-w-[1280px] mx-auto h-full border-x border-hairline box-border grid grid-cols-2 lg:grid-cols-4"
      >
        {/* Col 1 (0% -> 25%): Wordmark */}
        <div
          data-testid="header-col-1"
          className="col-span-1 lg:border-r border-hairline flex items-stretch min-w-0"
        >
          <button
            type="button"
            onClick={onScrollTop}
            aria-label="Scroll to top"
            className="w-full px-4 sm:px-6 flex items-center gap-2.5 bg-transparent text-ink hover:bg-surface transition-colors duration-150 cursor-pointer"
          >
            <span className="font-sans font-extrabold text-sm sm:text-[15px] tracking-[-0.03em]">
              DFDS-XAI
            </span>
            <span className="font-mono text-[10px] leading-none px-1.5 py-1 border border-hairline bg-surface text-secondary tabular-nums">
              v2.0
            </span>
          </button>
        </div>

        {/* Cols 2-3 (25% -> 75%): Flush 3-Column Full-Height Architectural Nav Grid */}
        <nav
          data-testid="header-col-2-3"
          aria-label="Primary sections"
          className="hidden lg:grid lg:col-span-2 grid-cols-3 h-full border-r border-[var(--border-hairline)] divide-x divide-[var(--border-hairline)]"
        >
          {NAV_ITEMS.map((item) => (
            <button
              key={item.target}
              type="button"
              onClick={() => onNavigate(item.target)}
              className="w-full h-full flex items-center justify-center rounded-none font-mono text-xs tracking-[0.14em] uppercase bg-transparent hover:bg-electric active:bg-electric-deep text-secondary hover:text-[#FFFFFF] active:text-[#FFFFFF] transition-colors duration-200 ease-out cursor-pointer"
            >
              {item.label}
            </button>
          ))}
        </nav>

        {/* Col 4 (75% -> 100%): Live Engine Status & Theme Toggle */}
        <div
          data-testid="header-col-4"
          className="col-span-1 flex items-center justify-end gap-3 sm:gap-4 px-4 sm:px-5 min-w-0"
        >
          <div aria-live="polite" className="flex items-center gap-2 shrink-0">
            <span className={`w-[6px] h-[6px] inline-block shrink-0 ${statusDotClass}`} />
            <span className="font-mono text-[11px] tracking-[0.1em] uppercase tabular-nums text-ink">
              {statusLabel}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className="px-2.5 py-1.5 flex items-center gap-1.5 border border-hairline hover:border-electric bg-surface hover:bg-electric text-ink hover:text-on-electric font-mono text-[11px] tracking-[0.12em] uppercase transition-colors duration-150 cursor-pointer shrink-0"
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
