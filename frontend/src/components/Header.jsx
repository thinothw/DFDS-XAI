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
    <header className="fixed top-0 left-0 right-0 z-50 h-16 bg-canvas text-ink border-b border-hairline">
      <div className="w-full max-w-[1280px] mx-auto h-full border-x border-hairline flex items-stretch justify-between">
        {/* Left Cell: Wordmark */}
        <button
          type="button"
          onClick={onScrollTop}
          aria-label="Scroll to top"
          className="px-4 sm:px-6 flex items-center gap-2.5 border-r border-hairline bg-transparent text-ink hover:bg-surface transition-colors duration-150 cursor-pointer shrink-0"
        >
          <span className="font-sans font-extrabold text-sm sm:text-[15px] tracking-[-0.03em]">
            DFDS-XAI
          </span>
          <span className="font-mono text-[10px] leading-none px-1.5 py-1 border border-hairline bg-surface text-secondary tabular-nums">
            v2.0
          </span>
        </button>

        {/* Center Nav Links (Desktop) */}
        <nav aria-label="Primary sections" className="hidden md:flex items-stretch">
          {NAV_ITEMS.map((item, idx) => (
            <button
              key={item.target}
              type="button"
              onClick={() => onNavigate(item.target)}
              className={`px-5 flex items-center font-mono text-xs tracking-[0.14em] uppercase bg-transparent text-secondary hover:bg-electric hover:text-on-electric border-r border-hairline ${
                idx === 0 ? 'border-l border-hairline' : ''
              } transition-colors duration-150 cursor-pointer`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        {/* Right Cells: Status & Theme Toggle */}
        <div className="flex items-stretch shrink-0">
          <div
            aria-live="polite"
            className="px-3 sm:px-5 flex items-center gap-2 border-l border-hairline"
          >
            <span className={`w-[6px] h-[6px] inline-block shrink-0 ${statusDotClass}`} />
            <span className="font-mono text-[11px] tracking-[0.1em] uppercase tabular-nums text-ink">
              {statusLabel}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className="px-3.5 sm:px-5 flex items-center gap-2 border-l border-hairline bg-transparent text-ink hover:bg-electric hover:text-on-electric font-mono text-[11px] tracking-[0.12em] uppercase transition-colors duration-150 cursor-pointer"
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
