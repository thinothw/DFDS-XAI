const NAV_ITEMS = [
  { label: 'VERIFY', target: '#workspace' },
  { label: 'PIPELINE', target: '#pipeline' },
  { label: 'BENCHMARKS', target: '#benchmarks' },
];

export default function Header({
  theme,
  overHero,
  onToggleTheme,
  onNavigate,
  onScrollTop,
  engineStatus,
  deviceLabel,
}) {
  const isOnline = engineStatus === 'online';
  const isChecking = engineStatus === 'checking';

  const statusDotClass = isOnline
    ? 'bg-[#10B981]'
    : isChecking
      ? 'bg-[#F59E0B]'
      : 'bg-[#FF2E2E]';

  const statusLabel = isOnline
    ? `ONLINE · ${deviceLabel}`
    : isChecking
      ? 'CONNECTING'
      : 'OFFLINE';

  const barThemeClass = overHero
    ? 'bg-electric text-on-electric border-b border-electric-line'
    : 'bg-canvas text-ink border-b border-hairline';

  const railBorderClass = overHero ? 'border-electric-line' : 'border-hairline';

  const navLinkClass = overHero
    ? 'text-white/90 hover:text-white hover:bg-white/10'
    : 'text-secondary hover:text-ink hover:bg-surface';

  const tagClass = overHero
    ? 'border-electric-line-strong text-white/90 bg-white/10'
    : 'border-hairline text-secondary bg-surface';

  const toggleClass = overHero
    ? 'text-white hover:bg-white hover:text-[#0038FF]'
    : 'text-ink hover:bg-electric hover:text-white';

  return (
    <header
      data-over-hero={overHero ? 'true' : 'false'}
      className={`fixed top-0 left-0 right-0 z-50 h-16 transition-[background-color,color,border-color] duration-[260ms] ease-out ${barThemeClass}`}
    >
      <div
        className={`w-full max-w-[1280px] mx-auto h-full border-x ${railBorderClass} flex items-stretch justify-between transition-colors duration-[260ms]`}
      >
        {/* Left Cell: Wordmark */}
        <button
          type="button"
          onClick={onScrollTop}
          aria-label="Scroll to top"
          className={`px-4 sm:px-6 flex items-center gap-2.5 border-r ${railBorderClass} bg-transparent text-current transition-colors duration-200 cursor-pointer shrink-0 ${
            overHero ? 'hover:bg-white/10' : 'hover:bg-surface'
          }`}
        >
          <span className="font-sans font-extrabold text-sm sm:text-[15px] tracking-[-0.03em]">
            DFDS—XAI
          </span>
          <span
            className={`font-mono text-[10px] leading-none px-1.5 py-1 border tabular-nums transition-colors duration-[260ms] ${tagClass}`}
          >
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
              className={`px-5 flex items-center font-mono text-xs tracking-[0.14em] uppercase bg-transparent border-r ${railBorderClass} ${
                idx === 0 ? `border-l ${railBorderClass}` : ''
              } transition-colors duration-150 cursor-pointer ${navLinkClass}`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        {/* Right Cells: Status & Theme Toggle */}
        <div className="flex items-stretch shrink-0">
          <div
            aria-live="polite"
            className={`px-3 sm:px-5 flex items-center gap-2 border-l ${railBorderClass} transition-colors duration-[260ms]`}
          >
            <span className={`w-[6px] h-[6px] inline-block shrink-0 ${statusDotClass}`} />
            <span className="font-mono text-[11px] tracking-[0.1em] uppercase tabular-nums">
              {statusLabel}
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className={`px-3.5 sm:px-5 flex items-center gap-2 border-l ${railBorderClass} bg-transparent font-mono text-[11px] tracking-[0.12em] uppercase transition-colors duration-200 cursor-pointer ${toggleClass}`}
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
