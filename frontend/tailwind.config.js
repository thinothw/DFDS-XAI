/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    borderRadius: {
      none: '0px',
      DEFAULT: '0px',
      sm: '0px',
      md: '0px',
      lg: '0px',
      xl: '0px',
      '2xl': '0px',
      '3xl': '0px',
      full: '0px',
    },
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
      colors: {
        canvas: 'var(--bg-canvas)',
        surface: 'var(--bg-surface)',
        subtle: 'var(--bg-subtle)',
        hairline: 'var(--border-hairline)',
        strong: 'var(--border-strong)',
        ink: 'var(--text-primary)',
        secondary: 'var(--text-secondary)',
        muted: 'var(--text-muted)',
        cta: 'var(--cta-bg)',
        'cta-ink': 'var(--cta-text)',
        'cta-hover': 'var(--cta-hover)',
        fake: 'var(--signal-fake)',
        'fake-accent': 'var(--signal-fake-accent)',
        'fake-bg': 'var(--signal-fake-bg)',
        real: 'var(--signal-real)',
        'real-bg': 'var(--signal-real-bg)',
        warn: 'var(--signal-warn)',
        'warn-bg': 'var(--signal-warn-bg)',
      },
    },
  },
  plugins: [],
}
