import { useEffect, useRef, useState } from 'react';

function isReducedMotionPreferred() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export default function RevealBlock({ children, className = '', delayMs = 0 }) {
  const ref = useRef(null);
  const [revealed, setRevealed] = useState(isReducedMotionPreferred);

  useEffect(() => {
    if (revealed) return undefined;
    const node = ref.current;
    if (!node || typeof IntersectionObserver === 'undefined') {
      setRevealed(true);
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries[0]?.isIntersecting) {
          setRevealed(true);
          observer.disconnect();
        }
      },
      { threshold: 0.12 },
    );

    observer.observe(node);
    return () => observer.disconnect();
  }, [revealed]);

  const style = delayMs > 0 && !revealed ? { transitionDelay: `${delayMs}ms` } : undefined;

  return (
    <div
      ref={ref}
      style={style}
      className={`reveal-block ${revealed ? 'is-revealed' : ''} ${className}`.trim()}
    >
      {children}
    </div>
  );
}
