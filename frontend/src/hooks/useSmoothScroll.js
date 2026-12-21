import { useCallback, useEffect, useRef } from 'react';
import Lenis from 'lenis';

const HEADER_OFFSET = -64;

function prefersReducedMotion() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function useSmoothScroll() {
  const lenisRef = useRef(null);

  useEffect(() => {
    if (prefersReducedMotion()) {
      lenisRef.current = null;
      return undefined;
    }

    const lenis = new Lenis({
      duration: 1.35,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      smoothWheel: true,
      wheelMultiplier: 0.78,
      touchMultiplier: 1.15,
    });
    lenisRef.current = lenis;

    let rafId = 0;
    function onFrame(time) {
      lenis.raf(time);
      rafId = window.requestAnimationFrame(onFrame);
    }
    rafId = window.requestAnimationFrame(onFrame);

    return () => {
      if (rafId) {
        window.cancelAnimationFrame(rafId);
      }
      lenis.destroy();
      lenisRef.current = null;
    };
  }, []);

  const scrollToSection = useCallback((selector) => {
    if (lenisRef.current) {
      lenisRef.current.scrollTo(selector, {
        offset: HEADER_OFFSET,
        duration: 1.25,
      });
      return;
    }

    const target = typeof selector === 'string' ? document.querySelector(selector) : selector;
    if (!target) return;
    const top = target.getBoundingClientRect().top + window.scrollY + HEADER_OFFSET;
    window.scrollTo({
      top: Math.max(0, top),
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
    });
  }, []);

  const scrollToTop = useCallback(() => {
    if (lenisRef.current) {
      lenisRef.current.scrollTo(0, { duration: 1.25 });
      return;
    }
    window.scrollTo({
      top: 0,
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
    });
  }, []);

  return { scrollToSection, scrollToTop };
}
