import { useCallback, useRef } from 'react';

declare global {
  interface Window {
    webkitAudioContext?: typeof AudioContext;
  }
}

export function useAbContext() {
  const ctxRef = useRef<AudioContext | null>(null);
  const masterRef = useRef<GainNode | null>(null);

  const ensureCtx = useCallback((): AudioContext => {
    if (!ctxRef.current) {
      const Ctor: typeof AudioContext = window.AudioContext ?? window.webkitAudioContext;
      const ctx = new Ctor();
      const master = ctx.createGain();
      master.connect(ctx.destination);
      ctxRef.current = ctx;
      masterRef.current = master;
    }
    return ctxRef.current;
  }, []);

  const unlock = useCallback(async () => {
    const ctx = ensureCtx();
    if (ctx.state !== 'running') {
      try {
        await ctx.resume();
      } catch {
        /* resumes on next gesture */
      }
    }
  }, [ensureCtx]);

  return { ctxRef, masterRef, ensureCtx, unlock };
}
