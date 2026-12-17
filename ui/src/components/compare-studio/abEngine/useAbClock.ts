import { useCallback, useEffect, useRef, type MutableRefObject } from 'react';
import { wrapPosition } from './voiceGraph';
import type { LoopRegion } from './types';

interface Args {
  ctxRef: MutableRefObject<AudioContext | null>;
  playingRef: MutableRefObject<boolean>;
  pausedAtRef: MutableRefObject<number>;
  startOffsetRef: MutableRefObject<number>;
  startCtxTimeRef: MutableRefObject<number>;
  loopRef: MutableRefObject<LoopRegion | null>;
  buffersRef: MutableRefObject<Map<string, AudioBuffer>>;
  stopVoices: () => void;
  setIsPlaying: (playing: boolean) => void;
}

export function useAbClock({
  ctxRef,
  playingRef,
  pausedAtRef,
  startOffsetRef,
  startCtxTimeRef,
  loopRef,
  buffersRef,
  stopVoices,
  setIsPlaying,
}: Args) {
  // ── Time subscription ───────────────────────────────────────────────────
  const timeListeners = useRef(new Set<(t: number) => void>());
  const rafRef = useRef<number | null>(null);
  const lastTimeRef = useRef(0);

  const getCurrentTime = useCallback((): number => {
    const ctx = ctxRef.current;
    if (!playingRef.current || !ctx) return pausedAtRef.current;
    const pos = startOffsetRef.current + (ctx.currentTime - startCtxTimeRef.current);
    return Math.max(0, wrapPosition(pos, loopRef.current));
  }, [ctxRef, playingRef, pausedAtRef, startOffsetRef, startCtxTimeRef, loopRef]);

  const emitTime = useCallback(() => {
    const t = getCurrentTime();
    lastTimeRef.current = t;
    timeListeners.current.forEach((cb) => cb(t));
  }, [getCurrentTime]);

  // The frame loop reschedules itself through a ref: naming `tick` inside its own
  // useCallback initializer reads as a mutation to the compiler rule, and a ref
  // hands the next frame the latest closure anyway.
  const tickRef = useRef<() => void>(() => {});
  const tick = useCallback(() => {
    emitTime();
    const ctx = ctxRef.current;
    // Stop at end when not looping.
    if (playingRef.current && ctx && !loopRef.current) {
      let maxDur = 0;
      buffersRef.current.forEach((b) => {
        maxDur = Math.max(maxDur, b.duration);
      });
      if (maxDur > 0 && getCurrentTime() >= maxDur) {
        stopVoices();
        playingRef.current = false;
        pausedAtRef.current = 0;
        setIsPlaying(false);
        emitTime();
      }
    }
    rafRef.current = playingRef.current ? requestAnimationFrame(tickRef.current) : null;
  }, [ctxRef, playingRef, pausedAtRef, loopRef, buffersRef, stopVoices, setIsPlaying, emitTime, getCurrentTime]);
  useEffect(() => {
    tickRef.current = tick;
  }, [tick]);

  const startRaf = useCallback(() => {
    if (rafRef.current === null) rafRef.current = requestAnimationFrame(tick);
  }, [tick]);

  const subscribeTime = useCallback(
    (cb: (t: number) => void) => {
      timeListeners.current.add(cb);
      cb(getCurrentTime());
      return () => {
        timeListeners.current.delete(cb);
      };
    },
    [getCurrentTime],
  );

  // Stable store subscribe/snapshot so useSyncExternalStore never resubscribes per render.
  const subscribeTimeStore = useCallback(
    (cb: () => void) => subscribeTime(() => cb()),
    [subscribeTime],
  );
  const getLastTime = useCallback(() => lastTimeRef.current, []);

  return {
    rafRef,
    timeListeners,
    getCurrentTime,
    emitTime,
    startRaf,
    subscribeTime,
    subscribeTimeStore,
    getLastTime,
  };
}
