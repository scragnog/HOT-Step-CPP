import { readMedia } from '../../services/mediaTransport';
/**
 * useAbEngine.ts - Web Audio A/B engine for the Compare studio.
 *
 * One AudioContext (created/resumed on a user gesture for mobile Safari).
 * Every decoded take plays from its own BufferSource started at the same
 * context time and offset, so switching keeps one shared playhead. Each take
 * has a GainNode; switching ramps gains over ~10 ms. At most MAX_DECODED
 * buffers are kept (LRU eviction, the active take is never evicted).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { AbPair } from './abPair';
import { dbToLinear, levelMatchGainsDb } from './levelMatch';
import { pauseGlobalPlayback, registerExternalPlayer } from '@/stores/playbackStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import type { AbTake, LoopRegion, AbEngine } from './abEngine/types';
import {
  MAX_DECODED,
  RAMP_SEC,
  START_LEAD_SEC,
  voiceLoopPlan,
  wrapPosition,
} from './abEngine/voiceGraph';
import { stopVoiceIn, stopVoicesIn, type Voice } from './abEngine/voices';
import { useAbClock } from './abEngine/useAbClock';
import { useAbContext } from './abEngine/useAbContext';

export type { AbTake, LoopRegion, AbEngine } from './abEngine/types';

export function useAbEngine(takes: AbTake[], pair: AbPair, levelMatch = false): AbEngine {
  const { ctxRef, masterRef, ensureCtx, unlock } = useAbContext();
  const mediaRequests = useRef<AbortController | null>(null);
  const buffers = useRef(new Map<string, AudioBuffer>());
  const lru = useRef<string[]>([]);
  const pending = useRef(new Map<string, Promise<AudioBuffer | null>>());
  const voices = useRef(new Map<string, Voice>());
  const takeGains = useRef(new Map<string, GainNode>());

  // Transport: position = startOffset + (ctx.currentTime - startCtxTime), wrapped.
  const startCtxTime = useRef(0);
  const startOffset = useRef(0);
  const pausedAt = useRef(0);
  const playingRef = useRef(false);
  const activeRef = useRef<string | null>(null);
  const loopRef = useRef<LoopRegion | null>(null);
  const levelMatchRef = useRef(levelMatch);
  // Mirrors the props for the async decode paths, which outlive the render that
  // started them. Synced in effects, not during render: a ref write during render
  // is exactly what react-hooks/refs forbids.
  const takesRef = useRef(takes);
  useEffect(() => {
    takesRef.current = takes;
  }, [takes]);
  const pairRef = useRef(pair);
  useEffect(() => {
    pairRef.current = pair;
  }, [pair]);

  const [activeId, setActiveId] = useState<string | null>(takes[0]?.id ?? null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [loop, setLoopState] = useState<LoopRegion | null>(null);
  const [decoded, setDecoded] = useState<string[]>([]);
  const [loading, setLoading] = useState<string[]>([]);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [duration, setDuration] = useState(0);

  // A pick that is no longer in the list falls back to the first take at read
  // time, so adding or reordering takes never steals the selection and no state
  // is needed to notice the change.
  const picked =
    activeId !== null && takes.some((t) => t.id === activeId) ? activeId : (takes[0]?.id ?? null);
  useEffect(() => {
    activeRef.current = picked;
  }, [picked]);

  const gainsDb = useMemo(() => {
    const m: Record<string, number | null | undefined> = {};
    for (const t of takes) m[t.id] = t.integratedLufs;
    return levelMatchGainsDb(m);
  }, [takes]);
  const gainsDbRef = useRef(gainsDb);
  useEffect(() => {
    gainsDbRef.current = gainsDb;
  }, [gainsDb]);

  const getAnalyser = useCallback((id: string): AnalyserNode | null => {
    const voice = voices.current.get(id);
    if (!voice) return null;
    if (!voice.analyser) {
      // Match the FFT size used for Average.
      const analyser = voice.src.context.createAnalyser();
      analyser.fftSize = 8192;
      analyser.smoothingTimeConstant = 0.8;
      voice.src.connect(analyser);
      voice.analyser = analyser;
    }
    return voice.analyser;
  }, []);

  // ── Voices ──────────────────────────────────────────────────────────────
  // Stable, because they only touch the voices map: the transport callbacks
  // below can then list them as dependencies instead of carrying a suppression.
  const stopVoice = useCallback((id: string) => stopVoiceIn(voices.current, id), []);
  const stopVoices = useCallback(() => stopVoicesIn(voices.current), []);

  const { rafRef, timeListeners, getCurrentTime, emitTime, startRaf, subscribeTime, subscribeTimeStore, getLastTime } =
    useAbClock({
      ctxRef,
      playingRef,
      pausedAtRef: pausedAt,
      startOffsetRef: startOffset,
      startCtxTimeRef: startCtxTime,
      loopRef,
      buffersRef: buffers,
      stopVoices,
      setIsPlaying,
    });

  // ── Gains ──────────────────────────────────────────────────────────────
  const targetGain = useCallback((id: string): number => {
    if (id !== activeRef.current) return 0;
    return levelMatchRef.current ? dbToLinear(gainsDbRef.current[id] ?? 0) : 1;
  }, []);

  const takeGain = useCallback(
    (id: string): GainNode => {
      const ctx = ensureCtx();
      let g = takeGains.current.get(id);
      if (!g) {
        g = ctx.createGain();
        g.gain.value = targetGain(id);
        g.connect(masterRef.current!);
        takeGains.current.set(id, g);
      }
      return g;
    },
    [ensureCtx, targetGain, masterRef],
  );

  const rampGains = useCallback(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    const now = ctx.currentTime;
    takeGains.current.forEach((g, id) => {
      g.gain.cancelScheduledValues(now);
      g.gain.setValueAtTime(g.gain.value, now);
      g.gain.linearRampToValueAtTime(targetGain(id), now + RAMP_SEC);
    });
  }, [targetGain, ctxRef]);

  /** Start one take's source at context time `when` and buffer position `offset`. */
  const startVoice = useCallback(
    (id: string, when: number, offset: number) => {
      const ctx = ctxRef.current;
      const buf = buffers.current.get(id);
      if (!ctx || !buf) return;
      stopVoice(id);
      const src = ctx.createBufferSource();
      let playBuf = buf;
      const lp = loopRef.current;
      if (lp && lp.end > lp.start) {
        const plan = voiceLoopPlan(lp, buf.duration);
        if (plan.padTo > buf.duration) {
          // Pad with silence so this take shares the master loop cycle.
          const len = Math.ceil(plan.padTo * buf.sampleRate) + 1;
          playBuf = ctx.createBuffer(buf.numberOfChannels, len, buf.sampleRate);
          for (let c = 0; c < buf.numberOfChannels; c++)
            playBuf.copyToChannel(buf.getChannelData(c), c);
        }
        src.loop = true;
        src.loopStart = plan.loopStart;
        src.loopEnd = plan.loopEnd;
      }
      src.buffer = playBuf;
      const gain = takeGain(id);
      src.connect(gain);
      if (offset < playBuf.duration) src.start(when, offset);
      voices.current.set(id, { src, gain });
    },
    [takeGain, stopVoice, ctxRef],
  );

  /** (Re)start all decoded takes at a shared future context time. */
  const startAll = useCallback(
    (offset: number) => {
      const ctx = ctxRef.current;
      if (!ctx) return;
      stopVoices();
      const when = ctx.currentTime + START_LEAD_SEC;
      startCtxTime.current = when;
      startOffset.current = offset;
      buffers.current.forEach((_b, id) => startVoice(id, when, offset));
    },
    [startVoice, stopVoices, ctxRef],
  );

  /** Join a newly decoded take into running playback at the shared playhead. */
  const joinVoice = useCallback(
    (id: string) => {
      const ctx = ctxRef.current;
      if (!ctx || !playingRef.current) return;
      const when = ctx.currentTime + START_LEAD_SEC;
      const pos = startOffset.current + (when - startCtxTime.current);
      startVoice(id, when, wrapPosition(pos, loopRef.current));
    },
    [startVoice, ctxRef],
  );

  // ── Decode with LRU ─────────────────────────────────────────────────────
  const touch = useCallback((id: string) => {
    lru.current = [id, ...lru.current.filter((x) => x !== id)];
  }, []);

  const evict = useCallback(() => {
    while (buffers.current.size > MAX_DECODED) {
      const { a, b } = pairRef.current;
      const victim = [...lru.current]
        .reverse()
        .find((id) => id !== activeRef.current && id !== a && id !== b && buffers.current.has(id));
      if (!victim) break;
      stopVoice(victim);
      buffers.current.delete(victim);
      lru.current = lru.current.filter((x) => x !== victim);
    }
    setDecoded([...buffers.current.keys()]);
  }, [stopVoice]);

  const recomputeDuration = useCallback(() => {
    let d = 0;
    buffers.current.forEach((b) => {
      d = Math.max(d, b.duration);
    });
    setDuration(d);
  }, []);

  const decode = useCallback(
    (id: string): Promise<AudioBuffer | null> => {
      const have = buffers.current.get(id);
      if (have) {
        touch(id);
        return Promise.resolve(have);
      }
      const inflight = pending.current.get(id);
      if (inflight) return inflight;
      const take = takesRef.current.find((t) => t.id === id);
      if (!take) return Promise.resolve(null);
      const ctx = ensureCtx();
      if (!mediaRequests.current) mediaRequests.current = new AbortController();
      setLoading((l) => (l.includes(id) ? l : [...l, id]));
      setErrors((previous) => {
        if (!(id in previous)) return previous;
        const next = { ...previous };
        delete next[id];
        return next;
      });
      const p = readMedia(take.url, mediaRequests.current?.signal)
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then(
          (ab) =>
            new Promise<AudioBuffer>((res, rej) => {
              ctx.decodeAudioData(ab, res, rej);
            }),
        )
        .then((buf) => {
          if (ctxRef.current !== ctx || !takesRef.current.some((t) => t.id === id && t.url === take.url))
            return null;
          buffers.current.set(id, buf);
          touch(id);
          evict();
          recomputeDuration();
          if (buffers.current.has(id)) joinVoice(id);
          return buf;
        })
        .catch((e: unknown) => {
          if (ctxRef.current === ctx) setErrors((er) => ({ ...er, [id]: errorMessage(e) }));
          return null;
        })
        .finally(() => {
          if (pending.current.get(id) !== p) return;
          pending.current.delete(id);
          setLoading((l) => l.filter((x) => x !== id));
        });
      pending.current.set(id, p);
      return p;
    },
    [ensureCtx, ctxRef, touch, evict, recomputeDuration, joinVoice],
  );

  // Preload the first few takes (decode needs a context; creating one is fine,
  // it just stays suspended until a gesture resumes it).
  useEffect(() => {
    const warmIds = new Set(
      [pair.a, pair.b, ...takes.map((t) => t.id)].filter((id) => id !== null),
    );
    for (const id of [...warmIds].slice(0, MAX_DECODED)) void decode(id);
    // Drop buffers for takes that are gone.
    for (const id of [...buffers.current.keys()]) {
      if (!takes.some((t) => t.id === id)) {
        stopVoice(id);
        buffers.current.delete(id);
        takeGains.current.get(id)?.disconnect();
        takeGains.current.delete(id);
        lru.current = lru.current.filter((x) => x !== id);
      }
    }
    setDecoded([...buffers.current.keys()]);
    recomputeDuration();
  }, [takes, pair.a, pair.b, decode, recomputeDuration, stopVoice]);

  // ── Transport ───────────────────────────────────────────────────────────
  const play = useCallback(async () => {
    await unlock();
    if (playingRef.current) return;
    // Only one player audible: silence the global player bar first.
    pauseGlobalPlayback();
    if (activeRef.current) await decode(activeRef.current);
    startAll(pausedAt.current);
    playingRef.current = true;
    setIsPlaying(true);
    startRaf();
  }, [unlock, decode, startAll, startRaf]);

  const pause = useCallback(() => {
    if (!playingRef.current) return;
    pausedAt.current = getCurrentTime();
    stopVoices();
    playingRef.current = false;
    setIsPlaying(false);
    emitTime();
  }, [getCurrentTime, emitTime, stopVoices]);

  const toggle = useCallback(async () => {
    if (playingRef.current) pause();
    else await play();
  }, [play, pause]);

  const seek = useCallback(
    (sec: number) => {
      const t = Math.max(0, sec);
      if (playingRef.current) startAll(t);
      else pausedAt.current = t;
      emitTime();
    },
    [startAll, emitTime],
  );

  const setActive = useCallback(
    (id: string) => {
      if (id === activeRef.current) return;
      activeRef.current = id;
      setActiveId(id);
      touch(id);
      rampGains();
      if (!buffers.current.has(id)) void decode(id);
    },
    [touch, rampGains, decode],
  );

  const setLoop = useCallback(
    (lp: LoopRegion | null) => {
      const valid = lp && lp.end > lp.start ? lp : null;
      const pos = getCurrentTime();
      loopRef.current = valid;
      setLoopState(valid);
      let target = pos;
      if (valid && (pos < valid.start || pos >= valid.end)) target = valid.start;
      if (playingRef.current) startAll(target);
      else pausedAt.current = target;
      emitTime();
    },
    [getCurrentTime, startAll, emitTime],
  );

  // The level-match switch is a persisted prop owned by SessionView; mirror it
  // into the ref the async gain paths read, then re-ramp when it changes.
  useEffect(() => {
    levelMatchRef.current = levelMatch;
    rampGains();
  }, [levelMatch, rampGains]);

  // Global playback starting pauses this engine (and vice versa in play()).
  useEffect(
    () =>
      registerExternalPlayer(() => {
        if (playingRef.current) pause();
      }),
    [pause],
  );

  // Re-apply gains when analysis loudness arrives.
  useEffect(() => {
    rampGains();
  }, [gainsDb, rampGains]);

  // Tab background: the browser may suspend the context. Pause cleanly so the
  // playhead stays correct, and resume the context on return.
  useGlobalEvent(
    'visibilitychange',
    () => {
      const ctx = ctxRef.current;
      if (!ctx) return;
      if (document.hidden) {
        if (playingRef.current) pause();
      } else if (ctx.state === 'suspended') {
        void ctx.resume().catch(() => {
          /* needs a gesture */
        });
      }
    },
    { target: 'document' },
  );

  // Cleanup on unmount.
  useEffect(
    () => () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      playingRef.current = false;
      stopVoices();
      takeGains.current.forEach((g) => g.disconnect());
      takeGains.current.clear();
      buffers.current.clear();
      timeListeners.current.clear();
      const ctx = ctxRef.current;
      ctxRef.current = null;
      masterRef.current = null;
      mediaRequests.current?.abort();
      mediaRequests.current = null;
      pending.current.clear();
      if (ctx)
        void ctx.close().catch(() => {
          /* already closed */
        });
    },
    [stopVoices, rafRef, timeListeners, ctxRef, masterRef, playingRef, buffers, takeGains],
  );

  return {
    unlock,
    loadBuffer: decode,
    getAnalyser,
    play,
    pause,
    toggle,
    seek,
    setActive,
    setLoop,
    subscribeTime,
    getCurrentTime,
    subscribeTimeStore,
    getLastTime,
    activeId: picked,
    isPlaying,
    loop,
    levelMatch,
    duration,
    decoded,
    loading,
    errors,
    gainsDb,
  };
}
