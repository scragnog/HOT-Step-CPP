// receivers.ts — one receiver per take, and what the UI reads from them.
//
// A further slice of the stream store (connection.ts was still over 400 lines):
// the registry owns the take records, the audible pointer and the read-only
// accessors; connection.ts owns the network. An ensemble render streams K takes
// at once and every one has to be drained, so they coexist in this map.
//
// Memory: a decoded three-minute stereo take is ~63 MB, so four of them is
// ~250 MB. That is the price of being able to hear any of them instantly, and
// it is released by teardown().

import { PEAK_RATE } from './waveform';
import type { Mm3StreamState, Segment } from './types';

interface Receiver {
  key: string; // `${jobId}:${take}`
  jobId: string;
  take: number;
  segs: Segment[];
  totalFrames: number;
  rate: number;
  /** Waveform envelope, one max-abs value per 1/PEAK_RATE second. */
  peaks: Float32Array;
  peakCount: number;
  /** Playhead for THIS take while it is not the audible one. */
  pausedFrame: number;
  connected: boolean;
  done: boolean;
  received: number;
  expected: number;
  chunks: number;
  underruns: number;
  error: string | null;
  abort: AbortController | null;
  netOpen: boolean;
  peaksVersion: number;
  sessionId: string | null;
}

export interface RegistryHost {
  emit(patch: Partial<Mm3StreamState>): void;
  /** The deck's own volume, so a reset republishes what the player has. */
  volume(): number;
  deckTeardown(): void;
}

export interface TakeState {
  received: number;
  expected: number;
  done: boolean;
  connected: boolean;
  chunks: number;
  error: string | null;
  audible: boolean;
}

export interface Registry {
  rkey(jobId: string, take: number): string;
  get(key: string): Receiver | undefined;
  has(key: string): boolean;
  set(receiver: Receiver): void;
  delete(key: string): void;
  values(): IterableIterator<Receiver>;
  newReceiver(jobId: string, take: number, expected: number): Receiver;
  cur(): Receiver | null;
  activeKey(): string | null;
  setActiveKey(key: string | null): void;
  takeCountFor(jobId: string): number;
  /** Republish the ACTIVE receiver's shape. Transport fields are left alone. */
  emitActive(extra?: Partial<Mm3StreamState>): void;
  teardown(): void;
  receiving(): boolean;
  peaks(jobId?: string, take?: number): { peaks: Float32Array; count: number; rate: number };
  takeState(jobId: string, take: number): TakeState | null;
  sessionId(jobId: string, take?: number): string | null;
  activeTake(): { jobId: string; take: number } | null;
}

export function createRegistry(host: RegistryHost): Registry {
  const receivers = new Map<string, Receiver>();
  /** The receiver the PLAYER is pointed at — the one you can hear. */
  let activeKey: string | null = null;

  const rkey = (jobId: string, take: number): string => `${jobId}:${take}`;

  function cur(): Receiver | null {
    return activeKey ? (receivers.get(activeKey) ?? null) : null;
  }

  function takeCountFor(jobId: string): number {
    let n = 0;
    for (const r of receivers.values()) if (r.jobId === jobId) n++;
    return Math.max(1, n);
  }

  function emitActive(extra: Partial<Mm3StreamState> = {}): void {
    const r = cur();
    if (!r) {
      host.emit(extra);
      return;
    }
    host.emit({
      jobId: r.jobId,
      take: r.take,
      takeCount: takeCountFor(r.jobId),
      connected: r.connected,
      done: r.done,
      received: r.received,
      expected: r.expected,
      chunks: r.chunks,
      underruns: r.underruns,
      error: r.error,
      peaksVersion: r.peaksVersion,
      sessionId: r.sessionId,
      ...extra,
    });
  }

  /** Drop the player AND every receiver. Called when a DIFFERENT render's stream
   *  opens, and by stop — never between takes of the same render, which is the
   *  whole reason they coexist. */
  function teardown(): void {
    host.deckTeardown();
    for (const r of receivers.values()) {
      r.abort?.abort();
      r.abort = null;
      r.netOpen = false;
    }
    receivers.clear();
    activeKey = null;
  }

  return {
    rkey,
    get: (key) => receivers.get(key),
    has: (key) => receivers.has(key),
    set: (receiver) => {
      receivers.set(receiver.key, receiver);
    },
    delete: (key) => {
      receivers.delete(key);
    },
    values: () => receivers.values(),
    newReceiver: (jobId, take, expected) => ({
      key: rkey(jobId, take),
      jobId,
      take,
      segs: [],
      totalFrames: 0,
      rate: 0,
      peaks: new Float32Array(0),
      peakCount: 0,
      pausedFrame: 0,
      connected: false,
      done: false,
      received: 0,
      expected,
      chunks: 0,
      underruns: 0,
      error: null,
      abort: null,
      netOpen: false,
      peaksVersion: 0,
      sessionId: null,
    }),
    cur,
    activeKey: () => activeKey,
    setActiveKey: (key) => {
      activeKey = key;
    },
    takeCountFor,
    emitActive,
    teardown,
    receiving: () => {
      for (const r of receivers.values()) if (r.netOpen) return true;
      return false;
    },
    peaks: (jobId, take = 0) => {
      const r = jobId ? receivers.get(rkey(jobId, take)) : cur();
      return r
        ? { peaks: r.peaks, count: r.peakCount, rate: PEAK_RATE }
        : { peaks: new Float32Array(0), count: 0, rate: PEAK_RATE };
    },
    takeState: (jobId, take) => {
      const r = receivers.get(rkey(jobId, take));
      if (!r) return null;
      return {
        received: r.received,
        expected: r.expected,
        done: r.done,
        connected: r.connected,
        chunks: r.chunks,
        error: r.error,
        audible: activeKey === r.key,
      };
    },
    sessionId: (jobId, take = 0) => receivers.get(rkey(jobId, take))?.sessionId ?? null,
    activeTake: () => {
      const r = cur();
      return r ? { jobId: r.jobId, take: r.take } : null;
    },
  };
}

