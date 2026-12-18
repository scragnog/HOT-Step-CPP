// deck.ts — the one AudioContext, gain and scheduled sources.
//
// Ledger 205.1. The timeline is described by an ANCHOR: frame `anchorFrame` is
// due to sound at context time `anchorTime`. Position is then
//
//     anchorFrame + max(0, ctx.currentTime - anchorTime) * rate
//
// The max(0, …) is load-bearing three times over: it holds the playhead still
// during the initial pre-buffer, it holds it still during a rebuffer stall, and
// it makes "re-anchor into the future" the single primitive that expresses
// starting, seeking and stalling alike. Scheduling is in FRAMES, never in
// seconds accumulated from `ab.duration`, which would drift across a hundred
// windows.
//
// No crossfades here: these segments are consecutive spans of ONE signal with
// exact sample offsets and must HARD-SPLICE.

import type { Mm3StreamState, Segment } from './types';

/** Pre-buffer before playback starts, seconds; also the amount re-buffered
 *  after a stall. Long enough to ride out a slow window, short enough that
 *  "press generate, hear music" is still true. */
const HEADROOM = 5;

/** The audio one take has accumulated — all the deck needs from a receiver. */
interface DeckSource {
  key: string;
  segs: Segment[];
  totalFrames: number;
  rate: number;
  done: boolean;
  /** Playhead for THIS take while it is not the audible one. */
  pausedFrame: number;
}

export interface DeckHost {
  /** The receiver the player is pointed at, or null before anything is open. */
  active(): DeckSource | null;
  emit(patch: Partial<Mm3StreamState>): void;
}

export interface Deck {
  /** Build the context at the stream's rate, or return the existing one.
   *  Autoplay policy: a context created without a user gesture starts
   *  suspended. Resume it and report if the browser still says no. */
  attach(sampleRate: number): AudioContext | null;
  ctx(): AudioContext | null;
  graph(): { ctx: AudioContext; node: AudioNode } | null;
  isPlaying(): boolean;
  /** Record the play intent without starting — the first window honours it. */
  setWanted(wanted: boolean): void;
  pausedFrame(): number;
  positionFrames(): number;
  /** First window of the audible take: start if the user asked for play. */
  startIfWanted(): void;
  /** A later window of the audible take. Returns 'underrun' when the renderer
   *  was caught and the timeline had to be re-anchored. */
  afterWindow(index: number): 'underrun' | 'scheduled' | 'idle';
  play(): void;
  pause(): void;
  silence(): void;
  toggle(): void;
  /** Stop the sources and hold the playhead — used when switching takes. */
  pauseForSwitch(frame: number): void;
  seek(sec: number): void;
  setVolume(v: number): void;
  volume(): number;
  hasAudio(): boolean;
  resume(): void;
  teardown(): void;
}

export function createDeck(host: DeckHost): Deck {
  let ac: AudioContext | null = null;
  let gain: GainNode | null = null;
  let raf = 0;

  let anchorFrame = 0;
  let anchorTime = 0;
  /** Segments already handed to the graph under the CURRENT anchor. Cleared by
   *  every re-anchor, because a re-anchor moves when everything is due. */
  let scheduled = new Set<number>();
  let sources: AudioBufferSourceNode[] = [];
  /** Playhead while paused. */
  let pausedFrame = 0;
  let playing = false;
  /** INTENT to play, as distinct from `playing` (actually sounding). They differ
   *  for the whole gap between opening the stream and the first window arriving —
   *  press play in that window and there is nothing to start yet, so the intent is
   *  recorded and honoured when audio appears. The reverse also matters: pausing
   *  while waiting must survive the first window's auto-start. */
  let wantPlay = false;

  let volume = 1.0;

  function positionFrames(): number {
    const r = host.active();
    if (!ac || !playing || !r) return pausedFrame;
    const p = anchorFrame + Math.max(0, ac.currentTime - anchorTime) * (r.rate || 1);
    return Math.min(p, r.totalFrames);
  }

  function tick(): void {
    // RE-ARM UNCONDITIONALLY. `ac` does not exist until the first window lands,
    // which on a fresh plan is ten seconds after the stream opens — an early
    // `return` here (as the first cut had) kills the loop before there is
    // anything to report and never restarts it, so the playhead never moves for
    // the whole render while the audio plays perfectly.
    const r = host.active();
    if (ac && r) {
      const pf = positionFrames();
      // The end of a finished stream is the end of the track. Without this the
      // transport sits at 100% still claiming to play, and the play button would
      // do nothing when pressed.
      if (playing && r.done && r.totalFrames > 0 && pf >= r.totalFrames) {
        playing = false;
        wantPlay = false;
        pausedFrame = r.totalFrames;
        r.pausedFrame = r.totalFrames;
        host.emit({ playing: false, position: r.totalFrames / (r.rate || 1) });
      } else {
        host.emit({ position: pf / (r.rate || 1) });
      }
    }
    raf = requestAnimationFrame(tick);
  }

  function stopSources(): void {
    for (const s of sources) {
      try {
        s.stop();
      } catch {
        /* already ended */
      }
    }
    sources = [];
    scheduled = new Set();
  }

  /** Hand one segment to the graph under the current anchor, skipping any part
   *  already behind the playhead. */
  function scheduleSeg(i: number): void {
    const r = host.active();
    if (!ac || !gain || !r || scheduled.has(i)) return;
    const seg = r.segs[i];
    if (!seg || seg.start + seg.frames <= anchorFrame) return; // entirely played
    const at = anchorTime + (seg.start - anchorFrame) / r.rate;
    let offsetFrames = Math.max(0, anchorFrame - seg.start);
    // A window whose due time has already passed — decoded a beat late — must
    // not simply be started NOW: that shifts it later than the audio before it
    // ended, which is a hole. Skip into the buffer by however long it is late,
    // so the splice still lands where the previous window stopped. Being late by
    // more than a window is an underrun and is handled by re-anchoring instead.
    let startAt = at;
    if (at < ac.currentTime) {
      offsetFrames += (ac.currentTime - at) * r.rate;
      startAt = ac.currentTime;
    }
    if (offsetFrames >= seg.buf.length) return; // entirely in the past
    const src = ac.createBufferSource();
    src.buffer = seg.buf;
    src.connect(gain);
    // No ramp, no fade: consecutive spans of one signal, spliced at the sample
    // the engine cropped them to.
    src.start(startAt, offsetFrames / r.rate);
    sources.push(src);
    src.onended = () => {
      sources = sources.filter((s) => s !== src);
    };
    scheduled.add(i);
  }

  /** Re-anchor: frame `frame` becomes due `delay` seconds from now, and everything
   *  from there is rescheduled. The one primitive behind start, seek and rebuffer. */
  function anchorAt(frame: number, delay: number): void {
    const r = host.active();
    if (!ac || !r) return;
    stopSources();
    anchorFrame = Math.max(0, Math.min(frame, r.totalFrames));
    anchorTime = ac.currentTime + delay;
    for (let i = 0; i < r.segs.length; i++) scheduleSeg(i);
  }

  function attach(sampleRate: number): AudioContext | null {
    if (ac) return ac;
    const ctx = new AudioContext({ sampleRate });
    const g = ctx.createGain();
    g.gain.value = volume;
    g.connect(ctx.destination);
    ac = ctx;
    gain = g;
    if (ctx.state === 'suspended') {
      try {
        void ctx.resume();
      } catch {
        /* needs a gesture */
      }
    }
    host.emit({ needsGesture: ctx.state === 'suspended' });
    if (!raf) raf = requestAnimationFrame(tick);
    return ac;
  }

  function startIfWanted(): void {
    if (!host.active() || !wantPlay) return;
    playing = true;
    anchorAt(0, HEADROOM);
  }

  function afterWindow(index: number): 'underrun' | 'scheduled' | 'idle' {
    if (!playing || !ac) return 'idle';
    const r = host.active();
    const seg = r?.segs[index];
    if (!r || !seg) return 'idle';
    const dueAt = anchorTime + (seg.start - anchorFrame) / r.rate;
    if (dueAt < ac.currentTime) {
      // The renderer has been caught. Re-anchor so this window and every later
      // one still play IN FULL, one headroom from now: a stall rather than a
      // hole. Starting it part-way in would keep the clock and lose audio, and
      // this is a track someone is deciding whether to keep.
      anchorAt(seg.start, HEADROOM);
      return 'underrun';
    }
    scheduleSeg(index);
    return 'scheduled';
  }

  function play(): void {
    // Recorded even when there is nothing to play yet — the first window will
    // honour it. This is what makes "press play while it says waiting…" work.
    wantPlay = true;
    if (!ac || playing) return;
    if (ac.state === 'suspended') {
      void ac.resume().then(() => host.emit({ needsGesture: ac?.state === 'suspended' }));
    }
    playing = true;
    // A short delay rather than zero: start() in the immediate past drops the
    // attack of the first segment.
    anchorAt(pausedFrame, 0.05);
    host.emit({ playing: true });
  }

  function pause(): void {
    wantPlay = false;
    // ALWAYS stop the sources, even when the flag already says paused.
    //
    // `playing` tracks INTENT; the audio is whatever AudioBufferSourceNodes are
    // scheduled, and anchorAt() queues every buffered window at once — on a
    // finished render that is the entire song, minutes of audio, already handed
    // to the graph and sounding no matter what any flag says. Only stopSources()
    // silences it.
    //
    // The old `if (!playing) return` meant that once the flag went false for any
    // reason — reaching the end of a take, a select() that re-anchored — every
    // later pause was a no-op and the queued audio played on. That is the
    // phantom track: unstoppable precisely because the store believed it had
    // already stopped.
    const wasPlaying = playing;
    if (wasPlaying) pausedFrame = positionFrames();
    playing = false;
    stopSources();
    const r = host.active();
    if (r) r.pausedFrame = pausedFrame;
    if (wasPlaying) host.emit({ playing: false, position: pausedFrame / (r?.rate || 1) });
  }

  /** Hard silence: stop every scheduled source and forget the intent to play,
   *  without touching the buffers. What the playback arbiter wants when the audio
   *  is being handed to another engine — `pause` carries playhead semantics that
   *  do not apply when you are simply not the one making sound any more. */
  function silence(): void {
    wantPlay = false;
    if (playing) pausedFrame = positionFrames();
    playing = false;
    stopSources();
    const r = host.active();
    if (r) r.pausedFrame = pausedFrame;
    host.emit({ playing: false });
  }

  function toggle(): void {
    if (playing) pause();
    else play();
  }

  function pauseForSwitch(frame: number): void {
    playing = false;
    stopSources();
    pausedFrame = frame;
  }

  /** Seek inside the audio received so far. Beyond that there is nothing to play,
   *  so it clamps rather than pretending. */
  function seek(sec: number): void {
    const r = host.active();
    if (!ac || !r || !r.rate) return;
    const frame = Math.max(0, Math.min(sec * r.rate, r.totalFrames));
    pausedFrame = frame;
    r.pausedFrame = frame;
    if (playing) anchorAt(frame, 0.05);
    host.emit({ position: frame / r.rate });
  }

  function setVolume(v: number): void {
    volume = v;
    if (gain) gain.gain.value = v;
    host.emit({ volume: v });
  }

  function teardown(): void {
    playing = false;
    cancelAnimationFrame(raf);
    raf = 0;
    stopSources();
    try {
      ac?.close();
    } catch {
      /* already closed */
    }
    ac = null;
    gain = null;
    anchorFrame = 0;
    anchorTime = 0;
    pausedFrame = 0;
  }

  return {
    attach,
    ctx: () => ac,
    graph: () => (ac && gain ? { ctx: ac, node: gain } : null),
    isPlaying: () => playing,
    setWanted: (wanted) => {
      wantPlay = wanted;
    },
    pausedFrame: () => pausedFrame,
    positionFrames,
    startIfWanted,
    afterWindow,
    play,
    pause,
    silence,
    toggle,
    pauseForSwitch,
    seek,
    setVolume,
    volume: () => volume,
    hasAudio: () => (host.active()?.totalFrames ?? 0) > 0,
    resume: () => {
      if (!ac) return;
      void ac.resume().then(() => host.emit({ needsGesture: ac?.state === 'suspended' }));
    },
    teardown,
  };
}
