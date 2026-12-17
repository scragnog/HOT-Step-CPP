// connection.ts — the chunked stream reader.
//
// Ledger 205.3. A receiver per take owns the network read and the decoded
// audio; deck.ts is the singleton player pointed at whichever take is audible;
// receivers.ts is the registry. This file is the reader itself and the calls
// that manage a take's lifetime.
//
// THE ENGINE ALLOWS EXACTLY ONE READER PER JOB. Chunks are consumed as they are
// written, so a second connection would silently steal half the song from the
// first; the engine answers 409 instead.

import { logDebug, logWarn } from '@/utils/log';
import { formatDecimal } from '@/utils/format/format';
import { extractWav, wavFrameCount, wavSampleRate } from '@/utils/audio/wavStream';
import { readMedia } from '../../services/mediaTransport';
import { parseJson } from '@/utils/json';
import { appendPeaks } from './waveform';
import type { Deck } from './deck';
import { createRegistry, type Registry, type TakeState } from './receivers';
import { INITIAL, type Mm3StreamState } from './types';

/** Failed auto-open attempts per job. The engine can legitimately say "not yet"
 *  for a moment (the job is queued behind another on the one GPU worker), and a
 *  single attempt that lost that race would leave a silent card for the whole
 *  render. Bounded, because a permanent 409 must not loop. */
const MAX_AUTO_ATTEMPTS = 3;

export interface ConnectionHost {
  emit(patch: Partial<Mm3StreamState>): void;
  get(): Mm3StreamState;
  deck: Deck;
}

export interface Connection {
  registry: Registry;
  /** The receiver the player is pointed at. */
  active(): ReturnType<Registry['cur']>;
  receiving(): boolean;
  peaks(jobId?: string, take?: number): { peaks: Float32Array; count: number; rate: number };
  takeState(jobId: string, take: number): TakeState | null;
  sessionId(jobId: string, take?: number): string | null;
  activeTake(): { jobId: string; take: number } | null;
  ensure(jobId: string | null, expected?: number, autoPlay?: boolean, take?: number): void;
  ensureTakes(jobId: string | null, takes: number, expected?: number, autoPlay?: boolean): void;
  start(jobId: string, expected?: number, take?: number): void;
  select(jobId: string, take: number): void;
  stop(): void;
}

export function createConnection(host: ConnectionHost): Connection {
  /** Jobs already auto-opened, so a remount does not reopen a stream the user
   *  deliberately stopped. */
  const autoOpened = new Set<string>();
  const attempts = new Map<string, number>();

  const registry = createRegistry({
    emit: host.emit,
    volume: host.deck.volume,
    deckTeardown: host.deck.teardown,
  });

  async function open(
    jobId: string,
    take: number,
    expected: number,
    autoPlay: boolean,
  ): Promise<void> {
    const key = registry.rkey(jobId, take);
    if (registry.get(key)?.netOpen) return;
    // A DIFFERENT render's audio is finished with — its tail played out and was
    // never stopped. Start clean. Takes of the SAME render live alongside each
    // other, which is the whole point, so only a change of job tears down.
    const existing = registry.cur();
    if (existing && existing.jobId !== jobId) registry.teardown();

    const r = registry.newReceiver(jobId, take, expected);
    r.netOpen = true;
    r.connected = true;
    registry.set(r);
    // The first take opened becomes the audible one; later takes buffer silently
    // until selected. Auto-play intent belongs to the player, not the receiver.
    if (!registry.activeKey() || !registry.has(registry.activeKey()!)) {
      registry.setActiveKey(key);
      // Record the intent now — there is no audio yet — and let the first
      // window start the transport.
      host.deck.setWanted(autoPlay);
      host.emit({
        ...INITIAL,
        jobId,
        take,
        takeCount: registry.takeCountFor(jobId),
        expected,
        volume: host.deck.volume(),
        connected: true,
      });
    } else {
      registry.emitActive();
    }

    // Logged because the failure mode of this feature is SILENCE, and silence is
    // indistinguishable from "the engine has not produced a window yet".
    logDebug(
      'mm3StreamStore',
      `opening ${jobId} take ${take} (expecting ${formatDecimal(expected, 1)}s)`,
    );
    const ctrl = new AbortController();
    r.abort = ctrl;

    let chunks = 0,
      underruns = 0;

    try {
      const url = `/api/generate/mm3/stream/${encodeURIComponent(jobId)}${take > 0 ? `?take=${take}` : ''}`;
      const res = await readMedia(url, ctrl.signal);
      if (!res.ok || !res.body) {
        // 409 is the engine declining (not a streaming job, already finished,
        // already has a reader). Surface its own sentence — those are written to
        // be read.
        const body = await res.text().catch(() => '');
        let msg = `Stream unavailable (HTTP ${res.status})`;
        const j = parseJson<{ error?: string } | null>(body, null);
        if (j?.error) msg = j.error;
        throw new Error(msg);
      }

      r.sessionId = res.headers.get('X-Stream-Session');
      const reader = res.body.getReader();
      let buf: Uint8Array<ArrayBufferLike> = new Uint8Array(0);

      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!r.netOpen) break;

        const merged = new Uint8Array(buf.length + value.length);
        merged.set(buf);
        merged.set(value, buf.length);
        buf = merged;

        for (;;) {
          const w = extractWav(buf);
          if (!w) break;
          buf = w.remaining;

          const sr = wavSampleRate(w.data);
          const n = wavFrameCount(w.data);
          if (!sr || !n) continue;

          // First chunk: build the context AT THE STREAM'S RATE (see deck.ts).
          // Shared by every take — they are windows of the same engine at the same
          // rate, and a second context would mean a second clock to splice against.
          const ctx = host.deck.attach(sr);
          if (!ctx) break;
          r.rate = sr;

          // decodeAudioData detaches the ArrayBuffer it is given, so hand it a
          // copy — `buf` may still alias the same backing store.
          const copy = w.data.slice();
          let ab: AudioBuffer;
          try {
            ab = await ctx.decodeAudioData(copy.buffer as ArrayBuffer);
          } catch {
            continue; // a torn chunk costs one window, not the stream
          }
          if (!r.netOpen) break;

          // THE TIMELINE IS THE DECODED AUDIO, not what the header claimed.
          //
          // Windows were placed using the WAV header's frame count while the
          // thing actually played is the decoded buffer. Any difference between
          // the two — a decoder that trims, a header that rounds — is inserted as
          // SILENCE at every seam, because the next window is scheduled from the
          // header's idea of where this one ended. The engine's bytes are gapless
          // (check-mm3-stream proves the streamed PCM is byte-identical to the
          // saved file), so a hole between windows can only have come from here.
          const frames = ab.length || n;
          if (chunks === 0 && frames !== n) {
            logWarn(
              'mm3StreamStore',
              `window header says ${n} frames, decoded ${frames} ` +
                '— using the decoded length (the difference would be an audible gap per window)',
            );
          }
          const seg = { buf: ab, start: r.totalFrames, frames };
          r.segs.push(seg);
          r.totalFrames += frames;
          appendPeaks(r, ab);
          chunks++;
          r.chunks = chunks;
          r.received = r.totalFrames / (r.rate || 1);
          r.peaksVersion++;

          // Everything below drives the TRANSPORT, so it applies only to the take
          // you are hearing. The others accumulate silently — that is what makes
          // switching to one instant instead of restarting it.
          const audible = registry.activeKey() === r.key;

          if (chunks === 1) {
            logDebug(
              'mm3StreamStore',
              `${jobId} take ${take} first window: ` +
                `${formatDecimal(n / r.rate, 2)}s @ ${r.rate} Hz, context ${ctx.state}`,
            );
            // Start the transport one headroom from now. The playhead holds at 0
            // until then (see deck.ts) — the pre-buffer the reference Space uses.
            if (audible) host.deck.startIfWanted();
          } else if (audible && host.deck.isPlaying()) {
            if (host.deck.afterWindow(r.segs.length - 1) === 'underrun') {
              underruns++;
              r.underruns = underruns;
            }
          }

          // A background take still has to publish, or its card would never show
          // it growing — which is the one thing an ensemble stream is for.
          if (audible) registry.emitActive({ playing: host.deck.isPlaying() });
          else host.emit({ peaksVersion: host.get().peaksVersion + 1 });
        }
      }
      logDebug(
        'mm3StreamStore',
        `${jobId} take ${take} closed: ${chunks} window(s), ` +
          `${(r.totalFrames / (r.rate || 1)).toFixed(1)}s, ${underruns} rebuffer(s)`,
      );
      // The engine is done, so `received` IS the length. Replacing `expected`
      // here is what makes a card that finished early (EOS) stop showing a gap it
      // will never fill — and takes DO finish at different lengths, because each
      // hits its own EOS.
      r.done = true;
      r.connected = false;
      r.expected = r.totalFrames / (r.rate || 1);
      if (registry.activeKey() === r.key) registry.emitActive();
      else host.emit({ peaksVersion: host.get().peaksVersion + 1 });
    } catch (e: unknown) {
      const err = e as Error;
      if (err?.name !== 'AbortError') {
        logWarn('mm3StreamStore', `${jobId} take ${take}: ${err?.message || String(e)}`);
        r.error = err?.message || String(e);
        r.connected = false;
        if (registry.activeKey() === r.key) registry.emitActive();
        // Nothing arrived at all — most likely the job had not reached the engine
        // yet. Retry a couple of times before giving up. Keyed per TAKE, because
        // one take losing the race must not spend another take's budget.
        if (chunks === 0) {
          const n = (attempts.get(key) ?? 0) + 1;
          attempts.set(key, n);
          if (n < MAX_AUTO_ATTEMPTS) {
            setTimeout(() => {
              autoOpened.delete(key);
              registry.delete(key);
              ensure(jobId, expected, autoPlay, take);
            }, 2000);
          }
        }
      }
    } finally {
      // The scheduled tail keeps playing; only the NETWORK side stops here.
      r.netOpen = false;
      r.abort = null;
      r.connected = false;
      if (registry.activeKey() === r.key) host.emit({ connected: false });
    }
  }

  /** Open the stream for `jobId` if nothing is playing it yet. Idempotent, and it
   *  will not reopen a stream the user stopped on purpose. A null jobId is NOT a
   *  teardown: a render that has just finished still has audio to play. */
  function ensure(jobId: string | null, expected = 0, autoPlay = true, take = 0): void {
    if (!jobId) return;
    const key = registry.rkey(jobId, take);
    if (autoOpened.has(key) || registry.get(key)?.netOpen) return;
    autoOpened.add(key);
    void open(jobId, take, expected, autoPlay);
  }

  /** Open EVERY take of an ensemble render at once.
   *
   *  All of them must be read, not just the one being listened to: the engine
   *  drops a stream nobody is draining once it buffers past a threshold, so an
   *  unopened take silently loses its live audio (the saved file is unaffected).
   *  Only take 0 is allowed to auto-play; the rest buffer until selected. */
  function ensureTakes(
    jobId: string | null,
    takes: number,
    expected = 0,
    autoPlay = true,
  ): void {
    if (!jobId) return;
    for (let t = 0; t < Math.max(1, takes); t++) {
      ensure(jobId, expected, autoPlay && t === 0, t);
    }
  }

  /** Make a take the audible one. The others keep receiving.
   *
   *  Each take remembers its own playhead, so switching away and back resumes
   *  where you were rather than restarting. Playback INTENT carries across: if
   *  you were listening, you are still listening, just to a different song. */
  function select(jobId: string, take: number): void {
    const key = registry.rkey(jobId, take);
    const next = registry.get(key);
    if (!next || registry.activeKey() === key) return;
    const prev = registry.cur();
    if (prev) {
      prev.pausedFrame = host.deck.isPlaying()
        ? host.deck.positionFrames()
        : host.deck.pausedFrame();
    }
    const wasPlaying = host.deck.isPlaying();
    registry.setActiveKey(key);
    const frame = Math.min(next.pausedFrame, next.totalFrames);
    host.deck.pauseForSwitch(frame);
    registry.emitActive({ playing: false, position: frame / (next.rate || 1) });
    if (wasPlaying && next.totalFrames > 0) host.deck.play();
    logDebug('mm3StreamStore', `now hearing ${jobId} take ${take}`);
  }

  /** Open because the user asked — after they stopped, or after the auto-open gave
   *  up. Bypasses the once-only guard and resets the retry budget. */
  function start(jobId: string, expected = 0, take = 0): void {
    const key = registry.rkey(jobId, take);
    if (registry.get(key)?.netOpen) return;
    autoOpened.add(key);
    attempts.delete(key);
    void open(jobId, take, expected, true);
  }

  /** Close EVERY take's stream and drop the audio. The render is unaffected —
   *  this ends a preview, it does not cancel a job. */
  function stop(): void {
    for (const r of registry.values()) {
      r.abort?.abort();
      r.abort = null;
      r.netOpen = false;
    }
    registry.teardown();
    host.emit({ ...INITIAL, volume: host.deck.volume() });
  }

  return {
    registry,
    active: registry.cur,
    receiving: registry.receiving,
    peaks: registry.peaks,
    takeState: registry.takeState,
    sessionId: registry.sessionId,
    activeTake: registry.activeTake,
    ensure,
    ensureTakes,
    start,
    select,
    stop,
  };
}
