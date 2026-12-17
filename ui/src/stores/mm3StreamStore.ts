// mm3StreamStore.ts — a transport for a MiniMax-Music3 render that is still rendering.
//
// MM3 renders in 200-frame windows, and a window's audio is FINAL the moment it
// is vocoded and cropped (engine mm3-pipeline.h §4). With the sliding pipeline
// the engine dispatches those windows WHILE the planner is still planning, so
// audio exists seconds into a render. It arrives as a chunked body of
// concatenated self-contained WAVs on GET /api/generate/mm3/stream/:jobId.
//
// This is not a "preview player" — it is the deck the main play bar drives while
// the track is still being written. It therefore has to behave like one:
// play/pause, seek anywhere inside the audio received so far, a position that
// only moves forward, a volume, and a waveform that grows.
//
// The implementation lives in `stores/mm3/`:
//
//   types.ts       the published state shape and the segment
//   waveform.ts    the growing peak envelope
//   deck.ts        the one AudioContext, the anchor clock and the transport
//   connection.ts  one receiver per take and the chunked stream reader
//
// This file is the composition root: it owns the external store, wires the deck
// to the connection and re-exports the same public names, so no importer moved.
//
// Why a module singleton: THE ENGINE ALLOWS EXACTLY ONE READER PER JOB. Chunks
// are consumed as they are written, so a second connection would silently steal
// half the song from the first; the engine answers 409 instead. The audio
// therefore cannot live in component state — the transport is shown in the
// generations grid, the queue card and the play bar at once. One AudioContext,
// one connection, N readers.
//
// This is not useStreamAudio: STORM crossfades independent generations at a
// musical cut point. These segments are consecutive spans of ONE signal with
// exact sample offsets and must hard-splice. The sample rate also comes from the
// chunk (MM3 is 44.1 kHz; a context at the wrong rate resamples every window and
// the exact frame counts stop being exact), and on underrun it stalls rather
// than dropping audio.
//
// The stream is an ADDITIONAL output. The finished WAV is written, saved and
// added to the library exactly as it is with streaming off, so a failure here
// costs a preview and nothing else.

import { createExternalStore, useStoreSnapshot } from './externalStore';
import { createDeck } from './mm3/deck';
import { createConnection, type Connection } from './mm3/connection';
import { INITIAL, type Mm3StreamState } from './mm3/types';

export type { Mm3StreamState } from './mm3/types';

const store = createExternalStore<Mm3StreamState>(INITIAL);

function emit(patch: Partial<Mm3StreamState>): void {
  store.set(patch);
}

// The deck needs the audible receiver and the connection needs the deck. One
// holder breaks the cycle; nothing reads it before module evaluation finishes.
const refs: { connection: Connection | null } = { connection: null };

const deck = createDeck({
  active: () => refs.connection?.active() ?? null,
  emit,
});

const connection = createConnection({ emit, get: store.get, deck });
refs.connection = connection;

// ── Public API ──────────────────────────────────────────────────────────────
//
// Every export name below is unchanged; the bodies now live in mm3/.

/** True while ANY take of the current group is still reading. */
export const mm3StreamReceiving = connection.receiving;

/** The waveform so far, for the audible take or a named one. */
export const mm3StreamPeaks = connection.peaks;

/** One take's live progress, for its own card. */
export const mm3StreamTakeState = connection.takeState;

/** Open the stream for `jobId` if nothing is playing it yet. */
export const mm3StreamEnsure = connection.ensure;

/** Open EVERY take of an ensemble render at once. */
export const mm3StreamEnsureTakes = connection.ensureTakes;

/** Make a take the audible one. The others keep receiving. */
export const mm3StreamSelect = connection.select;

/** Node's stream session id for a take, or null. */
export const mm3StreamSessionId = connection.sessionId;

/** Which take is audible, so a card can show itself as the one playing. */
export const mm3StreamActiveTake = connection.activeTake;

/** Open because the user asked — bypasses the once-only guard. */
export const mm3StreamStart = connection.start;

export const mm3StreamPlay = deck.play;
export const mm3StreamPause = deck.pause;
/** Hard silence: stop every scheduled source without touching the buffers. */
export const mm3StreamSilence = deck.silence;
export const mm3StreamToggle = deck.toggle;

/** True once there is audio to play. */
export const mm3StreamHasAudio = deck.hasAudio;

/** Seek inside the audio received so far. */
export const mm3StreamSeek = deck.seek;

export const mm3StreamSetVolume = deck.setVolume;

/** Retry after the browser refused audio without a gesture. Call from a click. */
export const mm3StreamResume = deck.resume;

/** Close every take's stream and drop the audio; the render is unaffected. */
export const mm3StreamStop = connection.stop;

export function useMm3StreamAudio(): Mm3StreamState {
  return useStoreSnapshot(store);
}

export const mm3StreamSnapshot = store.get;

/** Notified on every state change — for stores that MIRROR this one (the play
 *  bar) rather than components that render it. */
export const mm3StreamSubscribe = store.subscribe;

/** The live graph, for the spectrum analyser.
 *
 *  Returned as (context, node) rather than as a media element because there is
 *  no media element — and deliberately NOT routed through one. The analyser
 *  attaches a second audioMotion instance to THIS context with
 *  `connectSpeakers: false`, so it only observes: the audio path stays
 *  gain → destination at the stream's own 44.1 kHz, which is what keeps the
 *  window splices sample-exact. Null until the first window has been decoded. */
export const mm3StreamGraph = deck.graph;
