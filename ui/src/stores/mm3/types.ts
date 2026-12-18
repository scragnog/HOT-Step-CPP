// types.ts — the shapes the MM3 live-render transport publishes.
//
// Split out of mm3StreamStore so the deck, the network connection
// and the shell share one definition. No store, engine or React imports.

export interface Mm3StreamState {
  /** The job whose stream is open (or was last opened). */
  jobId: string | null;
  /** Which take of that render is AUDIBLE. An ensemble render streams every
   *  take at once — they all buffer, one plays — so this says which one the
   *  transport below is describing. 0 for an ordinary render. */
  take: number;
  /** How many takes this render is streaming. 1 for an ordinary render. */
  takeCount: number;
  /** The network stream is open — i.e. more audio is still coming. */
  connected: boolean;
  /** The engine closed the stream: what is here is the whole track. */
  done: boolean;
  /** The transport is running. */
  playing: boolean;
  /** Playhead, seconds. */
  position: number;
  /** Seconds of audio received — the seekable limit, and how much of the
   *  track is finished. */
  received: number;
  /** The render's full length in seconds, as the engine resolved it. Known
   *  before any audio arrives, which is what lets a card show real progress
   *  instead of a spinner. */
  expected: number;
  /** Windows received. */
  chunks: number;
  /** Times the renderer was caught and playback had to rebuffer. */
  underruns: number;
  /** The browser refused to start audio without a gesture. */
  needsGesture: boolean;
  volume: number;
  error: string | null;
  /** Bumped whenever the waveform grows, so canvases can redraw cheaply without
   *  the peaks themselves being React state. */
  peaksVersion: number;
  /** Node's stream session for this take (X-Stream-Session), null if Node opened none. */
  sessionId: string | null;
}

/** One decoded window and where it starts in the finished track. */
export interface Segment {
  buf: AudioBuffer;
  /** First frame of this segment in the finished track. */
  start: number;
  frames: number;
}

export const INITIAL: Mm3StreamState = {
  jobId: null,
  take: 0,
  takeCount: 1,
  connected: false,
  done: false,
  playing: false,
  position: 0,
  received: 0,
  expected: 0,
  chunks: 0,
  underruns: 0,
  needsGesture: false,
  volume: 1.0,
  error: null,
  peaksVersion: 0,
  sessionId: null,
};
