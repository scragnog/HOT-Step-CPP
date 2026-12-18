export interface AbTake {
  id: string;
  url: string;
  /** Integrated loudness from analysis, used for level match. */
  integratedLufs?: number | null;
}

export interface LoopRegion {
  start: number;
  end: number;
}

export interface AbEngine {
  /** Call from a click/tap handler before play on mobile. */
  unlock: () => Promise<void>;
  loadBuffer: (id: string) => Promise<AudioBuffer | null>;
  /** Tap a running take before its audition gain. */
  getAnalyser: (id: string) => AnalyserNode | null;
  play: () => Promise<void>;
  pause: () => void;
  toggle: () => Promise<void>;
  seek: (sec: number) => void;
  setActive: (id: string) => void;
  setLoop: (loop: LoopRegion | null) => void;
  /** rAF-friendly playhead: subscribe + getter, no React re-render per frame. */
  subscribeTime: (cb: (t: number) => void) => () => void;
  getCurrentTime: () => number;
  /** Stable callbacks for a React external store over the playhead time. */
  subscribeTimeStore: (cb: () => void) => () => void;
  getLastTime: () => number;
  activeId: string | null;
  isPlaying: boolean;
  loop: LoopRegion | null;
  levelMatch: boolean;
  duration: number;
  decoded: string[];
  loading: string[];
  errors: Record<string, string>;
  /** Linear gain applied per take (level match), for display. */
  gainsDb: Record<string, number>;
}
