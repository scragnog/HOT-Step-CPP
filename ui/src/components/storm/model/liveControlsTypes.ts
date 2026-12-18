/** How a slot's lyrics are walked: one block, in order, or randomised. */
export type LyricsMode = 'loop' | 'cycle' | 'shuffle';

// Metadata stamped when a slot transitions to PLAYING
export interface SlotMeta {
  seed?: number;
  detectedKey?: string;
  detectedBpm?: number;
  guidance?: number;
  steps?: number;
  duration?: number;
  bpm?: number;
  style?: string; // full style text sent
  lyrics?: string; // full lyrics text sent
  solver?: string;
  scheduler?: string;
  guidanceMode?: string;
}
