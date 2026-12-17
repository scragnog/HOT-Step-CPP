// variants.ts — no-adapter / original / mastered.
//
// Part of the playback store split. This re-points one element rather than crossfading
// between decks that were already loaded, so there is a short gap. The decks
// bought their instant switch with three decoded copies of the song held in
// memory for the whole time you listened to it, which is a bad trade for a
// button most people press a handful of times.

import * as engine from '@/audio/engine';
import type { PlaybackState } from './types';

export type PlaybackVariant = 'noadapter' | 'original' | 'mastered';

const TO_ENGINE: Record<PlaybackVariant, engine.Variant> = {
  noadapter: 'noAdapter',
  original: 'original',
  mastered: 'mastered',
};

export interface VariantHost {
  state(): PlaybackState;
  isStreamDeck(): boolean;
}

export interface Variants {
  setPlaybackVariant(variant: PlaybackVariant): void;
  toggleMastered(): void;
}

export function createVariants(host: VariantHost): Variants {
  /**
   * Switch the audible render between the no-adapter reference, the raw output
   * and the mastered output, holding the playhead where it is.
   */
  function setPlaybackVariant(variant: PlaybackVariant): void {
    const s = host.state();
    if (!s.currentTrack || s.abMode || host.isStreamDeck()) return;
    engine.setVariant(TO_ENGINE[variant]);
  }

  /** Toggle between mastered and original audio */
  function toggleMastered(): void {
    if (!host.state().hasMastered) return;
    setPlaybackVariant(host.state().playMastered ? 'original' : 'mastered');
  }

  return { setPlaybackVariant, toggleMastered };
}
