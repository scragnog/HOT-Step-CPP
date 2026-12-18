// ab.ts — A/B comparison mode: two tracks, one transport.
//
// Part of the playback store split. Both sides play their unmastered render, or the
// comparison is between two different things.

import * as engine from '@/audio/engine';
import type { Audible } from './audible';
import type { PlaybackState, PlaybackTrack } from './types';

export interface AbHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
  setAudible(next: Audible): void;
}

export interface AB {
  enterABMode(trackA: PlaybackTrack, trackB: PlaybackTrack): void;
  exitABMode(): void;
  toggleAB(): void;
}

export function createAB(host: AbHost): AB {
  /** Enter A/B comparison mode — two tracks, one transport, toggle between them
   *  at the same position. */
  function enterABMode(trackA: PlaybackTrack, trackB: PlaybackTrack): void {
    host.set({
      abMode: true,
      abTrackA: trackA,
      abTrackB: trackB,
      currentTrack: trackA,
      trackList: [trackA, trackB],
      trackIndex: 0,
      source: 'direct',
      playerActive: true,
    });
    host.setAudible({ kind: 'file' });
    engine.load(
      { id: trackA.id, title: trackA.title, original: trackA.audioUrl },
      { autoplay: true, variant: 'original' },
    );
  }

  function exitABMode(): void {
    host.set({ abMode: false, abTrackA: null, abTrackB: null });
  }

  /** Toggle between Track A and Track B, keeping the playhead. */
  function toggleAB(): void {
    const { abMode, abTrackA, abTrackB, currentTrack } = host.state();
    if (!abMode || !abTrackA || !abTrackB) return;

    const goingToB = currentTrack?.id === abTrackA.id;
    const target = goingToB ? abTrackB : abTrackA;
    const at = host.state().currentTime;

    host.set({ currentTrack: target, trackIndex: goingToB ? 1 : 0 });
    engine.load(
      { id: target.id, title: target.title, original: target.audioUrl },
      { autoplay: host.state().isPlaying, startAt: at, variant: 'original' },
    );
  }

  return { enterABMode, exitABMode, toggleAB };
}
