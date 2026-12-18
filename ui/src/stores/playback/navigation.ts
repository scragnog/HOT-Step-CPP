// navigation.ts — which track plays next.
//
// Part of the playback store split. Shuffle and repeat are decisions about the list, not
// about audio, so they live beside it rather than in the shell.

import { logDebug } from '@/utils/log';
import type { PlaybackState, PlaybackTrack } from './types';

export interface NavigationHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
  persist(): void;
  load(track: PlaybackTrack): void;
  seek(time: number): void;
  /** Restart the audible file from 0 (repeat-one). */
  restart(): void;
}

export interface Navigation {
  next(reason?: unknown): void;
  previous(): void;
  handleTrackEnded(): void;
}

export function createNavigation(host: NavigationHost): Navigation {
  /** Advance to next track in trackList.
   *  `reason` is diagnostic only. This is also wired directly to the skip button,
   *  so a non-string argument (a click event) just means the user pressed it. */
  function next(reason?: unknown): void {
    const why = typeof reason === 'string' ? reason : 'user';
    const { trackList, trackIndex, shuffle, repeat } = host.state();
    if (trackList.length === 0) return;

    let nextIdx: number;
    if (shuffle) {
      if (trackList.length === 1) {
        nextIdx = 0;
      } else {
        do {
          nextIdx = Math.floor(Math.random() * trackList.length);
        } while (nextIdx === trackIndex && trackList.length > 1);
      }
    } else {
      nextIdx = trackIndex + 1;
      if (nextIdx >= trackList.length) {
        if (repeat === 'all') {
          nextIdx = 0;
        } else {
          host.set({ isPlaying: false });
          return;
        }
      }
    }

    const nextTrack = trackList[nextIdx];
    if (!nextTrack) return;
    logDebug(
      'playbackStore',
      `next(${why}) ${trackIndex}→${nextIdx} of ${trackList.length}: "${nextTrack.title}"`,
    );
    host.set({ trackIndex: nextIdx });
    host.persist();
    host.load(nextTrack);
  }

  /** Go to previous track (or restart if >3s into current) */
  function previous(): void {
    const { trackList, trackIndex, currentTime } = host.state();

    if (currentTime > 3) {
      host.seek(0);
      return;
    }
    if (trackList.length === 0) return;

    let prevIdx = trackIndex - 1;
    if (prevIdx < 0) {
      prevIdx = host.state().repeat === 'all' ? trackList.length - 1 : 0;
    }

    const prevTrack = trackList[prevIdx];
    if (!prevTrack) return;
    host.set({ trackIndex: prevIdx });
    host.persist();
    host.load(prevTrack);
  }

  /** A track played to its natural end. */
  function handleTrackEnded(): void {
    if (host.state().repeat === 'one') {
      host.restart();
      return;
    }

    // Only auto-advance when playing from a playlist, or when repeat-all is
    // active. Individual tracks (library, recent, direct) stop at the end.
    const { repeat, source, trackList } = host.state();
    const shouldAdvance = repeat === 'all' || (source === 'playlist' && trackList.length > 1);

    if (shouldAdvance) next('finish');
    else host.set({ isPlaying: false });
  }

  return { next, previous, handleTrackEnded };
}
