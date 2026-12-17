// mirror.ts — copy the player's truth into the shape the UI reads.
//
// Part of the playback store split. One direction only — nothing here writes back to the
// engine — so there is no loop to reason about.
//
// The engine is the truth about a file. The stream store is the truth while a
// render is still being written. Exactly one of them is authoritative, chosen by
// the audible arbiter, and the guards below keep a late notification about a
// track the user has already left from writing over the current one.

import * as engine from '@/audio/engine';
import { logError } from '@/utils/log';
import { mm3StreamSnapshot, mm3StreamSubscribe } from '../mm3StreamStore';
import type { PlayerFlags, PlaybackState } from './types';

export interface EngineMirrorHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
  isFileDeck(): boolean;
  handleTrackEnded(): void;
  scheduleAutoAdvance(reason: string, delayMs: number): void;
  flags: PlayerFlags;
}

export function installEngineMirror(host: EngineMirrorHost): void {
  engine.subscribe(() => {
    if (!host.isFileDeck()) return;
    const e = engine.getSnapshot();
    const s = host.state();
    // A late notification about a track we have already left.
    if (e.trackId && s.currentTrack && e.trackId !== s.currentTrack.id) return;

    const updates: Partial<PlaybackState> = {
      isPlaying: e.playing,
      isLoading: e.loading,
      loadError: e.error,
      currentTime: e.currentTime,
      duration: e.duration || s.currentTrack?.duration || 0,
      hasMastered: e.available.includes('mastered'),
      hasNoAdapter: e.available.includes('noAdapter'),
      playMastered: e.variant === 'mastered',
      playNoAdapter: e.variant === 'noAdapter',
      currentAudioUrl: e.src,
    };

    // Only notify when something actually moved. The frame channel drives the
    // playhead; this path exists for the parts of the UI that read state.
    const current = host.state();
    const changed = (Object.keys(updates) as Array<keyof PlaybackState>).some(
      (k) => !Object.is(current[k], updates[k]),
    );
    if (changed) host.set(updates);

    if (e.error && e.trackId && e.trackId !== host.flags.reportedErrorFor) {
      host.flags.reportedErrorFor = e.trackId;
      logError('playbackStore', `"${host.state().currentTrack?.title}": ${e.error}`);
      // A file that is not there should not hold up a playlist.
      if (host.state().trackList.length > 1) host.scheduleAutoAdvance('load-error', 500);
    }
  });

  engine.onEnded(() => {
    if (!host.isFileDeck()) return;
    host.handleTrackEnded();
  });
}

export interface StreamMirrorHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
}

/** While the current track is a live render, the bar's clock IS the stream's.
 *  Mirrored rather than polled so the position stays in step with the audio
 *  graph, and guarded on the job id so a finished stream cannot keep writing
 *  over a track the user has moved on to. */
export function installStreamMirror(host: StreamMirrorHost): void {
  mm3StreamSubscribe(() => {
    const track = host.state().currentTrack;
    if (!track?.streamJobId) return;
    const snap = mm3StreamSnapshot();
    if (snap.jobId !== track.streamJobId) return;
    // A different take of the same render is audible — its transport is not this
    // card's, and writing it here would make one card show another's playhead.
    if (snap.take !== (track.streamTake ?? 0)) return;
    const duration = snap.expected || snap.received;
    const s = host.state();
    if (
      snap.playing === s.isPlaying &&
      Math.abs(snap.position - s.currentTime) < 0.05 &&
      Math.abs(duration - s.duration) < 0.05
    )
      return;
    host.set({ isPlaying: snap.playing, currentTime: snap.position, duration });
  });
}
