// loader.ts — hand a track to whichever player can play it.
//
// Part of the playback store split. `loadTrack` is the only place that decides between the
// stream deck (a render still being written) and the engine (a file), and the
// play/cue/stop entry points are thin wrappers over it.
//
// Auto-advance lives here because the only two things that schedule it are this
// module (a track with no audio) and the engine mirror (a load error). One
// pending timer at a time, cancelled by the next load, and it re-checks that it
// is still sitting on the track that failed before doing anything.

import { logDebug, logError } from '@/utils/log';
import * as engine from '@/audio/engine';
import {
  mm3StreamPlay,
  mm3StreamSelect,
  mm3StreamSetVolume,
  mm3StreamSnapshot,
} from '../mm3StreamStore';
import { setAudible, stopVstMonitorIfActive } from './audible';
import { clearedEdit } from './edit';
import type { PlayerFlags, PlaybackSource, PlaybackState, PlaybackTrack } from './types';

export interface LoaderHost {
  state(): PlaybackState;
  set(patch: Partial<PlaybackState>): void;
  setAudible(next: Parameters<typeof setAudible>[0]): void;
  persistTrackList(): void;
  /** Advance to the next track. Injected because navigation needs `load`. */
  advance(reason: string): void;
  flags: PlayerFlags;
}

export interface Loader {
  loadTrack(track: PlaybackTrack, opts?: { autoplay?: boolean }): void;
  cancelAutoAdvance(): void;
  scheduleAutoAdvance(reason: string, delayMs: number): void;
  play(track: PlaybackTrack): void;
  cue(track: PlaybackTrack): void;
  playFromList(track: PlaybackTrack, list: PlaybackTrack[], source: PlaybackSource): void;
  stop(): void;
}

export function createLoader(host: LoaderHost): Loader {
  let autoAdvanceTimer: ReturnType<typeof setTimeout> | null = null;

  function cancelAutoAdvance(): void {
    if (autoAdvanceTimer) {
      clearTimeout(autoAdvanceTimer);
      autoAdvanceTimer = null;
    }
  }

  function scheduleAutoAdvance(reason: string, delayMs: number): void {
    cancelAutoAdvance();
    const forTrackId = host.state().currentTrack?.id ?? null;
    autoAdvanceTimer = setTimeout(() => {
      autoAdvanceTimer = null;
      if ((host.state().currentTrack?.id ?? null) !== forTrackId) {
        logDebug(
          'playbackStore',
          `auto-advance (${reason}) dropped — track changed since it was scheduled`,
        );
        return;
      }
      host.advance(`auto:${reason}`);
    }, delayMs);
  }

  /** Core play logic — hands the track to whichever player can play it.
   *  `autoplay: false` loads the file without starting it; see `cue`. */
  function loadTrack(track: PlaybackTrack, opts: { autoplay?: boolean } = {}): void {
    // Auto-exit A/B mode when playing a regular track
    if (host.state().abMode) {
      host.set({ abMode: false, abTrackA: null, abTrackB: null });
    }
    cancelAutoAdvance();
    host.flags.reportedErrorFor = null;

    // A live render has no file to load. Hand the audio to the stream player and
    // let the mirror drive time/duration/isPlaying from it.
    if (track.streamJobId) {
      host.setAudible({ kind: 'stream', jobId: track.streamJobId, take: track.streamTake ?? 0 });
      // Point the player at THIS card's take. Every take of the render is already
      // buffering, so this is a switch, not a start — the song you pick is
      // audible from wherever you last left it, not from the beginning.
      mm3StreamSelect(track.streamJobId, track.streamTake ?? 0);
      // pbPlay means PLAY, so start it — selecting alone would leave a click on a
      // paused card switching the audio silently.
      mm3StreamPlay();
      const snap = mm3StreamSnapshot();
      host.set({
        currentTrack: track,
        playerActive: true,
        isLoading: false,
        loadError: null,
        isPlaying: snap.playing,
        currentTime: snap.position,
        duration: snap.expected || snap.received,
        hasMastered: false,
        playMastered: false,
        hasNoAdapter: false,
        playNoAdapter: false,
        currentAudioUrl: null,
      });
      mm3StreamSetVolume(host.state().volume);
      return;
    }

    if (!track.audioUrl) {
      logError('playbackStore', 'Track has no audioUrl, skipping:', track.title);
      host.set({
        currentTrack: track,
        isPlaying: false,
        isLoading: false,
        loadError: 'No audio file available for this track.',
      });
      if (host.state().trackList.length > 1) scheduleAutoAdvance('no-audio-url', 300);
      return;
    }

    host.setAudible({ kind: 'file' });
    host.set({
      currentTrack: track,
      playerActive: true, // the bar stays open on pause; only stop() closes it
      isLoading: true,
      loadError: null,
      currentTime: 0,
      duration: track.duration ?? 0,
    });

    engine.load(
      {
        id: track.id,
        title: track.title,
        original: track.audioUrl,
        mastered: track.masteredAudioUrl || undefined,
        noAdapter: track.noAdapterAudioUrl || undefined,
      },
      { autoplay: opts.autoplay !== false },
    );
    engine.setVolume(host.state().volume);
    engine.setRate(host.state().playbackRate);
  }

  /** Play a single track with no navigation context */
  function play(track: PlaybackTrack): void {
    stopVstMonitorIfActive();
    host.set({ trackList: [track], trackIndex: 0, source: 'direct' });
    host.persistTrackList();
    loadTrack(track);
  }

  /**
   * Put a track in the player without starting it.
   *
   * `play()` means PLAY, and that is right for a click on a row or a card. It is
   * the wrong verb for a track you are about to work on: opening the lyric editor
   * needs the file in the element — its transport and waveform are the player's —
   * but a burst of music nobody asked for is a surprise. So this selects the
   * track, opens the bar, and loads the audio paused.
   *
   * It exists because "open the editor" used to mean "go and press play first on
   * another screen", and because a track restored from localStorage on page load
   * is `currentTrack` without ever having been handed to the engine: the bar shows
   * it, the Lyrics strip shows its words, and every transport button in the
   * editor listened to an empty element.
   */
  function cue(track: PlaybackTrack): void {
    const current = host.state().currentTrack;
    // Already the loaded track: re-loading would throw away a playhead someone
    // set in the bar, and there is nothing to fix.
    if (current?.id === track.id && engine.getSnapshot().trackId === track.id) return;
    // A live render has no file for the element to hold.
    if (!track.audioUrl || track.streamJobId) return;

    // Same track, not in the element (a restored one): keep the richer row the
    // bar is already showing rather than the caller's projection of it.
    const target = current?.id === track.id ? current : track;
    if (current?.id !== target.id) {
      stopVstMonitorIfActive();
      host.set({ trackList: [target], trackIndex: 0, source: 'direct' });
      host.persistTrackList();
    }
    loadTrack(target, { autoplay: false });
  }

  /** Play a track within a navigable list */
  function playFromList(
    track: PlaybackTrack,
    list: PlaybackTrack[],
    source: PlaybackSource,
  ): void {
    stopVstMonitorIfActive();
    const idx = list.findIndex((t) => t.id === track.id);
    host.set({ trackList: list, trackIndex: idx >= 0 ? idx : 0, source });
    host.persistTrackList();
    loadTrack(track);
  }

  /** Stop playback entirely — silences every player, resets position, and
   *  collapses the player bar. */
  function stop(): void {
    // Stops LISTENING, not rendering: an MM3 render keeps going and still saves
    // the finished file. Deliberately does not close the stream — reopening is
    // impossible (the engine consumes chunks as they are read), so a stop that
    // dropped the audio would be unrecoverable.
    host.setAudible({ kind: 'none' });
    // Let go of the file too, so a song you are no longer listening to stops
    // holding a buffered stream.
    engine.unload();
    cancelAutoAdvance();

    host.set({
      playerActive: false,
      isPlaying: false,
      currentTrack: null,
      currentTime: 0,
      duration: 0,
      isLoading: false,
      loadError: null,
      hasMastered: false,
      playMastered: false,
      hasNoAdapter: false,
      playNoAdapter: false,
      currentAudioUrl: null,
      editMode: false,
      endEdit: clearedEdit(host.state().endEdit),
      abMode: false,
      abTrackA: null,
      abTrackB: null,
    });
  }

  return {
    loadTrack,
    cancelAutoAdvance,
    scheduleAutoAdvance,
    play,
    cue,
    playFromList,
    stop,
  };
}
