// types.ts — the shapes playbackStore publishes.
//
// Split out of playbackStore so the four modules behind it share
// one definition without importing the store's state machine. Nothing here
// imports a store, an engine or React.

import type { SongParams } from '@/types';
import type { FadeKind, EndEdit } from '../../../../server/src/contracts/fade';

/** Canonical track representation — normalized, always number duration */
// Optional fields carry `| undefined` deliberately: the converters build one
// track object for every source (library row, queue entry, cover render) and
// pass `undefined` for what that source does not have. The alternative —
// omitting keys per source — would make five near-identical literals.
export interface PlaybackTrack {
  id: string;
  title: string;
  audioUrl: string;
  masteredAudioUrl?: string | undefined;
  /** No-adapter reference render (bare-DiT low-step output, unprocessed) */
  noAdapterAudioUrl?: string | undefined;
  kickStemUrl?: string | undefined;
  snareStemUrl?: string | undefined;
  hihatStemUrl?: string | undefined;
  discoDataUrl?: string | undefined;
  artistName?: string | undefined;
  coverUrl?: string | undefined;
  duration?: number | undefined; // Always seconds, never string
  style?: string | undefined;
  lyrics?: string | undefined;
  caption?: string | undefined;
  generationParams?: SongParams | undefined;
  /** MiniMax-Music3 live render. When set, this track's audio does not exist as
   *  a file yet — it is arriving window by window into mm3StreamStore, and the
   *  transport delegates there instead of to the engine. The track becomes an
   *  ordinary one the moment the render is saved. */
  streamJobId?: string | undefined;
  streamTake?: number | undefined;
}

export type PlaybackSource =
  | 'library'
  | 'playlist'
  | 'lireek-recent'
  | 'lireek-recordings'
  | 'lireek-queue'
  | 'cover-studio'
  | 'direct';

export interface PlaybackState {
  // ── Track Navigation ──
  currentTrack: PlaybackTrack | null;
  trackList: PlaybackTrack[];
  trackIndex: number;
  source: PlaybackSource;

  // ── Playback Status ──
  isPlaying: boolean;
  isLoading: boolean;
  loadError: string | null;
  currentTime: number;
  duration: number;

  // ── Player Bar Visibility ──
  // True when a track has been loaded for playback. Stays true when paused.
  // Only set to false by an explicit stop() call, which collapses the player bar.
  playerActive: boolean;

  // ── Variant Switch (no-adapter / original / mastered) ──
  playMastered: boolean;
  hasMastered: boolean;
  /** Third variant: the no-adapter reference render. Never both playMastered
   *  and playNoAdapter — 'original' is the state where both are false. */
  playNoAdapter: boolean;
  hasNoAdapter: boolean;
  currentAudioUrl: string | null;

  // ── Preferences (persisted) ──
  volume: number;
  shuffle: boolean;
  repeat: 'none' | 'all' | 'one';
  playbackRate: number;
  /** 44.1 kHz replay of a 48 kHz render: pitch down ×0.91875 through the
   *  WSOLA shifter, tempo left where it was. Not persisted — it is a
   *  diagnostic, and a sticky one would silently detune every future listen. */
  pitch441: boolean;
  spectrumEnabled: boolean;

  // ── Crop & fade mode ──
  editMode: boolean;
  /** Which end the waveform drag and the fade controls act on. */
  editEnd: FadeKind;
  endEdit: EndEdit;

  // ── A/B Comparison Mode ──
  abMode: boolean;
  abTrackA: PlaybackTrack | null;
  abTrackB: PlaybackTrack | null;
}

/** Shared with the engine mirror: an error is reported once per track, not
 *  once per notification, and loading a track clears the record. */
export interface PlayerFlags {
  reportedErrorFor: string | null;
}
