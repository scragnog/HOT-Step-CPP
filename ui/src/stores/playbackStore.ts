/**
 * playbackStore.ts — what is playing, and what plays next.
 *
 * Track list, navigation, shuffle and repeat, crop and fade mode, A/B pairs, and
 * the preferences that persist. It decides WHAT to play. Making sound is
 * audio/engine.ts's job and this file does not reach past its front door.
 *
 * The behaviour now lives in `stores/playback/`:
 *
 *   audible.ts      who owns the speakers — engine, stream, VST, external
 *   preferences.ts  the volume/repeat/rate keys that survive a reload
 *   trackList.ts    the playable playlist that survives a reload
 *   loader.ts       load/cue/play/stop and the one auto-advance timer
 *   navigation.ts   next/previous and the end-of-track policy
 *   transport.ts    play/pause and seek, routed to the audible deck
 *   variants.ts     original / mastered / no-adapter
 *   edit.ts         crop and fade mode
 *   ab.ts           A/B comparison
 *   mediaSession.ts lock screen and headset keys
 *   mirror.ts       the one-way engine and stream state mirrors
 *
 * This file is the composition root: it owns the state object, wires the
 * modules together and keeps the setters that are too small to earn a module.
 * Every import path outside this folder is unchanged.
 *
 * The live MM3 render is still a separate player (mm3StreamStore) because a
 * track being written as you listen has no file, no length and no seekable
 * end. Exactly one of the two owns the audio at a time, and setAudible is the
 * only way that changes.
 */

import { useSyncExternalStore } from 'react';
import { useStoreSelector, createExternalStore } from './externalStore';
import { registerDeckProbe, setPitchRatio } from '@/audio/pitchShift';
import { forgetPeaks } from '@/audio/peaksClient';
import * as engine from '@/audio/engine';
import i18n from '@/i18n';
import { emit } from '@/utils/appEvents';
import { mm3StreamSetVolume } from './mm3StreamStore';

import type { PlaybackState, PlayerFlags } from './playback/types';
import { loadPrefs, savePrefs } from './playback/preferences';
import { loadTrackList, saveTrackList } from './playback/trackList';
import { createLoader, type Loader } from './playback/loader';
import { createNavigation, type Navigation } from './playback/navigation';
import { createTransport, type Transport } from './playback/transport';
import { createVariants } from './playback/variants';
import { createEdit } from './playback/edit';
import { createAB } from './playback/ab';
import { installMediaSession } from './playback/mediaSession';
import { installEngineMirror, installStreamMirror } from './playback/mirror';
import { isFileDeck, isStreamDeck, setAudible } from './playback/audible';

export type { PlaybackTrack, PlaybackSource, PlaybackState } from './playback/types';
export type { PlaybackVariant } from './playback/variants';
export { registerExternalPlayer } from './playback/audible';

// ── Track Converters (delegated to playbackConverters.ts) ────────────────────
export {
  songToTrack,
  playlistItemToTrack,
  recentSongToTrack,
  unifiedRecentSongToTrack,
  audioQueueItemToTrack,
} from './playbackConverters';

// ── State ────────────────────────────────────────────────────────────────────

const prefs = loadPrefs();
const restored = loadTrackList();

const CHANGE_EVENT = 'playback-state-change';

const store = createExternalStore<PlaybackState>(
  {
    currentTrack: restored ? restored.trackList[restored.trackIndex] || null : null,
    trackList: restored?.trackList || [],
    trackIndex: restored?.trackIndex || 0,
    source: restored?.source || 'direct',

    isPlaying: false,
    isLoading: false,
    loadError: null,
    currentTime: 0,
    duration: 0,

    playerActive: false,

    playMastered: false,
    hasMastered: false,
    playNoAdapter: false,
    hasNoAdapter: false,
    currentAudioUrl: null,

    editMode: false,
    editEnd: 'out',
    endEdit: {
      cropIn: 0,
      cropOut: null,
      fadeIn: 0,
      fadeOut: 0,
      curveIn: 'linear',
      curveOut: 'linear',
    },

    abMode: false,
    abTrackA: null,
    abTrackB: null,

    pitch441: false,

    ...prefs,
  },
  { onChange: () => emit(CHANGE_EVENT) },
);

const getSnapshot = store.get;
const subscribe = store.subscribe;
const setState = (patch: Partial<PlaybackState>): void => store.set(patch);

/** Non-reactive read of the current playback state (for event handlers). */
export function getPlaybackState(): PlaybackState {
  return store.get();
}

function persistTrackList(): void {
  const s = store.get();
  saveTrackList({ trackList: s.trackList, trackIndex: s.trackIndex, source: s.source });
}

function persistPrefs(): void {
  const s = store.get();
  savePrefs({
    volume: s.volume,
    shuffle: s.shuffle,
    repeat: s.repeat,
    playbackRate: s.playbackRate,
    spectrumEnabled: s.spectrumEnabled,
  });
}

// ── Wiring ───────────────────────────────────────────────────────────────────
//
// Loader and navigation each need the other (a failed load advances; advancing
// loads), so the two references are bound after both factories return. Nothing
// reads them before module evaluation finishes.

const flags: PlayerFlags = { reportedErrorFor: null };

// Assigned once navigation exists; the loader only calls it from a timer, long
// after module evaluation.
let advanceRef: (reason: string) => void = () => {};

const loader: Loader = createLoader({
  state: getSnapshot,
  set: setState,
  setAudible,
  persistTrackList,
  advance: (reason) => advanceRef(reason),
  flags,
});

const transport: Transport = createTransport({
  state: getSnapshot,
  load: loader.loadTrack,
  isStreamDeck,
});

const navigation: Navigation = createNavigation({
  state: getSnapshot,
  set: setState,
  persist: persistTrackList,
  load: loader.loadTrack,
  seek: transport.seek,
  restart: () => {
    engine.seek(0);
    void engine.play();
  },
});

advanceRef = navigation.next;

const variants = createVariants({ state: getSnapshot, isStreamDeck });
const edit = createEdit({ state: getSnapshot, set: setState });
const ab = createAB({ state: getSnapshot, set: setState, setAudible });

installEngineMirror({
  state: getSnapshot,
  set: setState,
  isFileDeck,
  handleTrackEnded: navigation.handleTrackEnded,
  scheduleAutoAdvance: loader.scheduleAutoAdvance,
  flags,
});
installStreamMirror({ state: getSnapshot, set: setState });
installMediaSession({
  state: getSnapshot,
  subscribe,
  togglePlay: transport.togglePlay,
  previous: navigation.previous,
  next: navigation.next,
  seek: transport.seek,
  t: (key) => i18n.t(key),
});

// The pitch diagnostics (`window.__hotPitch()`, `window.__hotMeasure()`) ask
// the store which deck is audible and what its element is doing. Without this
// they see the audio graph but not the deck feeding it, and cannot tell a slow
// element from a starving shifter. Read lazily: the probe runs only when the
// diagnostic is called, so no element is created at startup.
registerDeckProbe(() => ({
  audible: isStreamDeck() ? 'stream' : isFileDeck() ? 'file' : 'none',
  audibleElement: isFileDeck() ? engine.getElement() : null,
  playing: store.get().isPlaying,
  playbackRate: store.get().playbackRate,
  pitch441: store.get().pitch441,
  currentTime: store.get().currentTime,
  duration: store.get().duration,
}));

// ── Public API ───────────────────────────────────────────────────────────────

/** Play a single track with no navigation context */
export const play = loader.play;
/** Put a track in the player without starting it. */
export const cue = loader.cue;
/** Play a track within a navigable list */
export const playFromList = loader.playFromList;
/** Stop playback entirely — silences every player and collapses the bar. */
export const stop = loader.stop;

export const togglePlay = transport.togglePlay;
export const seek = transport.seek;
export const next = navigation.next;
export const previous = navigation.previous;

/** Pause global playback if it is playing (used by external players before they start). */
export function pauseGlobalPlayback(): void {
  if (store.get().isPlaying) transport.togglePlay();
}

export const setPlaybackVariant = variants.setPlaybackVariant;
export const toggleMastered = variants.toggleMastered;
export const enterABMode = ab.enterABMode;
export const exitABMode = ab.exitABMode;
export const toggleAB = ab.toggleAB;
export const setEditMode = edit.setEditMode;
export const setEditEnd = edit.setEditEnd;
export const setEndCrop = edit.setEndCrop;
export const setEndFade = edit.setEndFade;
export const setEndCurve = edit.setEndCurve;

// ── Setters for Preferences ──────────────────────────────────────────────────

export function setVolume(v: number): void {
  setState({ volume: v });
  if (isStreamDeck()) mm3StreamSetVolume(v);
  else engine.setVolume(v);
  persistPrefs();
}

export function setPlaybackRate(r: number): void {
  setState({ playbackRate: r });
  engine.setRate(r);
  persistPrefs();
}

/** 44.1 kHz replay of a 48 kHz render — pitch only, tempo held.
 *
 *  Deliberately not done by slowing the transport, which is how it used to
 *  work: that dragged tempo along with the pitch and put two variables into a
 *  comparison meant to isolate one. */
export const SR_44K_48K_RATIO = 44100 / 48000; // 0.91875

export function setPitch441(v: boolean): void {
  setState({ pitch441: v });
  setPitchRatio(v ? SR_44K_48K_RATIO : 1);
}

export function setShuffle(v: boolean): void {
  setState({ shuffle: v });
  persistPrefs();
}

export function setRepeat(mode: 'none' | 'all' | 'one'): void {
  setState({ repeat: mode });
  persistPrefs();
}

export function cycleRepeat(): void {
  const modes: Array<'none' | 'all' | 'one'> = ['none', 'all', 'one'];
  const idx = modes.indexOf(store.get().repeat);
  setRepeat(modes[(idx + 1) % modes.length]);
}

export function setSpectrumEnabled(v: boolean): void {
  setState({ spectrumEnabled: v });
  persistPrefs();
}

/** Reload the current track's audio after it has been rewritten on disk (a
 *  crop, say). The file keeps its URL, so both the browser's cache and the
 *  peaks cache have to be told. */
export function reloadCurrentTrack(newDuration?: number): void {
  const track = store.get().currentTrack;
  if (!track) return;

  const bust = (url: string) => `${url.split('?')[0]}?_t=${Date.now()}`;
  for (const url of [track.audioUrl, track.masteredAudioUrl, track.noAdapterAudioUrl]) {
    if (url) forgetPeaks(url);
  }

  setAudible({ kind: 'file' });
  engine.load(
    {
      id: track.id,
      title: track.title,
      original: bust(track.audioUrl),
      mastered: track.masteredAudioUrl ? bust(track.masteredAudioUrl) : undefined,
      noAdapter: track.noAdapterAudioUrl ? bust(track.noAdapterAudioUrl) : undefined,
    },
    { autoplay: store.get().isPlaying },
  );

  if (newDuration !== undefined) setState({ duration: newDuration });
  edit.setEditMode(false);
}

// ── React Hooks ──────────────────────────────────────────────────────────────

/**
 * Subscribe to the full playback state.
 * @deprecated Prefer usePlaybackSelector(s => s.field) — subscribing to the
 * full state re-renders on every currentTime tick.
 */
export function usePlayback(): PlaybackState {
  return useSyncExternalStore(subscribe, getSnapshot);
}

/**
 * Subscribe to a slice of playback state. The component only re-renders when
 * the selected value changes (Object.is equality).
 *
 * @example
 *   const isPlaying = usePlaybackSelector(s => s.isPlaying);
 *   const trackId   = usePlaybackSelector(s => s.currentTrack?.id ?? null);
 */
export function usePlaybackSelector<T>(selector: (state: PlaybackState) => T): T {
  return useStoreSelector(subscribe, getSnapshot, selector);
}
