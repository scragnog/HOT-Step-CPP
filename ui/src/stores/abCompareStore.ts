/**
 * abCompareStore.ts — A/B comparison state for pinning two tracks and
 * opening a parameter diff modal.
 *
 * Module singleton via `stores/externalStore` (one subscription path and the
 * shared selector hook); playback is delegated to
 * playbackStore.enterABMode().
 */

import type { PlaybackTrack } from './playbackStore';
import { enterABMode } from './playbackStore';
import { createExternalStore, useStoreSelector, useStoreSnapshot } from './externalStore';

// ── Types ────────────────────────────────────────────────────────────────────

export interface ABCompareState {
  trackA: PlaybackTrack | null;
  trackB: PlaybackTrack | null;
  isModalOpen: boolean;
}

// ── State ────────────────────────────────────────────────────────────────────

const store = createExternalStore<ABCompareState>({
  trackA: null,
  trackB: null,
  isModalOpen: false,
});

// ── Public API ───────────────────────────────────────────────────────────────

export function setTrackA(track: PlaybackTrack | null): void {
  store.set({ trackA: track });
}

export function setTrackB(track: PlaybackTrack | null): void {
  store.set({ trackB: track });
}

export function openModal(): void {
  const { trackA, trackB } = store.get();
  if (trackA && trackB) store.set({ isModalOpen: true });
}

export function closeModal(): void {
  store.set({ isModalOpen: false });
}

export function clear(): void {
  store.replace({ trackA: null, trackB: null, isModalOpen: false });
}

/** Start A/B dual playback via playbackStore */
export function playAB(): void {
  const { trackA, trackB } = store.get();
  if (trackA && trackB) enterABMode(trackA, trackB);
}

// ── React Hooks ──────────────────────────────────────────────────────────────

export function useABCompare(): ABCompareState {
  return useStoreSnapshot(store);
}

export function useABCompareSelector<T>(selector: (state: ABCompareState) => T): T {
  return useStoreSelector(store.subscribe, store.get, selector);
}
