/**
 * App-level window events.
 *
 * The stores and panels talk to each other through `window` CustomEvents
 * (song created, song renamed, restarting, post-processing finished). Senders
 * and listeners had drifted on whether `detail` was always present, so a
 * listener reading `e.detail.songId` could throw on a sender that omitted it.
 *
 * `AppEventMap` names each event's payload once, `emit` checks it at the
 * sender and `on` hands it to the listener already unwrapped — no
 * `(e as CustomEvent).detail` and no `detail || {}` in the listeners.
 */

import type { Song } from '@/types';

export interface AppEventMap {
  'song-created': { song: Song };
  'song-renamed': { songId: string; title: string };
  'song-postprocessed': { songId: string; masteredAudioUrl?: string };
  'song-postprocess-reverted': { songId: string };
  'song-reuse-score': { song: Song };
  'hotstep:open-song': { songId: string };
  'hotstep:restarting': undefined;
  'hotstep:restart-cancelled': undefined;
  'hotstep:download-saved': { path?: string; error?: string };
  'open-import-tracks': undefined;
  'open-cover-art-prompt': { song: Song };
  'cover-art-updated': { songId: string; coverUrl?: string };
}

/** Dispatch a typed app event. Unknown names still work through the loose
 *  overload below, so module-local events (the playlist-change signal) do not
 *  have to be registered here. */
export function emit<K extends keyof AppEventMap>(
  name: K,
  ...detail: AppEventMap[K] extends undefined ? [] : [AppEventMap[K]]
): void;
export function emit(name: string, detail?: unknown): void;
export function emit(name: string, detail?: unknown): void {
  window.dispatchEvent(
    detail === undefined ? new CustomEvent(name) : new CustomEvent(name, { detail }),
  );
}

function listen(name: string, listener: EventListener): () => void {
  window.addEventListener(name, listener);
  return () => window.removeEventListener(name, listener);
}

/** Listen for a typed app event. Returns the unsubscribe function; listeners
 *  registered at module scope may ignore it, as before. */
export function on<K extends keyof AppEventMap>(
  name: K,
  handler: (detail: AppEventMap[K]) => void,
): () => void {
  return listen(name, (event) => handler((event as CustomEvent<AppEventMap[K]>).detail));
}

/** Listen for a native window event (one whose payload is the Event itself, not a CustomEvent detail). */
export function onWindow(name: string, listener: (event: Event) => void): () => void {
  return listen(name, listener);
}
