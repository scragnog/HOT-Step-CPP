// usePersistedState.ts — useState with localStorage persistence
//
// Drop-in replacement for useState that survives page refreshes.
// Also listens for external storage writes (e.g. from queue stores)
// so the top bar stays in sync with Lyric Studio's adapter changes.

import { useState, useEffect } from 'react';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { readJson, readStringOrNull, writeJson, writeString } from '@/utils/storage/storageJson';
import { parseJson } from '@/utils/json';

/** `revive` adjusts what was read back (merge in defaults added since it was
 *  saved, drop one-shot fields). A new `key` (another dataset, say) reads that
 *  key's value instead of carrying the old one over and saving it there. */
export function usePersistedState<T>(
  key: string,
  defaultValue: T,
  revive: (stored: T) => T = (v) => v,
): [T, (value: T | ((prev: T) => T)) => void] {
  const read = (): T => {
    // `null` means "no usable value", so a corrupt write and an absent key take
    // the same path; `revive` is still allowed to reject a shape it outgrew.
    const stored = readJson<T | null>(key, null);
    if (stored === null) return defaultValue;
    try {
      return revive(stored);
    } catch {
      return defaultValue;
    }
  };
  const [state, setState] = useState<T>(read);
  const [stateKey, setStateKey] = useState(key);
  if (stateKey !== key) {
    setStateKey(key);
    setState(read());
  }

  useEffect(() => {
    if (stateKey !== key) return;
    // A refused write (quota, private mode) leaves the value live in React;
    // there is nothing the component could usefully do about it.
    writeJson(key, state);
  }, [key, stateKey, state]);

  // Writes from other tabs. A same-tab write arrives through
  // `writePersistedState` below, which dispatches the same event shape.
  useGlobalEvent('storage', (e) => {
    if (e.key === key && e.newValue !== null) {
      const next = parseJson<T | null>(e.newValue, null);
      if (next !== null) setState(next);
    }
  });

  return [state, setState];
}

/** Write a value to localStorage and notify same-tab `usePersistedState`
 *  listeners. Returns false when the write was refused (quota, private mode).
 *  It never throws: the handoff callers fire this from event handlers and
 *  cannot recover from an exception mid-hand-off. */
export function writePersistedState(key: string, value: unknown): boolean {
  const serialized = JSON.stringify(value);
  // `undefined` has no JSON form; the old path stored the text "undefined",
  // which every reader then treated as corrupt anyway.
  if (serialized === undefined) return false;
  const oldValue = readStringOrNull(key);
  // The same bytes `writeJson(key, value)` stores, without serializing twice.
  if (!writeString(key, serialized)) return false;
  notifyStorageWrite(key, oldValue, serialized);
  return true;
}

/** `storage` events only fire in other tabs, so a same-tab write dispatches its
 *  own. Six modules listen for this event and read `key`/`newValue`
 *  (playlistStore, CreatePanel, InlineAudioQueue, defaultCover, audioGenQueueStore,
 *  usePersistedState), so it stays a `StorageEvent` where the runtime has one. */
function notifyStorageWrite(key: string, oldValue: string | null, newValue: string): void {
  if (typeof window === 'undefined') return;
  try {
    // The window's own constructors, not the globals: a test DOM (linkedom)
    // rejects an event object built from Node's `Event` because it cannot set
    // `eventPhase` on it. Where `StorageEvent` is missing, an `Event` carrying
    // the same three fields is what the listeners read.
    const event =
      typeof window.StorageEvent === 'function'
        ? new window.StorageEvent('storage', { key, oldValue, newValue })
        : Object.assign(new window.Event('storage'), { key, oldValue, newValue });
    window.dispatchEvent(event);
  } catch {
    // No event target in this runtime: the write already landed, and readers
    // will see it on their next read.
  }
}
