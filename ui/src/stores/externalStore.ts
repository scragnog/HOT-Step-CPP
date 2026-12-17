// externalStore.ts — the one subscription primitive for module singletons.
//
// Six stores in this folder hold state outside React and publish it with
// `useSyncExternalStore` (playback, playlist, disco, postProcess,
// retranscribe, abCompare, plus `streaming/core`). Each one had its own copy
// of `notify`/`subscribe`/`getSnapshot`, and three had their own copy of the
// ref-cached selector hook — the subtle part: a selector that returns a fresh
// object on every call would re-render forever, because
// `useSyncExternalStore` compares snapshots with Object.is.
//
// The state machine stays in the owning store (its setters mutate domain
// state); this module owns only the plumbing. Zustand stores do not use it —
// Zustand already provides the same guarantees.
import { useCallback, useEffect, useRef, useSyncExternalStore } from 'react';

export interface ExternalStore<T extends object> {
  /** Current state, for event handlers and other non-reactive reads. */
  get(): T;
  /** Merge fields (or a function of the current state) and notify. */
  set(patch: Partial<T> | ((state: T) => Partial<T>)): void;
  /** Swap the whole state — the only way to delete a key from a record. */
  replace(state: T): void;
  subscribe(listener: () => void): () => void;
}

/**
 * A module-singleton store of `initial`, with one notify path.
 *
 * `onChange` runs after every notification — playbackStore uses it to mirror
 * each change onto its `playback-state-change` window event.
 */
export function createExternalStore<T extends object>(
  initial: T,
  options: { onChange?: () => void } = {},
): ExternalStore<T> {
  let state = initial;
  const listeners = new Set<() => void>();

  function subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  function publish(next: T): void {
    state = next;
    listeners.forEach((listener) => listener());
    options.onChange?.();
  }

  function set(patch: Partial<T> | ((current: T) => Partial<T>)): void {
    publish({ ...state, ...(typeof patch === 'function' ? patch(state) : patch) });
  }

  return { get: () => state, set, replace: publish, subscribe };
}

/**
 * Subscribe to `selector(state)`, re-rendering only when it changes
 * (Object.is). `subscribe` and `getSnapshot` must be stable — pass a store's
 * own functions, not fresh closures.
 */
export function useStoreSelector<T, S>(
  subscribe: (listener: () => void) => () => void,
  getSnapshot: () => T,
  selector: (state: T) => S,
): S {
  const selectorRef = useRef(selector);
  useEffect(() => {
    selectorRef.current = selector;
  });

  const selectedRef = useRef<S>(selector(getSnapshot()));
  const getSelectedSnapshot = useCallback(() => {
    const next = selectorRef.current(getSnapshot());
    if (Object.is(selectedRef.current, next)) return selectedRef.current;
    selectedRef.current = next;
    return next;
  }, [getSnapshot]);

  return useSyncExternalStore(subscribe, getSelectedSnapshot);
}

/** Subscribe to the whole state. Same caveat as `useStoreSelector`: the object
 *  identity must change only when the store publishes a new state. */
export function useStoreSnapshot<T extends object>(store: ExternalStore<T>): T {
  return useSyncExternalStore(store.subscribe, store.get, store.get);
}
