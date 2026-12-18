/**
 * storageEvents.ts — listen for `storage` writes to named keys.
 *
 * The `storage` event fires on `window` for keys written in another tab (and,
 * in this app, for same-tab writes dispatched by `writePersistedState`). A
 * listener usually cares about one or two keys; this attaches one window
 * listener and calls the handler only for those keys.
 */

/** Call `handler` for storage writes to `keys`. Returns the unsubscribe. */
export function onStorageKey(
  keys: string | readonly string[],
  handler: (event: StorageEvent) => void,
): () => void {
  if (typeof window === 'undefined') return () => {};
  const wanted = typeof keys === 'string' ? [keys] : keys;
  const listener = (event: StorageEvent) => {
    if (event.key !== null && wanted.includes(event.key)) handler(event);
  };
  window.addEventListener('storage', listener);
  return () => window.removeEventListener('storage', listener);
}
