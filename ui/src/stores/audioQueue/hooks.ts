import { useSyncExternalStore, useEffect, useRef, useCallback } from 'react';
import { rt, _getSnapshot, _subscribe, queueOwner } from './runtime';
import type { AudioGenQueueState } from './runtime';

export function useAudioQueueOwner(): 'browser' | 'migrating' | 'server' {
  return useSyncExternalStore(_subscribe, queueOwner, queueOwner);
}

/** True while a row still needs the server projection followed at the active
 *  cadence. Includes studio-only rows that have no server item yet. */
export function hasActiveQueueWork(): boolean {
  return rt.state.items.some(
    (item) =>
      item.status === 'pending' ||
      item.status === 'loading-adapter' ||
      item.status === 'generating',
  );
}

/**
 * Subscribe to a derived slice of queue state.  The component only re-renders
 * when the selected value changes (Object.is equality).
 *
 * @example
 *   const activeCount = useAudioGenQueueSelector(s =>
 *     s.items.filter(i => i.status === 'generating').length
 *   );
 */
export function useAudioGenQueueSelector<T>(selector: (state: AudioGenQueueState) => T): T {
  const selectorRef = useRef(selector);
  useEffect(() => {
    selectorRef.current = selector;
  });

  const selectedRef = useRef<T>(selector(rt.state));

  const getSelectedSnapshot = useCallback(() => {
    const next = selectorRef.current(rt.state);
    if (Object.is(selectedRef.current, next)) return selectedRef.current;
    selectedRef.current = next;
    return next;
  }, []);

  return useSyncExternalStore(_subscribe, getSelectedSnapshot, getSelectedSnapshot);
}
