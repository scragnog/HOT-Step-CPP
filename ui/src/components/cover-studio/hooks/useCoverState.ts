// useCoverState.ts — Cover Studio's one persisted-state seam.
//
// The studio saves every setting under `cover-studio-<key>`. A field is one
// call: the read, the default and the write have one home, so adding a setting
// does not add an effect and a key cannot drift between the two halves.
//
// `usePersistedState` already owns the read, the write, the cross-tab listener
// and the same-tab notification; this only applies the studio's prefix, which
// the old `restore`/`persist` helpers applied by hand.

import { usePersistedState } from '@/hooks/usePersistedState';

/** The storage prefix Cover Studio has always used; saved settings depend on it. */
const COVER_STORAGE_PREFIX = 'cover-studio-';

/** `revive` repairs a shape that outgrew what was saved, exactly as
 *  `usePersistedState` defines it; the argument is optional so a plain field
 *  stays one call. */
export function useCoverState<T>(
  key: string,
  fallback: T,
  revive?: (stored: T) => T,
): [T, (value: T | ((prev: T) => T)) => void] {
  return usePersistedState<T>(COVER_STORAGE_PREFIX + key, fallback, revive);
}
