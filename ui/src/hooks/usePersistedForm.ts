// usePersistedForm.ts — a form whose persisted half is only the user's overrides.
//
// The training cards keep a server-derived base (defaults and a recommendation)
// and store only the fields the user changed, so a later server-side default
// change still reaches anyone who never touched that field. `usePersistedState`
// already reads and writes one storage key; this adds the two form operations the
// cards need on top: set one field, and delete it again to fall back to the base.

import { useCallback } from 'react';
import { usePersistedState } from './usePersistedState';

export interface PersistedForm<T extends object> {
  /** Only the fields the user changed; everything else comes from the base. */
  edits: Partial<T>;
  setEdits: (value: Partial<T> | ((prev: Partial<T>) => Partial<T>)) => void;
  setField: <K extends keyof T>(key: K, value: T[K]) => void;
  /** Drop a field's override, so the base shows through again. */
  resetField: (key: keyof T) => void;
}

export function usePersistedForm<T extends object>(storageKey: string): PersistedForm<T> {
  const [edits, setEdits] = usePersistedState<Partial<T>>(storageKey, {});

  const setField = useCallback(
    <K extends keyof T>(key: K, value: T[K]) => {
      setEdits((prev) => ({ ...prev, [key]: value }));
    },
    [setEdits],
  );

  const resetField = useCallback(
    (key: keyof T) => {
      setEdits((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
    },
    [setEdits],
  );

  return { edits, setEdits, setField, resetField };
}
