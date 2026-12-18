// useTrainCardForm.ts — the form relationship every training card shares.
//
// A card's form is DERIVED, never seeded: the server's defaults (and a
// recommendation, where one overrides them) underneath, the user's edits on top.
// No effect copies one into the other, so there is no window where the form holds
// stale numbers, and resetting a field means deleting the override rather than
// writing today's default down as if the user had chosen it.
//
// The cards differ in their field sets and their JSX, not in this relationship.
// Proved on `Mm3TrainCard` first; the YuE2 cards adopt it in
// 34.3/34.4.

import { usePersistedForm, type PersistedForm } from '@/hooks/usePersistedForm';

export interface TrainCardFormOptions<T extends object> {
  /** Where this card's overrides live — per dataset, usually. */
  storageKey: string;
  /** The server-derived values the edits sit on top of; null until loaded. */
  base: T | null;
}

export interface TrainCardForm<T extends object> extends PersistedForm<T> {
  /** `base` with the edits applied, or null while the base is unknown. */
  form: T | null;
}

export function useTrainCardForm<T extends object>({
  storageKey,
  base,
}: TrainCardFormOptions<T>): TrainCardForm<T> {
  const persisted = usePersistedForm<T>(storageKey);
  // `base` is rebuilt from the server status on every render, so memoising the
  // merge would compare a fresh object every time. Keep it plain.
  const form = base ? { ...base, ...persisted.edits } : null;
  return { ...persisted, form };
}
