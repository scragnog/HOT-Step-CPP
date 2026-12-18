// numericInput.ts — reading a numeric form box.
//
// `TrainDitForm` and `TrainLmForm` each carried the same three lines, with the
// same trap in them: '' -> Number('') === 0, which is finite, so an emptied box
// would silently select 0. That is a real setting on several of these fields
// (targetLoss 0 = no auto-stop, crop/layers 0 = auto), so an empty box has to
// restore the default instead of choosing one of those modes.

/** A finite number from a text box, or `fallback` when it is empty or junk. */
export function readNumeric(raw: string, fallback: number): number {
  if (raw.trim() === '') return fallback;
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}
