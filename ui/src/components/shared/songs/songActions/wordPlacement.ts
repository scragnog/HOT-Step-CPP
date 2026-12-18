// wordPlacement.ts — reading a song row's duration in seconds.
// Split out of WordPlacementEditor.tsx so that file exports components only
// (react-refresh/only-export-components).

/** A song row's duration is seconds or a formatted "m:ss"; the editor works in seconds. */
export function durationSeconds(value: unknown): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string') {
    const mmss = /^(\d+):(\d{1,2})$/.exec(value.trim());
    if (mmss) return Number(mmss[1]) * 60 + Number(mmss[2]);
    const n = Number(value);
    return Number.isFinite(n) ? n : 0;
  }
  return 0;
}
