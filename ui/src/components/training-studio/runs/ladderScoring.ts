// ladderScoring.ts — the numbers every engine's checkpoint ladder shares:
// byte sizes, the blind-rungs preference and the combined score. Split out of
// LadderReview.tsx so that file exports components only
// (react-refresh/only-export-components).

import { usePersistedState } from '@/hooks/usePersistedState';
import { formatDecimal } from '@/utils/format/format';

/** Bytes as GiB (2 places) above a gigabyte, else MiB. */
export const mib = (b: number) =>
  b >= 1073741824 ? `${formatDecimal(b / 1073741824, 2)} GiB` : `${(b / 1048576).toFixed(0)} MiB`;

/** One "Blind rungs" preference for every engine's ladder. */
export const BLIND_KEY = 'hs-yue2-blind-rungs';

export const useBlindRungs = () => usePersistedState(BLIND_KEY, true)[0];

/** Overall = (likeness + (6 − corruption)) / 2, to two places; null until
 *  both are scored. YuE2 subtracts a replan penalty on top (yue2BestRung.ts). */
export function plainOverall(
  likeness: number | null | undefined,
  corruption: number | null | undefined,
): number | null {
  if (typeof likeness !== 'number' || typeof corruption !== 'number') return null;
  return Math.round(((likeness + 6 - corruption) / 2) * 100) / 100;
}
