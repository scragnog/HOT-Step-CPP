// reviewRows.ts — which rows in "Awaiting review" still want attention.
// Split out of ReviewPanel.tsx so that file exports components only
// (react-refresh/only-export-components).

import type { Yue2ReviewRow } from '@/services/trainingApi';

/** Scored, not-yet-finished, not-already-queued rows eligible for "Finish
 *  scored". A worker-origin row is eligible too: the mirror has already
 *  copied its rungs here, so it finishes like any local run. Exported for a
 *  direct unit test since this logic has no UI to click through in CI. */
export function selectFinishable(
  rest: readonly Yue2ReviewRow[],
  queued: ReadonlySet<string | undefined>,
): Yue2ReviewRow[] {
  return rest.filter(
    (r) => r.best && !r.finished && !r.live && r.status !== 'running' && !queued.has(r.refineRun),
  );
}

export function awaitingReview(row: Yue2ReviewRow): boolean {
  return row.unscored > 0 && !row.reviewed && !row.finished;
}
