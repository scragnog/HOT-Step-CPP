// ladderVisibility.ts — which rungs a YuE2 review ladder may show, and in
// what order. Pure, so it is unit-testable without React.
// Split out of Yue2LadderReview.tsx so that file exports components only
// (react-refresh/only-export-components).

import type { Yue2AitkRunRecord } from '@/services/trainingApi';
import { byNumber } from '@/utils/sort';

/** Blind-ladder visibility for a run: labels pending (known locally, no blind
 *  letters yet) must never fall back to listing rungs in their real, revealing
 *  step order just because every label reads empty — no ladder renders, no
 *  scoring, until the labels land. Pure so it's unit-testable without React. */
export function ladderVisibility(run: Yue2AitkRunRecord | undefined, blindRungs: boolean) {
  const jointLadder =
    run?.options.method === 'base-matched' || run?.options.method === 'fixed-recipe';
  const labelsPending = !!jointLadder && blindRungs && run != null && !run.blindLabels;
  const blind = !!jointLadder && blindRungs && !labelsPending;
  const labelFor = (step: number) => run?.blindLabels?.[step] ?? '';
  // A remote-only rung (pulled from a worker, no local weights yet) is still
  // listenable and scoreable from its previews and meters.
  const ladder =
    run && !labelsPending
      ? [...run.checkpoints].filter((c) => c.arPath && c.narPath).sort(byNumber((x) => x.step))
      : [];
  const visibleLadder = blind
    ? [...ladder].sort((a, b) => labelFor(a.step).localeCompare(labelFor(b.step)))
    : ladder;
  return { jointLadder, labelsPending, blind, labelFor, ladder, visibleLadder };
}
