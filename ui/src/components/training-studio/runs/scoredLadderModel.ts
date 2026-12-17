// scoredLadderModel.ts — the non-component helpers for a scored ladder.
// Kept out of ScoredLadderRows.tsx so that file exports components only
// (react-refresh/only-export-components).

import { plainOverall } from './ladderScoring';
import type { ScoredLadder, ScoredPreview, ScoredRung } from './ScoredLadderRows';

/** A "Render more" take carries its random seed in the name (`…-s123.wav`);
 *  the take without one is the run's fixed seed, the one rungs compare on. */
export const extraTake = (p: ScoredPreview) => p.extra ?? /-s\d+\.wav$/i.test(p.file);

/** Base first (when the run rendered one), then every saved checkpoint, plus
 *  any step that has previews but whose checkpoint is gone (listen only). */
export function scoredRungs(ladder: Pick<ScoredLadder, 'checkpoints' | 'previews'>): ScoredRung[] {
  const rungs = new Map<string, ScoredRung>();
  const base = ladder.previews.filter(p => p.base);
  if (base.length) rungs.set('base', { step: 0, base: true, takes: base });
  for (const c of ladder.checkpoints) rungs.set(String(c.step), { step: c.step, base: false, ref: c.ref, loss: c.loss, takes: [] });
  for (const p of ladder.previews.filter(v => !v.base)) {
    const r = rungs.get(String(p.step)) ?? { step: p.step, base: false, loss: p.loss, takes: [] };
    r.takes.push(p);
    rungs.set(String(p.step), r);
  }
  for (const r of rungs.values()) r.takes.sort((a, b) => Number(extraTake(a)) - Number(extraTake(b)) || a.ts - b.ts);
  return [...rungs.values()].sort((a, b) => Number(b.base) - Number(a.base) || a.step - b.step);
}

/** Overall per scored checkpoint, and the best: highest, ties to the earlier step. */
export function scoredOverall(ladder: Pick<ScoredLadder, 'checkpoints' | 'scores'>) {
  const byStep = new Map(ladder.scores.map(s => [s.step, s]));
  const overall = new Map(ladder.checkpoints.map(c => [c.step, plainOverall(byStep.get(c.step)?.likeness, byStep.get(c.step)?.corruption)]));
  let best: number | undefined;
  for (const [step, o] of [...overall].sort((a, b) => a[0] - b[0])) if (o !== null && (best === undefined || o > overall.get(best)!)) best = step;
  return { overall, best };
}
