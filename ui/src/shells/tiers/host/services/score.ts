// The real planner behind the lead-sheet preview (S12): YuE2's Chain of Thought run alone (POST /generate/yue2/plan,
// skin-api yue2.generateScore), sent the desk's own Create request with the preview's seed, as Classic's Create sends
// its form to the same route. The planner's ABC is kept as written (saved and rendered as is); the preview's drawing
// (derive/score.ts: four notes a bar on a G-major staff) is folded from its Vocal voice.

import { intentKit, yue2 } from '../../../../skin-api';
import { createIntent } from '../../derive.ts';
import type { RealApp, Score, ScoreAsk } from '../../derive.ts';
import { ix } from '../../app/model/index.ts';
import { defineService } from '../../app/register/services.ts';
import { pendingModelChanges, useDesk } from '../../app/store/desk.ts';
import { switchTo } from './generate.ts';

/** The desk's Create request as a YuE2 render would send it, with YuE2 the active backend (the plan route needs it). */
export async function yue2Params(): Promise<Record<string, unknown>> {
  await pendingModelChanges();
  await switchTo('yue2');
  return createIntent(ix, useDesk.getState().desk, intentKit() as unknown as RealApp).params;
}

const LETTERS = 'CDEFGAB', G4 = LETTERS.indexOf('G') + 7 * 4;
/** Each note of a bar as a step of the drawing's scale (0 is G4, 8 is A5), folded by octaves into that range. */
function barNotes(bar: string): number[] {
  const out: number[] = [];
  for (const m of bar.replace(/"[^"]*"|![^!]*!|\[[A-Za-z]:[^\]]*\]/g, '').matchAll(/[\^_=]*([A-Ga-g])([,']*)/g)) {
    const l = m[1]!, oct = (l === l.toLowerCase() ? 5 : 4) + [...m[2]!].reduce((a, c) => a + (c === "'" ? 1 : -1), 0);
    let d = LETTERS.indexOf(l.toUpperCase()) + 7 * oct - G4;
    while (d < 0) d += 7;
    while (d > 8) d -= 7;
    out.push(d);
  }
  /* the drawing has room for four notes a bar: an even pick of a busier one */
  return out.length <= 4 ? out : [0, 1, 2, 3].map(i => out[Math.floor(i * out.length / 4)]!);
}

/** The planner's ABC as the preview draws it: its sections (the `%` lines) and the Vocal voice's bars. */
export function scoreOf(abc: string, seed: number, verdict: string, est: number | undefined, ask: ScoreAsk): Score {
  const order: string[] = [], meas: Score['meas'] = [];
  let vocal = false, first = true;
  for (const raw of abc.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('%')) {
      const name = line.slice(1).trim();
      if (name && !name.startsWith('%')) { order.push(name[0]!.toUpperCase() + name.slice(1)); first = true; }
      continue;
    }
    if (/^V:/.test(line)) { vocal = /vocal/i.test(line); continue; }
    if (/^[A-Za-z]:/.test(line) || !vocal) continue;
    const si = Math.max(0, order.length - 1);
    if (!order.length) order.push('Verse');
    for (const bar of line.replace(/%.*$/, '').split(/\|+\]?|:\||\|:/)) {
      if (!bar.trim()) continue;
      /* a multi-bar rest is that many empty bars */
      const rest = /^\s*Z(\d*)\s*$/.exec(bar);
      for (let i = 0, n = rest ? Number(rest[1] || 1) : 1; i < n; i++) { meas.push({ b: rest ? [] : barNotes(bar), si, first }); first = false; }
    }
  }
  return {
    seed, order, meas, lyricBars: meas.length,
    /* the planner's "unknown" (no vocal line) is drawn as the runaway it is redrawn as */
    verdict: verdict === 'healthy' || verdict === 'long' ? verdict : 'runaway',
    est: est ?? Math.round(meas.length * 4 * 60 / Number(/^Q:[^=\n]*=\s*(\d+)/m.exec(abc)?.[1] ?? 96)),
    abc, title: ask.title || (/^T:\s*(.+)$/m.exec(abc)?.[1]?.trim() ?? ''),
    /* the drawing's chords are made up from the notes (derive/score.ts barChord): a real plan's are not those */
    chords: false,
  };
}

export function registerScore(): void {
  defineService('score', {
    async plan(seed, ask) {
      try {
        const r = await yue2.generateScore({ ...(await yue2Params()), randomSeed: false, seed } as never);
        return scoreOf(r.abc, r.seed, r.health.verdict, r.health.estSeconds, ask);
      } catch (e) {
        useDesk.getState().showToast({ text: `The planner wrote no score: ${e instanceof Error ? e.message : String(e)}` });
        throw e;
      }
    },
  });
}
