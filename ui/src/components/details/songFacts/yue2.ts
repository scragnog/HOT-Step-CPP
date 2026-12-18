// yue2.ts — what a YuE2 row's stored parameters actually mean.
//
// Split out of `songFacts.ts` alongside the MiniMax-Music3 builder. YuE2 is the
// backend with the most to say — a plan stage, a render, per-stage end reasons
// and two adapters — so it is the one that made the old file unreadable.
//
// `gp.yue2` is the render stamp, `gp.yue2Request` the wire as sent. The `yue2*`
// scalars on the params blob are what the panel held at submit time, which is
// why each line prefers the stamp and only falls back to them.

import type { SongParams } from '@/types';
import { formatPercent } from '@/utils/format/format';
import { plural } from '@/utils/format/plural';
import {
  STAGE_REASON,
  add,
  adapterName,
  formatDuration,
  num,
  pretty,
  type Fact,
  type FactGroup,
} from './facts';

export function yue2Facts(gp: SongParams): FactGroup[] {
  const y = gp.yue2 || {};
  const req = gp.yue2Request || {};
  const cot = req.cot ?? gp.yue2Cot;
  const groups: FactGroup[] = [];

  const plan: Fact[] = [];
  if (cot) add(plan, 'Chain of thought', pretty(String(cot)));
  if (y.abc_supplied !== undefined)
    add(plan, 'Score', y.abc_supplied ? 'Supplied (ABC)' : 'Planned by LM');
  const health = y.score_health;
  if (health?.verdict) {
    add(plan, 'Score health', pretty(String(health.verdict)), {
      tone: health.verdict === 'healthy' ? 'good' : 'warn',
      title: health.reason,
    });
  }
  if (health?.bars) {
    add(
      plan,
      'Bars',
      `${health.bars}${
        health.vocalShare !== undefined
          ? ` · ${formatPercent(Number(health.vocalShare))} vocal`
          : ''
      }`,
    );
  }
  if (health?.tempo) add(plan, 'Planned tempo', `${health.tempo} bpm`);
  if (health?.meter) add(plan, 'Meter', String(health.meter));
  const attempts = y.auto_replan?.attempts ?? [];
  const replans = attempts.length;
  if (replans) {
    add(plan, 'Auto-replan', `${replans} ${plural(replans, 'attempt')}`, {
      tone: 'warn',
      title: attempts
        .map(
          (a) =>
            `${a.verdict}: ${a.reason}${Array.isArray(a.flags) && a.flags.length ? ` (${a.flags.join('; ')})` : ''}`,
        )
        .join('\n'),
    });
  }
  // Legibility flags on the plan that was rendered (2026-09-27), and whether
  // the re-plan loop ran out without a clean one.
  const planFlags: string[] = Array.isArray(health?.legibility?.flags)
    ? health.legibility.flags
    : [];
  if (planFlags.length) add(plan, 'Plan flags', planFlags.join('; '), { tone: 'warn' });
  if (y.auto_replan && y.auto_replan.clean === false) {
    add(plan, 'Plan quality', `No clean plan in ${replans} tries; rendered the least-flagged`, {
      tone: 'warn',
    });
  }
  if (plan.length) groups.push({ title: 'Plan', facts: plan });

  const render: Fact[] = [];
  add(render, 'ODE steps', num(y.ode_steps ?? gp.yue2OdeSteps ?? req.ode_steps));
  if (gp.yue2NarSolver || req.ode_method)
    add(render, 'Solver', pretty(String(gp.yue2NarSolver || req.ode_method)));
  if (gp.yue2NarScheduler || req.scheduler)
    add(render, 'Schedule', pretty(String(gp.yue2NarScheduler || req.scheduler)));
  add(render, 'CFG scale', num(y.cfg_scale ?? gp.yue2CfgScale));
  if (y.cfg_lyrics !== undefined) add(render, 'Lyrics CFG', num(y.cfg_lyrics));
  if (gp.yue2NarCacheRatio) add(render, 'NAR cache', num(gp.yue2NarCacheRatio));
  if (y.vae_variant || gp.yue2VaeVariant)
    add(render, 'VAE', pretty(String(y.vae_variant || gp.yue2VaeVariant)));
  if (y.instrumental !== undefined) add(render, 'Vocals', y.instrumental ? 'Instrumental' : 'Sung');
  if (render.length) groups.push({ title: 'Render', facts: render });

  const outcome: Fact[] = [];
  if (y.end_reason) {
    add(outcome, 'Ended', pretty(String(y.end_reason)), {
      tone: y.end_reason === 'completed' ? 'good' : 'warn',
    });
  }
  for (const [stage, reason] of Object.entries(y.stage_end_reasons || {})) {
    // "plan: skipped" alongside "Score: Supplied (ABC)" is the same fact twice,
    // and the second phrasing reads like a failure. Drop it.
    if (stage === 'plan' && reason === 'skipped' && y.abc_supplied) continue;
    // An app-planned score (auto re-plan, instrumental move) also reaches the
    // engine finished, so the engine says "skipped" though a plan did run.
    if (stage === 'plan' && reason === 'skipped' && y.abc_planned) {
      add(outcome, 'Plan stage', 'Planned by the app');
      continue;
    }
    // The orchestrator can plan first, then render with that ABC. The render's
    // skipped result describes only its own job; abc_supplied records whether
    // the score came from the caller before that separate planning pass.
    if (
      stage === 'plan' &&
      reason === 'skipped' &&
      y.abc_supplied === false &&
      req.abc &&
      cot !== 'off'
    ) {
      add(outcome, 'Plan stage', 'Planned by LM');
      continue;
    }
    const mapped = STAGE_REASON[String(reason)];
    add(
      outcome,
      `${pretty(stage)} stage`,
      mapped?.text ?? pretty(String(reason)),
      mapped?.tone ? { tone: mapped.tone } : {},
    );
  }
  add(outcome, 'Measured length', formatDuration(y.duration_s));
  if (outcome.length) groups.push({ title: 'Outcome', facts: outcome });

  // Stamped by the backend at render time. The AR/NAR pick is engine state
  // rather than a request field, so nothing else in gp records it — and the
  // gp.lmAdapter sitting alongside belongs to ACE-Step's 4B planner.
  const adapters: Fact[] = [];
  for (const slot of ['nar', 'ar'] as const) {
    const half = gp.yue2Adapters?.[slot];
    if (!half?.path) continue;
    const label = slot.toUpperCase();
    add(adapters, `${label} adapter`, adapterName(String(half.path)), { title: String(half.path) });
    if (half.trigger) add(adapters, `${label} trigger`, String(half.trigger), { mono: true });
    const sc = half.scales || {};
    for (const [key, name] of [
      ['global', 'Scale'],
      ['attn', 'Attention'],
      ['mlp', 'MLP'],
      ['early', 'Early'],
      ['mid', 'Mid'],
      ['late', 'Late'],
    ] as const) {
      if (sc[key] !== undefined && sc[key] !== 1)
        add(adapters, `${label} ${name.toLowerCase()}`, num(sc[key]));
    }
  }
  if (adapters.length) groups.push({ title: 'Adapters', facts: adapters });

  const seeds: Fact[] = [];
  const seed = gp.seed ?? req.seed;
  const noise = y.noise_seed ?? req.noise_seed;
  // baseSeed is what the user typed; seed is what rendered (base + variation
  // index, or a re-plan seed). Rows before baseSeed existed show only one.
  const base = gp.baseSeed;
  add(seeds, 'Seed', num(base ?? seed), { mono: true });
  if (base !== undefined && seed !== undefined && num(base) !== num(seed)) {
    add(seeds, 'Rendered seed', num(seed), { mono: true });
  }
  // Only worth a line when it is actually a second seed.
  if (noise !== undefined && num(noise) !== num(seed)) {
    add(seeds, 'Noise seed', num(noise), { mono: true });
  }
  if (y.song !== undefined)
    add(seeds, 'Variation', `${Number(y.song) + 1}.${Number(y.variation) + 1}`);
  if (Number(gp.yue2Variations) > 1) add(seeds, 'Variations', num(gp.yue2Variations));
  if (seeds.length) groups.push({ title: 'Reproduction', facts: seeds });

  return groups;
}
