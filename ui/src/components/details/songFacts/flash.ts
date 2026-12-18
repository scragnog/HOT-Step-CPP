// flash.ts — the ACE Music v1 Flash backend's own keys.
//
// Split out of `songFacts.ts` the same way `mm3.ts` and `yue2.ts` were: one
// backend's builder should be readable without the others in the way.

import type { SongParams } from '@/types';
import { add, formatDuration, num, type Fact, type FactGroup, type FlashParams } from './facts';

export function flashFacts(gp: SongParams): FactGroup[] {
  const flash = gp as SongParams & FlashParams;
  const groups: FactGroup[] = [];

  const plan: Fact[] = [];
  add(plan, 'Tempo', num(flash.flashPlan?.bpm));
  add(plan, 'Key', flash.flashPlan?.keyscale ?? '');
  add(plan, 'Metre', flash.flashPlan?.timesignature ?? '');
  add(plan, 'Planned length', formatDuration(flash.flashPlan?.duration));

  const settings: Fact[] = [];
  add(settings, 'LM depth', num(flash.flashDepth));
  add(settings, 'Seed', num(gp.seed), { mono: true });
  add(settings, 'Solver', flash.flashSampler ?? '');
  // 0 = the solver's own count (engine flow_default_steps).
  if (flash.flashSampler) {
    add(settings, 'DiT steps', num(flash.flashSteps || (flash.flashSampler === 'ab3' ? 15 : 16)));
  }
  if (flash.flashAbc !== undefined) add(settings, 'Score', flash.flashAbc ? 'Written' : 'Skipped');
  if (flash.flashStream !== undefined) {
    add(settings, 'Play while rendering', flash.flashStream ? 'On' : 'Off');
  }
  if (flash.flashStream && flash.flashRedo) add(settings, 'Seam redo', `${flash.flashRedo} frames`);
  // Temperature / top-k / top-p / repetition penalty over the window, per LM stage.
  for (const [label, name] of [
    ['Plan sampling', 'Plan'],
    ['Score sampling', 'Abc'],
    ['Music sampling', 'Music'],
  ] as const) {
    if (
      flash[`flash${name}Temperature`] === undefined ||
      (name === 'Abc' && flash.flashAbc === false)
    ) {
      continue;
    }
    add(
      settings,
      label,
      [
        `T ${flash[`flash${name}Temperature`]}`,
        `K ${flash[`flash${name}TopK`]}`,
        `P ${flash[`flash${name}TopP`]}`,
        `penalty ${flash[`flash${name}Penalty`]} / ${flash[`flash${name}Window`]}`,
      ].join(' · '),
      { mono: true },
    );
  }
  const files: Fact[] = [];
  add(files, 'LM', flash.flashLm ?? '');
  add(files, 'DiT', flash.flashDit ?? '');
  add(files, 'Decoder', flash.flashDecoder ?? '');

  if (plan.length) groups.push({ title: 'Flash plan', facts: plan });
  if (settings.length) groups.push({ title: 'Generation', facts: settings });
  if (files.length) groups.push({ title: 'Models', facts: files });
  return groups;
}
