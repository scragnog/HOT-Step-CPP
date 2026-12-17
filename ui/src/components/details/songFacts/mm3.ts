// mm3.ts — what a MiniMax-Music3 row's stored parameters actually mean.
//
// Split out of `songFacts.ts` alongside the YuE2 builder: these two are the
// long ones, and keeping them in one file meant every other backend's builder
// sat between them.
//
// MM3 records three different things here and they are NOT the same source:
// `gp.mm3` is the render stamp, `gp.mm3Request` the wire as sent, and the
// `mm3*` fields on the params blob are leftovers from whichever panel was open
// at submit time (see the trap at the top of `songFacts.ts`).

import type { SongParams } from '@/types';
import { formatPercent } from '@/utils/format/format';
import { isPresent } from '@/utils/guards';
import { add, adapterName, num, pretty, type Fact, type FactGroup } from './facts';

export function mm3Facts(gp: SongParams): FactGroup[] {
  const mm3 = gp.mm3 || {};
  const req = gp.mm3Request || {};
  const groups: FactGroup[] = [];

  const render: Fact[] = [];
  add(render, 'Steps', num(mm3.steps ?? gp.mm3Steps));
  const flowCfg = mm3.cfg_flow;
  add(render, 'Flow CFG', num(typeof flowCfg === 'number' ? Number(flowCfg.toFixed(3)) : flowCfg));
  if (mm3.max_frames) add(render, 'Max frames', num(mm3.max_frames), { mono: true });
  if (mm3.prompt_tokens) add(render, 'Prompt tokens', num(mm3.prompt_tokens), { mono: true });
  if (mm3.sample_rate)
    add(render, 'Sample rate', `${Math.round(Number(mm3.sample_rate) / 1000)} kHz`);
  if (mm3.instrumental !== undefined)
    add(render, 'Vocals', mm3.instrumental ? 'Instrumental' : 'Sung');
  if (gp.duration === -1) add(render, 'Length', 'Model decides');
  if (render.length) groups.push({ title: 'Render', facts: render });

  const adapter: Fact[] = [];
  if (gp.mm3LmAdapter) {
    add(adapter, 'LM adapter', adapterName(String(gp.mm3LmAdapter)), {
      title: String(gp.mm3LmAdapter),
    });
    if (gp.mm3LmAdapterMode) add(adapter, 'Apply', pretty(String(gp.mm3LmAdapterMode)));
    if (gp.mm3LmAdapterScale !== undefined) add(adapter, 'Scale', num(gp.mm3LmAdapterScale));
    if (gp.mm3LmAdapterScaleAttn !== undefined && gp.mm3LmAdapterScaleAttn !== 1) {
      add(adapter, 'Attention', num(gp.mm3LmAdapterScaleAttn));
    }
    if (gp.mm3LmAdapterScaleMlp !== undefined && gp.mm3LmAdapterScaleMlp !== 1) {
      add(adapter, 'MLP', num(gp.mm3LmAdapterScaleMlp));
    }
  }
  if (adapter.length) groups.push({ title: 'Adapter', facts: adapter });

  // Cover Studio (code forcing): which plank, and how hard it was held.
  const cover: Fact[] = [];
  const plank = gp.mm3PlankPath || gp.mm3CoverPlank;
  if (plank) {
    // Cover modes (Cover Studio): Pin forces the plank; the others follow its guide.
    const MODES: Record<string, string> = {
      follow: 'Follow source',
      'follow-depth': 'Follow source, depth fix',
      'follow-stream': 'Follow source, stream fix',
      product: 'Product rule',
      blend: 'State blend',
    };
    add(cover, 'Mode', MODES[String(gp.mm3CoverMode)] ?? 'Pin');
    add(
      cover,
      'Plank',
      String(plank)
        .replace(/\.mm3plank$/, '')
        .slice(0, 8),
      { mono: true, title: String(plank) },
    );
    if (gp.mm3PlankLaundered !== undefined) {
      add(
        cover,
        'Laundered',
        gp.mm3PlankLaundered ? 'Yes' : 'No',
        gp.mm3PlankLaunderModels ? { title: String(gp.mm3PlankLaunderModels) } : undefined,
      );
    }
    if (gp.mm3PlankLaunderSteps !== undefined)
      add(cover, 'Launder steps', num(gp.mm3PlankLaunderSteps));
    if (gp.mm3PlankLaunderSeed !== undefined)
      add(cover, 'Launder seed', String(gp.mm3PlankLaunderSeed));
    if (gp.mm3PlankLaunderCaption !== undefined)
      add(cover, 'Source caption', String(gp.mm3PlankLaunderCaption));
    if (gp.mm3CoverMode) {
      if (gp.mm3GuideProduct !== undefined) add(cover, 'Weight', num(gp.mm3GuideProduct));
      else add(cover, 'Strength', num(gp.mm3GuideScale));
      add(cover, 'Candidates', num(gp.mm3GuideK));
      const FIX = ['Off', 'Depth', 'Stream 0', 'Both'];
      if (gp.mm3GuideStateFix !== undefined)
        add(cover, 'State fix', FIX[Number(gp.mm3GuideStateFix)] ?? String(gp.mm3GuideStateFix));
      if (gp.mm3BlendAmount !== undefined)
        add(cover, 'Blend', `${formatPercent(Number(gp.mm3BlendAmount))}`);
      if (Number(gp.mm3GuideSeconds) > 0) add(cover, 'Trim', `${num(gp.mm3GuideSeconds)} s`);
    } else add(cover, 'Forcing', gp.mm3PlankSemanticOnly ? 'Semantic only' : 'Full replay');
    if (gp.mm3PlankSemanticOnly && !gp.mm3CoverMode) {
      add(
        cover,
        'Bias',
        gp.mm3ForceBias === '' || gp.mm3ForceBias === undefined ? 'Hard pin' : num(gp.mm3ForceBias),
      );
      const p = gp.mm3ForcePattern;
      if (p) {
        const rules = [
          p.prefixSeconds && `prefix ${p.prefixSeconds} s`,
          p.anchorEvery && `every ${p.anchorEvery} frames`,
          p.pinnedRanges?.length &&
            p.pinnedRanges.map((r: number[]) => `${r[0]}-${r[1]}`).join(', '),
        ].filter(isPresent);
        add(cover, 'Pattern', `${rules.join(' + ')}${p.invert ? ' (inverted)' : ''}`);
      }
    }
    if (gp.mm3PlankTrimSeconds && !gp.mm3CoverMode)
      add(cover, 'Trim', `${num(gp.mm3PlankTrimSeconds)} s`);
  }
  // Sound: the source's latents blended into the flow (audio to audio).
  if (Number(gp.mm3A2aStrength) > 0) {
    add(cover, 'Sound', num(gp.mm3A2aStrength));
    if (Number(gp.mm3A2aHold) > 0) add(cover, 'Hold', num(gp.mm3A2aHold));
    if (Number(gp.mm3A2aSourceSeconds) > 0)
      add(cover, 'Source trim', `${num(gp.mm3A2aSourceSeconds)} s`);
  }
  if (cover.length) groups.push({ title: 'Cover', facts: cover });

  const seeds: Fact[] = [];
  add(seeds, 'Seed', num(gp.seed), { mono: true });
  if (gp.mm3ArSeed !== undefined && gp.mm3ArSeed !== '')
    add(seeds, 'Planner seed', num(gp.mm3ArSeed), { mono: true });
  if (Number(gp.mm3Takes) > 1) {
    add(seeds, 'Take', `${Number(gp.mm3Take) + 1} of ${gp.mm3Takes}`);
    add(seeds, 'Base seed', num(gp.mm3BaseSeed), { mono: true });
  }
  if (req.model) add(seeds, 'Model', String(req.model), { title: String(req.model) });
  if (seeds.length) groups.push({ title: 'Reproduction', facts: seeds });

  return groups;
}
