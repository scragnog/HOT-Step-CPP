import {
  YUE2_JOINT_FIXED_RECIPE,
  YUE2_JOINT_FORM_DEFAULTS,
} from '../../../../../server/src/contracts/trainingRecipes';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { formatDecimal } from '@/utils/format/format';
import { formatDurationMs } from '@/utils/training/trainingEta';
import { lossDescentRate, lossTargetEta } from '../lib/trainingTargetEta';
import { trainingRunEta } from '../lib/trainingRunEta';
import type { Yue2Point } from '../lib/yue2ChartData';

/** The fixed recipe's schedule, read from the recipe table the server forces:
 *  the card cannot show a step count or seed the run does not use. */
export const FIXED_RECIPE_SCHEDULE = {
  steps: YUE2_JOINT_FIXED_RECIPE.steps,
  seed: YUE2_JOINT_FIXED_RECIPE.seed,
  saveEvery: YUE2_JOINT_FIXED_RECIPE.saveEvery,
} as const;
export const DEFAULT_FORM: Yue2JointTrainRequest =
  YUE2_JOINT_FORM_DEFAULTS as Yue2JointTrainRequest;
/** The recipe default for the chosen adapter type: picking LoRA/DoRA fills
 *  alpha, which is that type's default, not an edit (#318). The adapter type
 *  itself still shows as changed. */
export function baselineFor(
  f: Pick<Yue2JointTrainRequest, 'adapterType' | 'rank' | 'method'>,
): Record<string, unknown> {
  const base: Record<string, unknown> = { ...DEFAULT_FORM };
  return {
    ...base,
    ...((f.adapterType ?? 'lora') === 'lokr' ? {} : { alpha: f.rank ?? 64 }),
    ...(f.method === 'fixed-recipe' ? FIXED_RECIPE_SCHEDULE : {}),
  };
}

export function createPresetLoadGate() {
  let pending = false;
  return {
    get pending() {
      return pending;
    },
    begin() {
      if (pending) return false;
      pending = true;
      return true;
    },
    release() {
      pending = false;
    },
    capture<T>(fn: () => T): T {
      if (pending)
        throw new Error('Wait for the preset to finish loading before starting training.');
      return fn();
    },
  };
}

/** The four fused sites the joint trainer adapts, as [input, output] widths:
 *  hidden 2048, q 2048, kv 1024, ff 6144 (yue2-aitk-train-state.h dims). */
const JOINT_SITE_SHAPES: ReadonlyArray<readonly [number, number]> = [
  [2048, 4096], // attn_qkv
  [2048, 2048], // attn_output
  [2048, 12288], // ffn_gate_up
  [6144, 2048], // ffn_down
];

/** LyCORIS factorization(dimension, factor), ported from engine/src/lokr-common.h
 *  so the card and the trainer cannot disagree about a site's shape. */
export function lokrFactorization(dimension: number, factor: number): [number, number] {
  if (factor > 0 && dimension % factor === 0) {
    const m = Math.min(factor, dimension / factor);
    return [m, dimension / m];
  }
  const cap = factor < 0 ? dimension : factor;
  let m = 1;
  let n = dimension;
  const length = m + n;
  while (m < n) {
    let newM = m + 1;
    while (dimension % newM !== 0) newM++;
    const newN = dimension / newM;
    if (newM + newN > length || newM > cap) break;
    m = newM;
    n = newN;
  }
  return m > n ? [n, m] : [m, n];
}

/** LyCORIS keeps w2 monolithic unless the factorized form is strictly cheaper. */
function lokrW2Mono(dim: number, outK: number, inN: number): boolean {
  return !(dim < Math.max(outK, inN) / 2);
}

export type EffectiveScale = {
  /** alpha / rank for LoRA and DoRA, alpha / dim for a factorized LoKr site. */
  factorised: number;
  /** 1 on a monolithic LoKr site, where LyCORIS forces alpha = dim (K6). */
  monolithic: number | null;
  factorisedSites: number;
  sites: number;
};

/** The scale the engine applies to each site's delta, from the same numbers the
 *  run uses: alpha / rank, or alpha / dim with the monolithic sites forced to
 *  1. null when the rank or dim is not a positive number. */
export function effectiveScale(
  f: Pick<Yue2JointTrainRequest, 'adapterType' | 'rank' | 'alpha' | 'lokrDim' | 'lokrFactor'>,
): EffectiveScale | null {
  const alpha = Number(f.alpha);
  if (!Number.isFinite(alpha) || alpha <= 0) return null;
  if ((f.adapterType ?? 'lora') !== 'lokr') {
    const rank = Number(f.rank);
    if (!Number.isFinite(rank) || rank <= 0) return null;
    return {
      factorised: alpha / rank,
      monolithic: null,
      factorisedSites: JOINT_SITE_SHAPES.length,
      sites: JOINT_SITE_SHAPES.length,
    };
  }
  const dim = Number(f.lokrDim ?? 128);
  const factor = Number(f.lokrFactor ?? 4);
  if (!Number.isFinite(dim) || dim <= 0 || !Number.isFinite(factor)) return null;
  let factorisedSites = 0;
  for (const [input, output] of JOINT_SITE_SHAPES) {
    const [, outK] = lokrFactorization(output, factor);
    const [, inN] = lokrFactorization(input, factor);
    if (!lokrW2Mono(dim, outK, inN)) factorisedSites++;
  }
  return {
    factorised: alpha / dim,
    monolithic: 1,
    factorisedSites,
    sites: JOINT_SITE_SHAPES.length,
  };
}

/** A chart point the joint runner reported, loss and KL terms included. */
export type JointStepPoint = Yue2Point;

export function jointLossRate(points: JointStepPoint[]): number | null {
  return lossDescentRate(
    points.map((p) => p.ma20).filter((v): v is number => typeof v === 'number'),
  );
}

/** Steps in the KL trend fit; the engine's kKlTrendWindow (yue2-aitk-runtime.cpp). */
const KL_TREND_WINDOW = 30;

/** What the engine's KL stop reads at the last of `kls`: a least-squares line
 *  through the last 30 read at its end (trend), or the 20-step mean. null until
 *  the window is full, as in the engine. `slope` is per step (trend only). */
function klStopReading(
  kls: number[],
  mode: 'mean' | 'trend',
): { value: number; slope?: number } | null {
  const n = mode === 'trend' ? KL_TREND_WINDOW : 20;
  if (kls.length < n) return null;
  const v = kls.slice(-n);
  const ym = v.reduce((s, x) => s + x, 0) / n;
  if (mode === 'mean') return { value: ym };
  const xm = (n - 1) / 2;
  let sxy = 0,
    sxx = 0;
  v.forEach((y, i) => {
    sxy += (i - xm) * (y - ym);
    sxx += (i - xm) ** 2;
  });
  const slope = sxy / sxx;
  return { value: ym + slope * (n - 1 - xm), slope };
}

/** The step cap's ETA. Previews render in parallel with training here, so none
 *  are left to add. */
export function jointCapEta(points: JointStepPoint[], form: Yue2JointTrainRequest) {
  const last = points[points.length - 1];
  const durations = points
    .map((p) => p.stepMs)
    .filter((ms): ms is number => typeof ms === 'number' && ms > 0)
    .slice(-20);
  if (!last || !durations.length) return null;
  return trainingRunEta({
    step: last.step,
    totalSteps: form.steps,
    msPerStep: durations.reduce((s, ms) => s + ms, 0) / durations.length,
    everySteps: 0,
    previews: [],
  });
}

/** The stop-mode branches' text; null when the run just stops at its step cap,
 *  which the shared ETA line states. */
export function jointEta(points: JointStepPoint[], form: Yue2JointTrainRequest): string | null {
  const last = points[points.length - 1];
  const durations = points
    .map((p) => p.stepMs)
    .filter((ms): ms is number => typeof ms === 'number' && ms > 0)
    .slice(-20);
  if (!last || !durations.length) return '';
  const pace = durations.reduce((sum, ms) => sum + ms, 0) / durations.length;
  const remaining = Math.max(0, form.steps - last.step);
  const capMs = jointCapEta(points, form)?.ms ?? 0;
  if (form.stopMode === 'kl' && form.targetKl && form.targetKl > 0) {
    const all = points.map((p) => p.arKl).filter((v): v is number => typeof v === 'number');
    const reading = klStopReading(all, form.targetKlMode ?? 'mean');
    if (!reading) return `AR KL warming up · cap ${formatDurationMs(capMs)}`;
    const mean = reading.value;
    if (mean >= form.targetKl) return `KL target reached · cap ${formatDurationMs(capMs)}`;
    const older = points
      .slice(-40, -20)
      .map((p) => p.arKl)
      .filter((v): v is number => typeof v === 'number');
    const rate =
      reading.slope ??
      (older.length === 20 ? (mean - older.reduce((s, v) => s + v, 0) / 20) / 20 : 0);
    if (!(rate > 0))
      return `AR KL ${formatDecimal(mean, 2)} of ${form.targetKl} · cap ${formatDurationMs(capMs)}`;
    const stepsToTarget = (form.targetKl - mean) / rate;
    return stepsToTarget > remaining
      ? `KL ${formatDecimal(mean, 2)} · target unlikely before cap · cap ${formatDurationMs(capMs)}`
      : `KL ${formatDecimal(mean, 2)} · target ETA ${formatDurationMs(Math.max(1, stepsToTarget) * pace)}`;
  }
  if (form.stopMode !== 'loss' || !(form.targetLoss && form.targetLoss > 0)) return null;
  return lossTargetEta({
    current: last.ma20,
    rate: jointLossRate(points),
    target: form.targetLoss,
    remaining,
    paceMs: pace,
    capMs,
  });
}
