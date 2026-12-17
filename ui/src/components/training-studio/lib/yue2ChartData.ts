import type { TrainingMetricEvent } from '@/services/trainingApi';
import { byNumber } from '@/utils/sort';

export interface Yue2Point {
  step: number;
  ep: number;
  loss?: number;
  arCe?: number;
  cursorCe?: number;
  arKl?: number;
  narMse?: number;
  narRecon?: number;
  narDrift?: number;
  frozen?: boolean;
  gradNorm?: number;
  lr?: number;
  stepMs?: number;
  elapsedMs?: number;
  ma5?: number;
  ma20?: number;
}

/** Same partial trailing mean as the chart; the best is placed at its window centre. */
export function chartMeans(values: number[], window: number): number[] {
  let sum = 0;
  return values.map((v, i) => {
    sum += v;
    if (i >= window) sum -= values[i - window];
    return sum / Math.min(i + 1, window);
  });
}

export function smoothBest(
  points: Array<{ ep: number; loss: number }>,
  window: number,
  minCentre = -Infinity,
): number | undefined {
  if (points.length < window) return undefined;
  const means = chartMeans(
    points.map((p) => p.loss),
    window,
  );
  let best: number | undefined;
  for (let i = window - 1; i < means.length; i++) {
    if (points[i - Math.floor(window / 2)].ep < minCentre) continue;
    if (best === undefined || means[i] < means[best]) best = i;
  }
  return best === undefined ? undefined : points[best - Math.floor(window / 2)].ep;
}

/** The planner's best step: its lowest held-out gate reading (planner CE). */
export function yue2ArBestStep(
  readings: ReadonlyArray<{ ep: number; loss: number }>,
): number | undefined {
  return readings.reduce<{ ep: number; loss: number } | undefined>(
    (best, r) => (!best || r.loss < best.loss ? r : best),
    undefined,
  )?.ep;
}

export function yue2NarBestStep(
  history: readonly Yue2Point[],
  frozen?: number,
): number | undefined {
  const firstFrozen = history.findIndex((p) => p.frozen);
  const minStep =
    frozen ?? (firstFrozen < 0 ? undefined : history[Math.max(0, firstFrozen - 1)].step);
  const values = history
    .filter((p) => Number.isFinite(p.narMse))
    .map((p) => ({ ep: p.step, loss: p.narMse! }));
  const window = Math.min(51, Math.max(5, Math.round(values.length / 25)));
  return smoothBest(values, window, minStep);
}

/** Merge sparse checkpoint meters and replayed steps without inventing history. */
export function reduceYue2Metric(
  previous: Yue2Point[],
  item: TrainingMetricEvent,
  cap = 2000,
): Yue2Point[] {
  if (item.metric !== 'step' || !Number.isFinite(item.step)) return previous;
  const step = item.step!;
  const append = !previous.length || step > previous[previous.length - 1].step;
  const point: Yue2Point = {
    ...(!append ? previous.find((p) => p.step === step) : undefined),
    step,
    ep: step,
  };
  for (const key of [
    'loss',
    'arCe',
    'cursorCe',
    'arKl',
    'narMse',
    'narRecon',
    'narDrift',
    'gradNorm',
    'lr',
    'stepMs',
  ] as const) {
    const v = item[key];
    if (typeof v === 'number' && Number.isFinite(v)) point[key] = v;
  }
  if (Number.isFinite(item.trainMs)) point.elapsedMs = item.trainMs;
  if (item.plannerFrozen || point.frozen) {
    point.frozen = true;
    delete point.loss;
    delete point.arCe;
    delete point.cursorCe;
    delete point.arKl;
  }
  const merged = append
    ? [...previous, point]
    : [...previous.filter((p) => p.step !== step), point].sort(byNumber((x) => x.step));
  const next = merged.slice(-cap);
  const changed = append ? next.length - 1 : next.findIndex((p) => p.step === step);
  const updateMean = (i: number) => {
    const p = next[i];
    const q = { ...p };
    delete q.ma5;
    delete q.ma20;
    if (p.loss !== undefined) {
      const values = next
        .slice(Math.max(0, i - 19), i + 1)
        .map((p) => p.loss)
        .filter((v): v is number => v !== undefined);
      q.ma5 = values.slice(-5).reduce((a, b) => a + b, 0) / Math.min(5, values.length);
      if (values.length === 20) q.ma20 = values.reduce((a, b) => a + b, 0) / 20;
    }
    next[i] = q;
  };
  // A sparse update only affects its own average and the next 19. Evicting
  // the oldest point also changes the partial windows at the start.
  const prefix = merged.length > cap ? Math.min(19, next.length) : 0;
  for (let i = 0; i < prefix; i++) updateMean(i);
  if (changed >= 0) {
    for (let i = Math.max(prefix, changed); i < Math.min(next.length, changed + 20); i++)
      updateMean(i);
  }
  return next;
}

export function klReading(
  values: number[],
  mode: 'mean' | 'trend',
  window = 20,
  partial = false,
): number | undefined {
  const n = mode === 'trend' ? 30 : Math.max(1, Math.floor(window));
  if (values.length < n && !(partial && values.length >= 5)) return undefined;
  const v = values.slice(-n),
    mean = v.reduce((a, b) => a + b, 0) / v.length;
  // The engine uses the partial mean until the full trend window is available.
  if (mode === 'mean' || v.length < n) return mean;
  const xm = (n - 1) / 2;
  let xy = 0,
    xx = 0;
  v.forEach((y, i) => {
    xy += (i - xm) * (y - mean);
    xx += (i - xm) ** 2;
  });
  return mean + (xy / xx) * xm;
}
