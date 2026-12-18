import type { TFunction } from 'i18next';
import type { TrainStepPoint } from '@/stores/trainingStore';
import { chartMeans } from '@/components/training-studio/lib/yue2ChartData';
import { MAX_DOTS, MA_WINDOW } from '@/components/training-studio/lib/chartPrimitives';
import { CHART_COLORS } from '@/components/training-studio/lib/chartColors';

/** Structural shape of TrainLmEpoch / TrainDitEpoch — the two are identical.
 *  `ms` is the epoch's wall time when the caller has it (both live and persisted
 *  epoch records carry it); it feeds the tooltip's elapsed readout. */
export interface ChartEpochPoint {
  epoch: number;
  loss: number;
  ms?: number;
  lr?: number;
  gradNorm?: number;
}

export interface ChartMilestone {
  epoch: number;
  loss: number;
  path: string;
  /** The loss is a decoder-only step's (planner frozen), not the composite. */
  decoderOnly?: boolean;
}

/** What a step point may carry beyond the store's own shape: the 20-step stop
 *  mean (computed by the AITK card) and the AR KL term of a joint run. */
export type ChartStepPoint = TrainStepPoint & {
  ma20?: number;
  arKl?: number;
  klStop?: number;
  narMse?: number;
  narRecon?: number;
  arCe?: number;
  cursorCe?: number;
  narDrift?: number;
};

export interface ChartConfig {
  series: string[];
  labels?: Record<string, string>;
  tooltips?: Record<string, string>;
  defaults?: string[];
  more?: string[];
  markers?: Array<{ step: number; label: string }>;
  smoothEval?: boolean;
  xMax?: number;
}

/** One plotted quantity: its own scale, its own axis column, its own legend
 *  entry. `trend` is drawn solid over the faint `raw`. */
export interface Metric {
  key: string;
  label: string;
  /** Raw samples, faint. Empty when the metric only has a trend (epoch MA5). */
  raw: Array<{ x: number; v: number }>;
  /** The line to read. Supplied by the trainer where it has one (ma5), else a
   *  trailing mean over `raw`. */
  trend: Array<{ x: number; v: number }>;
  colour: string;
  trendColour: string;
  /** Held-out evals are six points, not a band — they need their samples marked. */
  dots?: boolean;
  dashed?: boolean;
  /** Hidden until the user asks for it in the legend. */
  offByDefault?: boolean;
  /** Draw on another metric's scale (and skip an axis of its own). */
  axis?: string;
}

interface BuildArgs {
  epochPts: ChartEpochPoint[];
  stepPts: ChartStepPoint[];
  evalPts: Array<{ ep: number; loss: number }>;
  config?: ChartConfig;
  klStopLabel?: string;
  t: TFunction;
}

export function buildChartMetrics({
  epochPts,
  stepPts,
  evalPts,
  config,
  klStopLabel,
  t,
}: BuildArgs): Metric[] {
  const out: Metric[] = [];
  const epochLosses = epochPts.map((e) => e.loss);

  /** A per-step numeric field, when enough steps carry it to be a line. */
  const fromSteps = (
    key: string,
    label: string,
    pick: (s: ChartStepPoint) => number | undefined,
    colour: string,
    trendColour: string,
    offByDefault?: boolean,
    trendOverride?: (s: ChartStepPoint) => number | undefined,
  ): void => {
    const raw: Array<{ x: number; v: number }> = [];
    for (const s of stepPts) {
      const v = pick(s);
      if (typeof v === 'number' && Number.isFinite(v)) raw.push({ x: s.ep, v });
    }
    if (raw.length < (config ? 1 : 2)) return;
    // The trainer's own running mean where it publishes one — it is computed
    // over every step, not over the thinned series the chart holds.
    let trend: Array<{ x: number; v: number }> = [];
    if (trendOverride) {
      for (const s of stepPts) {
        const v = trendOverride(s);
        if (typeof v === 'number' && Number.isFinite(v)) trend.push({ x: s.ep, v });
      }
    }
    if (trend.length < 2) {
      const w = Math.min(51, Math.max(MA_WINDOW, Math.round(raw.length / 25)));
      const ma = chartMeans(
        raw.map((p) => p.v),
        w,
      );
      trend = raw.map((p, i) => ({ x: p.x, v: ma[i] }));
    }
    out.push({
      key,
      label,
      raw,
      trend,
      colour,
      trendColour,
      offByDefault,
      dots: !!config && (raw.length === 1 || key === 'narRecon' || key === 'narDrift'),
    });
  };

  fromSteps(
    'loss',
    t('trainingStudio.chart.mLoss', 'loss'),
    (s) => s.loss,
    CHART_COLORS.loss.raw,
    CHART_COLORS.loss.trend,
    false,
    (s) => s.ma5,
  );
  if (config) {
    fromSteps(
      'arCe',
      t('trainingStudio.split.arCe', 'AR CE'),
      (s) => s.arCe,
      CHART_COLORS.arCe.raw,
      CHART_COLORS.arCe.trend,
    );
    fromSteps(
      'cursorCe',
      t('trainingStudio.split.cursorCe', 'Cursor CE'),
      (s) => s.cursorCe,
      CHART_COLORS.cursorCe.raw,
      CHART_COLORS.cursorCe.trend,
      true,
    );
    fromSteps(
      'narDrift',
      t('trainingStudio.split.drift', 'Drift'),
      (s) => s.narDrift,
      CHART_COLORS.narDrift.raw,
      CHART_COLORS.narDrift.trend,
      true,
    );
  }
  fromSteps(
    'arKl',
    t('trainingStudio.chart.mArKl', 'ar_kl'),
    (s) => s.arKl,
    CHART_COLORS.arKl.raw,
    CHART_COLORS.arKl.trend,
  );
  // The decoder's own loss: the one series that continues after the YuE2
  // planner freezes, when the composite loss above stops.
  fromSteps(
    'narMse',
    t('trainingStudio.chart.mNarMse', 'decoder loss'),
    (s) => s.narMse,
    CHART_COLORS.narMse.raw,
    CHART_COLORS.narMse.trend,
    true,
  );
  // One reading per checkpoint: how well the decoder reproduces the album's
  // own latents. Falls and flattens; the decoder stop reads its knee.
  fromSteps(
    'narRecon',
    t('trainingStudio.chart.mNarRecon', 'decoder recon'),
    (s) => s.narRecon,
    CHART_COLORS.narRecon.raw,
    CHART_COLORS.narRecon.trend,
  );
  fromSteps(
    'lr',
    t('trainingStudio.chart.mLr', 'learning rate'),
    (s) => s.lr,
    CHART_COLORS.lr.raw,
    CHART_COLORS.lr.trend,
  );
  fromSteps(
    'grad',
    t('trainingStudio.chart.mGrad', 'grad norm'),
    (s) => s.gradNorm,
    CHART_COLORS.grad.raw,
    CHART_COLORS.grad.trend,
    true,
  );
  fromSteps(
    'stepMs',
    t('trainingStudio.chart.mStepMs', 's / step'),
    (s) => (typeof s.stepMs === 'number' ? s.stepMs / 1000 : undefined),
    CHART_COLORS.stepMs.raw,
    CHART_COLORS.stepMs.trend,
    true,
  );
  // The 20-step mean the auto-stop compares to target — a trend with no raw
  // layer of its own, since it summarises the loss already drawn.
  {
    const stop = stepPts
      .filter((s) => typeof s.ma20 === 'number' && Number.isFinite(s.ma20))
      .map((s) => ({ x: s.ep, v: s.ma20 as number }));
    if (stop.length >= 2) {
      out.push({
        key: 'stopMean',
        label: t('trainingStudio.chart.mStopMean', '20-step stop mean'),
        raw: [],
        trend: stop,
        colour: CHART_COLORS.stopMean.raw,
        trendColour: CHART_COLORS.stopMean.trend,
        dashed: true,
      });
    }
  }

  // The KL stop reading, on the ar_kl axis so it and the target line are
  // comparable by height with the raw KL.
  {
    const stop = stepPts
      .filter((s) => typeof s.klStop === 'number' && Number.isFinite(s.klStop))
      .map((s) => ({ x: s.ep, v: s.klStop as number }));
    if (stop.length >= (config ? 1 : 2) && out.some((m) => m.key === 'arKl')) {
      out.push({
        key: 'klStop',
        label: klStopLabel ?? t('trainingStudio.chart.mKlStop', 'KL stop reading'),
        raw: config && stop.length === 1 ? stop : [],
        trend: stop,
        dots: !!config && stop.length === 1,
        colour: CHART_COLORS.klStop.raw,
        trendColour: CHART_COLORS.klStop.trend,
        dashed: true,
        axis: 'arKl',
      });
    }
  }

  if (epochPts.length >= 2) {
    const raw = epochPts.map((e) => ({ x: e.epoch, v: e.loss }));
    const ma = chartMeans(epochLosses, MA_WINDOW);
    out.push({
      key: 'epochLoss',
      label: t('trainingStudio.chart.mEpochLoss', 'epoch loss'),
      raw,
      trend: epochPts.map((e, i) => ({ x: e.epoch, v: ma[i] })),
      colour: CHART_COLORS.epochLoss.raw,
      trendColour: CHART_COLORS.epochLoss.trend,
      dots: epochPts.length <= MAX_DOTS,
    });
  }

  if (evalPts.length >= 1) {
    const raw = evalPts.map((e) => ({ x: e.ep, v: e.loss }));
    const trend = config?.smoothEval
      ? chartMeans(
          raw.map((p) => p.v),
          5,
        ).map((v, i) => ({ x: raw[i].x, v }))
      : raw;
    out.push({
      key: 'eval',
      label: t('trainingStudio.chart.mEval', 'held-out'),
      raw,
      trend,
      colour: CHART_COLORS.eval.raw,
      trendColour: CHART_COLORS.eval.trend,
      dots: true,
    });
  }
  return config
    ? out
        .filter((m) => config.series.includes(m.key))
        .map((m) => ({
          ...m,
          label: config.labels?.[m.key] ?? m.label,
          offByDefault: config.defaults ? !config.defaults.includes(m.key) : m.offByDefault,
        }))
    : out;
}
