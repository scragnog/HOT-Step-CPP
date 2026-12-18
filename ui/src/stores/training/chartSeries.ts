// chartSeries.ts — the chart half of the metric reducer.
//
// The chart layer is SHARED by both training kinds: only one job can own a
// dataset, so one set of series is enough and neither kind needs its own copy.
// It sits apart from stream.ts because the replay guards below are module state
// and the two dozen metric fields that read them pushed that file past the
// project's 400-line budget.
//
// Every write here is idempotent — the SSE buffer is replayed on every
// reconnect. `blankTrainSeries()` is the only thing outside this module that
// may reset the guards; the bulk Monitor page swaps jobs through it too.

import type { TrainingStreamEvent } from '@/services/trainingApi';
import { jobOf } from './shared';
import type { GetState, SetState, TrainMilestonePoint, TrainStepPoint } from './types';

type MetricFrame = Extract<TrainingStreamEvent, { type: 'metric' }>;

/** Points kept for the chart's per-step layer. A 500-song LM run emits ~25 000
 *  `metric:'step'` frames, so the series is decimated rather than truncated. */
const TRAIN_STEP_CAP = 2000;

// The per-step series is decimated, so "do I already have this step?" cannot be
// answered by scanning it — a replayed frame that was thinned away would be
// re-inserted, out of order and double-counted. Steps are monotonic within a
// run, so the high-water mark is the idempotency key instead.
let lastStepSeen = -1;
/** Server timestamp of the first metric frame of the current job; the
 *  tooltip's "elapsed" is measured from it. Reset with lastStepSeen. */
let runStartTs = 0;

/** The chart slice is blanked — the only thing that may reset the guards. */
export function resetSeriesGuards(): void {
  lastStepSeen = -1;
  runStartTs = 0;
}

/**
 * Append one step point, halving the series once it outgrows the cap by
 * dropping every other retained point. The curve then keeps spanning the whole
 * run and simply gets coarser — a trailing window would throw away the shape of
 * everything before it, which is the part of a loss curve people read.
 */
function appendStepPoint(prev: TrainStepPoint[], point: TrainStepPoint): TrainStepPoint[] {
  const next = [...prev, point];
  if (next.length <= TRAIN_STEP_CAP) return next;
  const thinned = next.filter((_, i) => i % 2 === 0);
  // The newest point must survive the thin or the line stops tracking "now".
  if (thinned[thinned.length - 1]?.step !== point.step) thinned.push(point);
  return thinned;
}

/** Reduce one `metric` frame into the shared chart series. */
export function applyChartSeries(set: SetState, get: GetState, ev: MetricFrame): void {
  // ── Chart series, shared by both training kinds ────────────────────
  // Only one job can own a dataset, so a single set of series is enough
  // and neither kind needs its own copy. Everything below is idempotent:
  // the SSE buffer is replayed on every reconnect.
  const chartKind = jobOf(get)?.kind;
  // mm3-train-lm emits the SAME step/milestone metrics (the binary speaks
  // train-lm's JSONL vocabulary), so it draws on the same chart with no
  // other change.
  // yue2-nar-train has no JSONL of its own — its relay parses the
  // trainer's stderr into these same step/milestone/data metrics
  // (services/training/yue2TrainRunner.ts), so it draws on the same
  // chart with no other change either.
  // yue2-ar-train's relay parses a different log line into the same
  // vocabulary (services/training/yue2ArTrainRunner.ts), so it too draws
  // on the shared chart.
  if (
    chartKind === 'train-lm' ||
    chartKind === 'train-dit' ||
    chartKind === 'sa3-train' ||
    chartKind === 'heartmula-train' ||
    chartKind === 'flash-train' ||
    chartKind === 'mm3-train-lm' ||
    chartKind === 'yue2-nar-train' ||
    chartKind === 'yue2-ar-train'
  ) {
    if (ev.metric === 'data' && typeof ev.stepsPerEpoch === 'number' && ev.stepsPerEpoch > 0) {
      set({ trainStepsPerEpoch: ev.stepsPerEpoch });
    }
    // MM3 needs no x-axis special case any more: it trains in shuffled
    // passes, so it publishes a real stepsPerEpoch and real epoch events,
    // and the generic handling above puts the step layer and the epoch
    // line on one fractional-epoch axis exactly as ACE does. What remains
    // here is MM3-only DATA — the live tiles and the held-out series.
    if (chartKind === 'mm3-train-lm') {
      const total = typeof ev.totalSteps === 'number' ? ev.totalSteps : 0;
      if (ev.metric === 'eval' && typeof ev.loss === 'number' && typeof ev.step === 'number') {
        const perEpoch = get().trainStepsPerEpoch;
        const ep = perEpoch > 0 ? ev.step / perEpoch : ev.step;
        // Replace by step, never append: the SSE buffer replays on
        // reconnect and the curve has to be idempotent.
        const next = [
          ...get().trainEvalSeries.filter((e) => e.step !== ev.step),
          { step: ev.step, loss: ev.loss, ep },
        ].sort((x, y) => x.step - y.step);
        set({ trainEvalSeries: next });
      }
      const prev = get().mm3Live;
      const base = {
        step: prev?.step ?? 0,
        totalSteps: prev?.totalSteps ?? 0,
        loss: prev?.loss ?? 0,
        lr: prev?.lr ?? 0,
        gradNorm: prev?.gradNorm ?? 0,
        stepMs: prev?.stepMs ?? 0,
        usedMb: prev?.usedMb ?? 0,
        totalMb: prev?.totalMb ?? 0,
      };
      if (ev.metric === 'step') {
        set({
          mm3Live: {
            ...base,
            step: typeof ev.step === 'number' ? ev.step : base.step,
            totalSteps: total || base.totalSteps,
            loss: typeof ev.loss === 'number' ? ev.loss : base.loss,
            lr: typeof ev.lr === 'number' ? ev.lr : base.lr,
            gradNorm: typeof ev.gradNorm === 'number' ? ev.gradNorm : base.gradNorm,
            stepMs: typeof ev.stepMs === 'number' ? ev.stepMs : base.stepMs,
          },
        });
      }
      if (ev.metric === 'vram' && typeof ev.usedMb === 'number') {
        set({
          mm3Live: {
            ...base,
            usedMb: ev.usedMb,
            totalMb: typeof ev.totalMb === 'number' ? ev.totalMb : base.totalMb,
          },
        });
      }
    }
    // Flash reports its held-out cross-entropy as `eval`, like MM3: the same
    // replace-by-step series.
    if (
      chartKind === 'flash-train' &&
      ev.metric === 'eval' &&
      typeof ev.loss === 'number' &&
      typeof ev.step === 'number'
    ) {
      set({
        trainEvalSeries: [
          ...get().trainEvalSeries.filter((e) => e.step !== ev.step),
          { step: ev.step, loss: ev.loss, ep: ev.step },
        ].sort((x, y) => x.step - y.step),
      });
    }
    // YuE2's live tiles. Unlike MM3 there is no separate `vram` frame:
    // the trainer prints used/total VRAM on the step line itself, so the
    // whole slice is written from one event.
    if (chartKind === 'yue2-nar-train' && ev.metric === 'step') {
      const prev = get().yue2Live;
      set({
        yue2Live: {
          step: typeof ev.step === 'number' ? ev.step : (prev?.step ?? 0),
          totalSteps:
            (typeof ev.totalSteps === 'number' ? ev.totalSteps : 0) || (prev?.totalSteps ?? 0),
          loss: typeof ev.loss === 'number' ? ev.loss : (prev?.loss ?? 0),
          runMean: typeof ev.ma5 === 'number' ? ev.ma5 : (prev?.runMean ?? 0),
          lr: typeof ev.lr === 'number' ? ev.lr : (prev?.lr ?? 0),
          gradNorm: typeof ev.gradNorm === 'number' ? ev.gradNorm : (prev?.gradNorm ?? 0),
          stepMs: typeof ev.stepMs === 'number' ? ev.stepMs : (prev?.stepMs ?? 0),
          usedMb: typeof ev.usedMb === 'number' ? ev.usedMb : (prev?.usedMb ?? 0),
          totalMb: typeof ev.totalMb === 'number' ? ev.totalMb : (prev?.totalMb ?? 0),
        },
      });
    }
    // The AR half's tiles. Same one-event-writes-everything shape as the
    // NAR's, with the song's token length riding on `maxLen` (the relay
    // reuses the existing sequence-length field rather than inventing a
    // YuE2-only name) and one extra source: the minted_val eval.
    if (chartKind === 'yue2-ar-train') {
      const prev = get().yue2ArLive;
      if (ev.metric === 'step') {
        set({
          yue2ArLive: {
            step: typeof ev.step === 'number' ? ev.step : (prev?.step ?? 0),
            totalSteps:
              (typeof ev.totalSteps === 'number' ? ev.totalSteps : 0) || (prev?.totalSteps ?? 0),
            loss: typeof ev.loss === 'number' ? ev.loss : (prev?.loss ?? 0),
            runMean: typeof ev.ma5 === 'number' ? ev.ma5 : (prev?.runMean ?? 0),
            lr: typeof ev.lr === 'number' ? ev.lr : (prev?.lr ?? 0),
            gradNorm: typeof ev.gradNorm === 'number' ? ev.gradNorm : (prev?.gradNorm ?? 0),
            stepMs: typeof ev.stepMs === 'number' ? ev.stepMs : (prev?.stepMs ?? 0),
            seqLen: typeof ev.maxLen === 'number' ? ev.maxLen : (prev?.seqLen ?? 0),
            usedMb: typeof ev.usedMb === 'number' ? ev.usedMb : (prev?.usedMb ?? 0),
            totalMb: typeof ev.totalMb === 'number' ? ev.totalMb : (prev?.totalMb ?? 0),
            mintedVal: prev?.mintedVal ?? null,
          },
        });
      }
      // The AR trainer's ONLY eval metric is minted_val — the artist
      // hold-out is logged as text — so this series needs no
      // disambiguation. Its own field rather than trainEvalSeries because
      // that one is in the fractional-epoch x domain and an AR run has no
      // epoch notion at all: it counts songs, and x here is the step.
      // Replaced by step rather than appended: the SSE buffer replays on
      // reconnect and the curve has to be idempotent.
      if (ev.metric === 'eval' && typeof ev.loss === 'number' && typeof ev.step === 'number') {
        const next = [
          ...get().yue2ArEvalSeries.filter((e) => e.step !== ev.step),
          { step: ev.step, loss: ev.loss },
        ].sort((x, y) => x.step - y.step);
        set({
          yue2ArEvalSeries: next,
          ...(prev ? { yue2ArLive: { ...prev, mintedVal: ev.loss } } : {}),
        });
      }
    }
    if (
      (ev.metric === 'epoch' || ev.metric === 'step') &&
      typeof ev.epochs === 'number' &&
      ev.epochs > 0 &&
      ev.epochs !== get().trainMaxEpochs
    ) {
      set({ trainMaxEpochs: ev.epochs });
    }
    if (
      ev.metric === 'epoch' &&
      typeof ev.priorEpochs === 'number' &&
      ev.priorEpochs !== get().trainPriorEpochs
    ) {
      set({ trainPriorEpochs: ev.priorEpochs });
    }
    // Elapsed time is measured from the first metric frame the job emits
    // (the vram/data frames arrive before step 1), on the SERVER clock, so
    // it survives reconnects and replays unchanged.
    if (typeof ev.ts === 'number' && ev.ts > 0 && runStartTs === 0) runStartTs = ev.ts;
    if (
      ev.metric === 'step' &&
      typeof ev.step === 'number' &&
      typeof ev.loss === 'number' &&
      ev.step > lastStepSeen
    ) {
      lastStepSeen = ev.step;
      const perEpoch = get().trainStepsPerEpoch;
      // Without stepsPerEpoch the integer epoch is the best x available;
      // the layer then draws as short flat runs rather than a smooth line.
      //
      // And with NEITHER — the YuE2 trainers publish no stepsPerEpoch and
      // no per-step epoch, because they sample clips at random and have
      // no epoch to report — the step number itself is the axis. Falling
      // back to 0 put every point at x=0, which is a vertical line hard
      // against the left edge: the chart drew correct y-bounds and no
      // visible curve. Safe because a run with no epoch stream has no
      // epoch layer to share the domain with.
      const epPos = perEpoch > 0 ? ev.step / perEpoch : (ev.epoch ?? ev.step);
      const stepMs =
        typeof ev.stepMs === 'number' ? ev.stepMs : typeof ev.ms === 'number' ? ev.ms : undefined;
      set({
        trainStepSeries: appendStepPoint(get().trainStepSeries, {
          step: ev.step,
          loss: ev.loss,
          ep: epPos,
          ...(typeof ev.lr === 'number' ? { lr: ev.lr } : {}),
          ...(typeof ev.gradNorm === 'number' ? { gradNorm: ev.gradNorm } : {}),
          ...(stepMs !== undefined ? { stepMs } : {}),
          ...(typeof ev.ma5 === 'number' ? { ma5: ev.ma5 } : {}),
          ...(typeof ev.arKl === 'number' ? { arKl: ev.arKl } : {}),
          ...(runStartTs > 0 && typeof ev.ts === 'number'
            ? { elapsedMs: Math.max(0, ev.ts - runStartTs) }
            : {}),
        }),
      });
    }
    // The stopping line of a target-loss run, announced once at the top
    // of it. Set from the EVENT rather than from the form so a run
    // adopted after a page reload still draws its target.
    if (ev.metric === 'target' && typeof ev.loss === 'number' && ev.loss > 0) {
      if (get().trainTargetLoss !== ev.loss) set({ trainTargetLoss: ev.loss });
    }
    if (ev.metric === 'milestone') {
      const path = typeof ev.path === 'string' ? ev.path : '';
      const known: TrainMilestonePoint[] = get().trainMilestones;
      if (path && !known.some((m) => m.path === path)) {
        set({
          trainMilestones: [
            ...known,
            { epoch: ev.epoch ?? ev.step ?? 0, loss: ev.loss ?? 0, path },
          ],
        });
      }
    }
  }
}
