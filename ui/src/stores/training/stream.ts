// stream.ts — the run/log/preview half of the SSE reducer.
//
// The job stream carries four kinds of frame the store owns: samples (5.1, in
// samples.ts), the log tail, audio previews and the metric numbers behind the
// chart. This module keeps the log and preview tails plus the per-run tiles
// and epoch series; the shared chart layer moved to chartSeries.ts when the
// combined reducer passed the project's 400-line budget. Job/progress/status
// frames belong to the projection's cache entry, not here.

import type { TrainingStreamEvent } from '@/services/trainingApi';
import { byNumber } from '@/utils/sort';
import { applyChartSeries, resetSeriesGuards } from './chartSeries';
import { applySampleEvent } from './samples';
import { jobOf } from './shared';
import type {
  GetState,
  SetState,
  TrainMilestonePoint,
  TrainingPreviewRow,
  TrainStepPoint,
} from './types';

const JOB_LOG_CAP = 200;

type MetricFrame = Extract<TrainingStreamEvent, { type: 'metric' }>;

// The `vram` metric carries crop/layers exactly ONCE, before the first step, and
// `trainDitLast` does not exist yet at that point — creating it there would put a
// fabricated 0.0000 loss on the metric strip. Park them here instead and fold them
// into every later trainDitLast write.
let ditVram = { crop: 0, layers: 0 };

/** The chart slice, blanked. Every place that starts or swaps a job spreads
 *  this, and it is the only thing that may reset the replay guards.
 *
 *  Exported because the bulk Monitor page swaps jobs too (PipelineStageProgress
 *  adopts whichever stage is running). Skipping it there left the previous
 *  stage's step points — trainStepSeries is SHARED by both training kinds — in
 *  the series, so an LM run at epoch 15 drew into an axis still scaled to the
 *  DiT's 500 (2026-07-31). */
export function blankTrainSeries(): {
  trainStepSeries: TrainStepPoint[];
  trainMilestones: TrainMilestonePoint[];
  trainTargetLoss: number;
  trainMaxEpochs: number;
  /** Epochs of the run a resumed job continues from (0 = fresh). */
  trainPriorEpochs: number;
  trainStepsPerEpoch: number;
  trainPreviews: TrainingPreviewRow[];
} {
  resetSeriesGuards();
  return {
    trainStepSeries: [],
    trainMilestones: [],
    trainTargetLoss: 0,
    trainMaxEpochs: 0,
    trainPriorEpochs: 0,
    trainStepsPerEpoch: 0,
    trainPreviews: [],
  };
}

/** A new DiT run resets the one-shot crop/layers carry. */
export function resetDitVram(): void {
  ditVram = { crop: 0, layers: 0 };
}

/** The metric/log/preview state and nothing else. */
export interface StreamSlice {
  jobLog: Array<{ level: string; message: string; ts: number }>; // capped at 200
  trainLmEpochs: import('@/services/trainingApi').TrainLmEpoch[];
  trainLmLast: { loss: number; lr: number; gradNorm: number; etaMs: number } | null;
  mm3Live: import('./types').TrainingState['mm3Live'];
  yue2Live: import('./types').TrainingState['yue2Live'];
  yue2ArLive: import('./types').TrainingState['yue2ArLive'];
  yue2ArEvalSeries: Array<{ step: number; loss: number }>;
  trainEvalSeries: Array<{ step: number; loss: number; ep: number }>;
  trainLmSkippedLong: number;
  trainLmVram: import('./types').TrainingState['trainLmVram'];
  trainDitEpochs: import('@/services/trainingApi').TrainDitEpoch[];
  trainDitLast: import('./types').TrainingState['trainDitLast'];
  trainStepSeries: TrainStepPoint[];
  trainMilestones: TrainMilestonePoint[];
  trainTargetLoss: number;
  trainMaxEpochs: number;
  trainPriorEpochs: number;
  trainStepsPerEpoch: number;
  trainPreviews: TrainingPreviewRow[];
  applyStreamEvent(ev: TrainingStreamEvent): void;
}

/** Only the chart/log/preview numbers are reset here. The per-dataset status
 *  cards live with the run slice and are reset by `blankDatasetRuns`. */
export const STREAM_INITIAL: Omit<StreamSlice, 'applyStreamEvent'> = {
  jobLog: [],
  trainLmEpochs: [],
  trainLmLast: null,
  mm3Live: null,
  yue2Live: null,
  yue2ArLive: null,
  yue2ArEvalSeries: [],
  trainEvalSeries: [],
  trainLmSkippedLong: 0,
  trainLmVram: null,
  trainDitEpochs: [],
  trainDitLast: null,
  trainStepSeries: [],
  trainMilestones: [],
  trainTargetLoss: 0,
  trainMaxEpochs: 0,
  trainPriorEpochs: 0,
  trainStepsPerEpoch: 0,
  trainPreviews: [],
};

/** Reduce one stream frame into the store. */
export function reduceStreamEvent(set: SetState, get: GetState, ev: TrainingStreamEvent): void {
  switch (ev.type) {
    case 'job':
    case 'progress':
    case 'status':
      // Job frames are merged into the cache by the projection's bridge;
      // this reducer owns only the samples, log, previews and metrics.
      break;

    case 'sample': {
      // Owned by the sample slice (5.1): rows, optimistic edits, dataset cache.
      applySampleEvent(set, get, ev);
      break;
    }

    case 'log': {
      // The whole buffer is replayed on every reconnect, so an append-only
      // handler would duplicate the log each time. Identity is (ts, level, message).
      const cur = get().jobLog;
      if (cur.some((l) => l.ts === ev.ts && l.level === ev.level && l.message === ev.message))
        break;
      const log = [...cur, { level: ev.level, message: ev.message, ts: ev.ts }];
      set({ jobLog: log.length > JOB_LOG_CAP ? log.slice(log.length - JOB_LOG_CAP) : log });
      break;
    }

    case 'preview': {
      // Append-and-dedupe: the whole SSE buffer replays on every reconnect,
      // and the id (step + kind, or base + kind) is stable per render.
      const cur = get().trainPreviews;
      // A later frame for the same take carries its measured pause (pauseMs): replace, don't skip.
      const seen = cur.find((p) => p.id === ev.preview.id && p.run === ev.run);
      if (seen && (seen.pauseMs !== undefined || ev.preview.pauseMs === undefined)) break;
      const next = [...cur.filter((p) => p !== seen), { ...ev.preview, run: ev.run }];
      // Oldest first, base pinned to the front — the reference belongs at the
      // start of the strip, and it is the only row with step 0.
      next.sort((a, b) => a.step - b.step || a.kind.localeCompare(b.kind));
      set({ trainPreviews: next });
      break;
    }

    case 'metric': {
      // The shared chart layer first — the step/epoch series, the milestone
      // ticks and the MM3/YuE2 live tiles belong to every training kind.
      applyChartSeries(set, get, ev);
      // Then the kind that owns the dataset: DiT writes its own epoch series,
      // everything else writes the LM half.
      applyRunMetric(set, get, ev);
      break;
    }
  }
}

// §5.5 spells these as `ev.loss ?? 0`, but the runner deliberately OMITS
// a metric field the engine did not send (trainLmRunner optNum: "a metric
// field defaulted to 0 is indistinguishable from a real 0 in the loss
// curve"). Defaulting here re-introduces exactly that: a loss-less epoch
// frame would plot at 0.0000, drag TrainingChart's y-range and the target
// line to the floor, and read as "converged". So an epoch with no loss is
// not plotted, and the last-value tiles keep their previous value per field.
function applyRunMetric(set: SetState, get: GetState, ev: MetricFrame): void {
  // train-dit writes its own slices. Same event shape, same omit-vs-zero
  // discipline as the LM path below; only the destination differs.
  if (jobOf(get)?.kind === 'train-dit') {
    if (ev.metric === 'vram') {
      // One-shot, before the first step. Parked in `ditVram` rather than
      // written into trainDitLast — see the note at the top of this file.
      ditVram = {
        crop: typeof ev.crop === 'number' ? ev.crop : ditVram.crop,
        layers: typeof ev.layers === 'number' ? ev.layers : ditVram.layers,
      };
      return;
    }
    if (ev.metric !== 'epoch' && ev.metric !== 'step') return;
    const prevDit = get().trainDitLast;
    const crop = typeof ev.crop === 'number' ? ev.crop : (prevDit?.crop ?? ditVram.crop);
    const layers = prevDit?.layers ?? ditVram.layers;
    if (ev.metric === 'epoch' && typeof ev.epoch === 'number' && typeof ev.loss === 'number') {
      // REPLACE by epoch number, never append — the SSE buffer is replayed
      // on reconnect and the curve must be idempotent.
      const epoch = ev.epoch;
      const next = [
        ...get().trainDitEpochs.filter((e) => e.epoch !== epoch),
        {
          epoch,
          loss: ev.loss,
          lr: ev.lr ?? 0,
          gradNorm: ev.gradNorm ?? 0,
          ms: ev.ms ?? 0,
        },
      ].sort(byNumber((x) => x.epoch));
      set({
        trainDitEpochs: next,
        trainDitLast: {
          loss: ev.loss,
          ma5: ev.ma5 ?? prevDit?.ma5 ?? 0,
          lr: ev.lr ?? prevDit?.lr ?? 0,
          gradNorm: ev.gradNorm ?? prevDit?.gradNorm ?? 0,
          crop,
          layers,
          etaMs: ev.etaMs ?? prevDit?.etaMs ?? 0,
        },
      });
    } else if (
      typeof ev.loss === 'number' ||
      typeof ev.lr === 'number' ||
      typeof ev.gradNorm === 'number' ||
      typeof ev.crop === 'number'
    ) {
      set({
        trainDitLast: {
          loss: ev.loss ?? prevDit?.loss ?? 0,
          ma5: ev.ma5 ?? prevDit?.ma5 ?? 0,
          lr: ev.lr ?? prevDit?.lr ?? 0,
          gradNorm: ev.gradNorm ?? prevDit?.gradNorm ?? 0,
          crop,
          layers,
          etaMs: ev.etaMs ?? prevDit?.etaMs ?? 0,
        },
      });
    }
    return;
  }

  const prev = get().trainLmLast;
  if (ev.metric === 'epoch' && typeof ev.epoch === 'number' && typeof ev.loss === 'number') {
    // REPLACE by epoch number, never append — the SSE buffer is replayed
    // on reconnect and the curve must be idempotent (same rule as
    // samplesById).
    const epoch = ev.epoch;
    const next = [
      ...get().trainLmEpochs.filter((e) => e.epoch !== epoch),
      {
        epoch,
        loss: ev.loss,
        lr: ev.lr ?? 0,
        gradNorm: ev.gradNorm ?? 0,
        ms: ev.ms ?? 0,
      },
    ].sort(byNumber((x) => x.epoch));
    set({
      trainLmEpochs: next,
      trainLmLast: {
        loss: ev.loss,
        lr: ev.lr ?? prev?.lr ?? 0,
        gradNorm: ev.gradNorm ?? prev?.gradNorm ?? 0,
        etaMs: ev.etaMs ?? prev?.etaMs ?? 0,
      },
    });
  } else if (ev.metric === 'epoch' || ev.metric === 'step') {
    if (
      typeof ev.loss === 'number' ||
      typeof ev.lr === 'number' ||
      typeof ev.gradNorm === 'number'
    ) {
      set({
        trainLmLast: {
          loss: ev.loss ?? prev?.loss ?? 0,
          lr: ev.lr ?? prev?.lr ?? 0,
          gradNorm: ev.gradNorm ?? prev?.gradNorm ?? 0,
          etaMs: ev.etaMs ?? prev?.etaMs ?? 0,
        },
      });
    }
  } else if (ev.metric === 'data' && typeof ev.skippedLong === 'number') {
    set({ trainLmSkippedLong: ev.skippedLong });
  } else if (ev.metric === 'vram') {
    // 4B plan §1.3: the per-size VRAM hint is driven by this one event.
    // Fires once, before the first step. `mode`/`baseMb`/`ckptMb`/
    // `segPeakMb` only exist for low-VRAM runs, so they default to 0/''.
    set({
      trainLmVram: {
        mode: typeof ev.mode === 'string' ? ev.mode : '',
        maxLen: ev.maxLen ?? 0,
        estMb: ev.estMb ?? 0,
        freeMb: ev.freeMb ?? 0,
        baseMb: ev.baseMb ?? 0,
        ckptMb: ev.ckptMb ?? 0,
        segPeakMb: ev.segPeakMb ?? 0,
      },
    });
  }
  // 'milestone' carries its own log line — nothing to store.
}
