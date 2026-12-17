// trainingStore.ts — Zustand store for the Training Studio (Dataset phase)
//
// Disk is the source of truth for sample data; this store mirrors what the
// server reports. `samplesById` is the authoritative row map — SSE `sample`
// events REPLACE entries by sampleId (never append), so an EventSource
// reconnect that replays the whole buffer is idempotent.

import { create } from 'zustand';
import * as trainingApi from '@/services/trainingApi';
import type { Yue2PreparationPayload } from '@/services/trainingPreparationApi';
import { queryClient } from '@/queries/client';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { cancelWorkerReads, trainingQueries as tq } from '@/queries/training-data/queries';
import { TRAINING_RECIPE_VERSION } from '../../../server/src/contracts/trainingRecipes';
import { computeTrainingEta, type TrainingEta } from '@/utils/training/trainingEta';
import type {
  PatchSampleInput,
  TrainingJobKind,
  TrainingSample,
  TrainDitEpoch,
  TrainLmEpoch,
} from '@/services/trainingApi';
import { createDatasetSlice } from './training/datasets';
import { createSampleSlice } from './training/samples';
import {
  blankTrainSeries,
  reduceStreamEvent,
  resetDitVram,
  STREAM_INITIAL,
} from './training/stream';
import { errMessage, isCurrent, jobOf } from './training/shared';
import { YUE2_ALL_STAGES, YUE2_STAGES } from './training/types';
import type { TrainingState } from './training/types';
import { refreshAfterJob, runPreparation, startJob, workerCommand } from './training/runtime';

export type {
  TrainMilestonePoint,
  TrainingPhase,
  TrainingPreviewRow,
  TrainStepPoint,
  Yue2StageKey,
  Yue2StageSet,
} from './training/types';
export type { EditableField } from './training/shared';
export { YUE2_ALL_STAGES, YUE2_STAGES, blankTrainSeries };

export const useTrainingStore = create<TrainingState>((set, get) => ({
  // The slice modules behind the barrel. Every export name
  // and action is unchanged, so the store's importers did not move.
  ...createDatasetSlice(set, get),
  ...createSampleSlice(set, get),
  ...STREAM_INITIAL,
  applyStreamEvent: (ev) => reduceStreamEvent(set, get, ev),


  activeJobId: null,
  yue2BatchDraft: null,
  yue2BatchFollow: true,
  trainingWorker: trainingApi.getTrainingWorker(),
  yue2RunAllActive: false,
  yue2RunAllStage: null,

  refineLadderRun: '',
  setRefineLadderRun: (refineLadderRun) => set({ refineLadderRun }),
  refineNarJob: null,
  setRefineNarJob: (refineNarJob) => set({ refineNarJob }),

  startLabel: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startLabel(id, opts, t));
  },
  startGenius: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startGenius(id, opts, t));
  },
  startNormaliseLyrics: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startNormaliseLyrics(id, opts, t));
  },
  startCaption: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startCaption(id, opts, t));
  },
  startYue2Caption: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Caption(id, opts, t));
  },
  startBuild: async (outputPath) => {
    await startJob(set, get, (id, t) => trainingApi.startBuild(id, outputPath, t));
  },

  startPreprocess: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startPreprocess(id, opts, t));
  },

  deletePreprocessVariant: async (variantKey) => {
    const { trainingWorker: worker, selectedDatasetId: id } = get();
    if (!id) return;
    try {
      await writeAndInvalidate(
        queryClient,
        () => trainingApi.deletePreprocessVariant(id, variantKey, { worker }),
        keysPlan(tq.preprocessStatus(worker, id).queryKey),
      );
      if (!isCurrent(get, worker, id)) return;
      set({ error: null });
    } catch (err) {
      if (isCurrent(get, worker, id)) set({ error: errMessage(err) });
    }
  },

  startSa3Train: async (opts) => {
    await startJob(
      set,
      get,
      (id, target) => trainingApi.startSa3Training(id, opts, target),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: 0,
      }),
    );
  },

  startFlashPrepare: async (opts) => {
    await startJob(set, get, (id, target) => trainingApi.startFlashPrepare(id, opts, target));
  },

  startFlashTrain: async (opts) => {
    await startJob(
      set,
      get,
      (id, target) => trainingApi.startFlashTraining(id, opts, target),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: 0,
      }),
    );
  },

  startHeartmulaPrepare: async (opts) => {
    await startJob(set, get, (id, target) => trainingApi.startHeartmulaPrepare(id, opts, target));
  },

  startHeartmulaTrain: async (opts) => {
    await startJob(
      set,
      get,
      (id, target) => trainingApi.startHeartmulaTraining(id, opts, target),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: 0,
      }),
    );
  },

  requestHeartmulaCheckpoint: async (run) => {
    const { trainingWorker: worker, selectedDatasetId: id } = get();
    if (!id) return;
    try {
      await trainingApi.requestHeartmulaCheckpoint(id, { run }, { worker });
    } catch (err) {
      if (isCurrent(get, worker, id)) set({ error: errMessage(err) });
    }
  },

  startMm3Codes: async (opts?: trainingApi.Mm3CodesRequest) => {
    await startJob(set, get, (id, t) => trainingApi.startMm3Codes(id, opts ?? {}, t));
  },

  // MM3 reports STEPS, not epochs, so the epoch series stays empty and the
  // chart draws the step layer alone. blankTrainSeries() clears whatever a
  // previous ACE run left behind. The target line is drawn immediately rather
  // than waiting for the engine's own announcement, which arrives a model
  // load later.
  startMm3TrainLm: async (opts) => {
    await startJob(
      set,
      get,
      (id, t) => trainingApi.startMm3TrainLm(id, opts, t),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: opts.stopMode === 'loss' ? (opts.targetLoss ?? 0) : 0,
      }),
    );
  },

  // The chart starts empty and refills from the resumed run's own step events,
  // which carry on from where it left off — so the curve picks up at step N
  // rather than redrawing the whole history.
  resumeMm3TrainLm: async (opts) => {
    await startJob(
      set,
      get,
      (id, t) => trainingApi.resumeMm3TrainLm(id, opts, t),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: opts.stopMode === 'loss' ? (opts.targetLoss ?? 0) : 0,
      }),
    );
  },

  startYue2Preprocess: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Preprocess(id, opts ?? {}, t));
  },

  // Steps, not epochs — same as MM3 — so the epoch series stays empty and the
  // chart draws the step layer alone. There is no target-loss mode in the YuE2
  // trainer, so no target line is seeded.
  startYue2Train: async (opts) => {
    await startJob(
      set,
      get,
      (id, t) => trainingApi.startYue2Train(id, opts, t),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: 0,
        yue2Live: null,
      }),
    );
  },

  startYue2Tokenize: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Tokenize(id, opts ?? {}, t));
  },
  startYue2Sheet: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Sheet(id, opts ?? {}, t));
  },
  startYue2Stems: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Stems(id, opts ?? {}, t));
  },
  startYue2Align: async (opts) => {
    await startJob(set, get, (id, t) => trainingApi.startYue2Align(id, opts ?? {}, t));
  },

  // Same chart reset as startYue2Train.
  startYue2ArTrain: async (opts) => {
    const res = await startJob(
      set,
      get,
      (id, t) => trainingApi.startYue2ArTrain(id, opts ?? {}, t),
      () => ({
        ...blankTrainSeries(),
        trainMaxEpochs: 0,
        trainTargetLoss: 0,
        yue2ArLive: null,
        yue2ArEvalSeries: [],
      }),
    );
    return res?.warnings ?? [];
  },

  runYue2AllStages: async (datasetId, trigger, stages) => {
    const enabled = stages ?? YUE2_ALL_STAGES;
    const selected = YUE2_STAGES.filter((stage) => enabled[stage]);
    await runPreparation(
      set,
      get,
      datasetId,
      () => ({
        mode: selected.some((s) => s === 'nar' || s === 'ar')
          ? 'train-after-preparation'
          : 'prepare-only',
        stages: selected,
        trigger,
        lyricTiming: true,
        recipes: {
          ...(enabled.nar ? { nar: { version: TRAINING_RECIPE_VERSION, overrides: {} } } : {}),
          ...(enabled.ar ? { ar: { version: TRAINING_RECIPE_VERSION, overrides: {} } } : {}),
        },
      }),
      selected.length > 0,
    );
  },

  runYue2JointStages: async (datasetId, lyricTiming, jointOverrides) => {
    const stages: Yue2PreparationPayload['stages'] = lyricTiming
      ? ['latents', 'codes', 'sheet', 'stems', 'align']
      : ['latents', 'codes', 'sheet'];
    if (jointOverrides) stages.push('joint');
    await runPreparation(set, get, datasetId, () => ({
      mode: jointOverrides ? 'train-after-preparation' : 'prepare-only',
      stages,
      trigger: '',
      lyricTiming,
      recipes: jointOverrides
        ? { joint: { version: TRAINING_RECIPE_VERSION, overrides: jointOverrides } }
        : {},
    }));
  },

  // Seeded from the options the run actually started with; the engine's own
  // `epochs` field confirms the cap on the first epoch metric.
  startTrainLm: async (opts) => {
    await startJob(
      set,
      get,
      (id, t) => trainingApi.startTrainLm(id, opts, t),
      () => ({
        trainLmEpochs: [],
        trainLmLast: null,
        trainLmSkippedLong: 0,
        trainLmVram: null,
        ...blankTrainSeries(),
        trainTargetLoss: opts.targetLoss ?? 0,
        trainMaxEpochs: opts.epochs ?? 0,
      }),
    );
  },

  startTrainDit: async (opts) => {
    await startJob(
      set,
      get,
      (id, t) => trainingApi.startTrainDit(id, opts, t),
      () => {
        resetDitVram();
        return {
          trainDitEpochs: [],
          trainDitLast: null,
          ...blankTrainSeries(),
          trainTargetLoss: opts.targetLoss ?? 0,
          trainMaxEpochs: opts.epochs ?? 0,
        };
      },
    );
  },

  cancelJob: async () => {
    const { trainingWorker: worker, activeJobId: jobId } = get();
    if (!jobId) return;
    const job = jobOf(get);
    if (!job) return;
    try {
      await writeAndInvalidate(
        queryClient,
        () => trainingApi.cancelJob(jobId, { worker }),
        keysPlan(tq.job(worker, jobId).queryKey),
      );
      if (get().trainingWorker !== worker || get().activeJobId !== jobId) return;
      // The status change can close the stream before the server's terminal
      // frame lands, so write the terminal status and refresh here.
      queryClient.setQueryData(tq.job(worker, jobId).queryKey, {
        ...job,
        status: 'cancelled' as const,
      });
      refreshAfterJob(get, jobId);
    } catch (err) {
      if (get().trainingWorker === worker) set({ error: errMessage(err) });
    }
  },

  jobTerminal: (jobId) => {
    refreshAfterJob(get, jobId);
  },

  setYue2BatchDraft: (ids) => set({ yue2BatchDraft: ids && ids.length ? ids : null }),
  setYue2BatchFollow: (follow) => set({ yue2BatchFollow: follow }),
  setTrainingWorker: async (name) => {
    const old = get().trainingWorker;
    trainingApi.setTrainingWorker(name);
    // Whatever the old worker still owes us would be dropped on arrival, so
    // stop waiting for it. Its finished cache entries stay for a switch back.
    if (old !== name) void cancelWorkerReads(queryClient, old);
    get().closeDataset();
    // The dataset list is a read, not store state: it lives under the new
    // worker's key, so the studio's observers ask for it themselves.
    set({
      trainingWorker: name,
      phase: 'dataset',
      yue2BatchDraft: null,
      error: null,
      loading: false,
    });
  },
  startYue2Batch: async (input) => {
    const worker = get().trainingWorker;
    const batch = await writeAndInvalidate(
      queryClient,
      () => trainingApi.startYue2Batch(input, { worker }),
      keysPlan(tq.yue2Batches(worker).queryKey),
    );
    if (get().trainingWorker === worker) set({ yue2BatchDraft: null });
    return batch;
  },
  startMm3Batch: async (datasetIds, recipe, clearCache) => {
    const worker = get().trainingWorker;
    const batch = await writeAndInvalidate(
      queryClient,
      () => trainingApi.startMm3Batch(datasetIds, recipe, { worker }, clearCache),
      keysPlan(tq.yue2Batches(worker).queryKey),
    );
    if (get().trainingWorker === worker) set({ yue2BatchDraft: null });
    return batch;
  },
  pauseYue2Batch: (id) =>
    workerCommand(set, get, (t) => trainingApi.pauseYue2Batch(id, t), 'yue2Batches'),
  resumeYue2Batch: (id) =>
    workerCommand(set, get, (t) => trainingApi.resumeYue2Batch(id, t), 'yue2Batches'),
  addToYue2Batch: async (id, datasetIds) => {
    const worker = get().trainingWorker;
    await writeAndInvalidate(
      queryClient,
      () => trainingApi.addToYue2Batch(id, datasetIds, { worker }),
      keysPlan(tq.yue2Batches(worker).queryKey),
    );
  },
  cancelYue2Batch: (id) =>
    workerCommand(set, get, (t) => trainingApi.cancelYue2Batch(id, t), 'yue2Batches'),

  startPipeline: async (input) => {
    const worker = get().trainingWorker;
    const pipeline = await writeAndInvalidate(
      queryClient,
      () => trainingApi.startPipeline(input, { worker }),
      keysPlan(tq.pipelines(worker).queryKey),
    );
    return pipeline;
  },
  cancelPipeline: (id) =>
    workerCommand(set, get, (t) => trainingApi.cancelPipeline(id, t), 'pipelines'),
  pausePipeline: (id) =>
    workerCommand(set, get, (t) => trainingApi.pausePipeline(id, t), 'pipelines'),
  resumePipeline: (id) =>
    workerCommand(set, get, (t) => trainingApi.resumePipeline(id, t), 'pipelines'),
  deletePipelineRecord: (id, withDatasets) =>
    workerCommand(
      set,
      get,
      (t) => trainingApi.deletePipelineRecord(id, withDatasets, t),
      'pipelines',
    ),
  clearFailedPipelines: (ids) =>
    workerCommand(set, get, (t) => trainingApi.clearFailedPipelines(ids, t), 'pipelines'),
  clonePipeline: (id) =>
    workerCommand(set, get, (t) => trainingApi.clonePipeline(id, t), 'pipelines'),

}));


// ── Training ETA: ONE computation, ONE renderer ────────────────────────────
// Every training-run time estimate in the studio comes from here. Two used to
// exist — JobProgress's loss-curve estimate ("6m to target") and the engine's
// own `etaMs` on the metric tile ("ETA 19m", which is time to the epoch CAP,
// not to the target the run stops on) — and they disagreed by design. The
// engine field is still carried in trainLmLast/trainDitLast (it costs nothing
// and the log lines use it), but nothing renders it any more.
//
// Memoised on the identity of the inputs: zustand re-runs a selector on every
// store change and compares the result with Object.is, so returning a fresh
// object each time would re-render the stats strip on every log line.
let etaMemo: { key: readonly unknown[]; value: TrainingEta } | null = null;

/** The live run's ETA, or `{kind:'none'}` when no training job is active. */
export function selectTrainingEta(
  s: TrainingState,
  kind: TrainingJobKind | null | undefined,
): TrainingEta {
  if (kind !== 'train-lm' && kind !== 'train-dit') return NO_ETA;
  const series = kind === 'train-dit' ? s.trainDitEpochs : s.trainLmEpochs;
  const key = [kind, series, s.trainTargetLoss, s.trainMaxEpochs] as const;
  if (etaMemo && etaMemo.key.length === key.length && etaMemo.key.every((v, i) => v === key[i])) {
    return etaMemo.value;
  }
  const value = computeTrainingEta(series, s.trainTargetLoss, s.trainMaxEpochs, kind);
  etaMemo = { key, value };
  return value;
}

/** Stable identity so the "nothing to estimate" case never re-renders either. */
const NO_ETA: TrainingEta = { kind: 'none' };

/** The live run's epoch series, whichever kind owns the dataset. */
export function selectTrainingEpochs(
  s: TrainingState,
  kind: TrainingJobKind | null | undefined,
): Array<TrainLmEpoch | TrainDitEpoch> {
  if (kind === 'train-dit') return s.trainDitEpochs;
  if (kind === 'train-lm') return s.trainLmEpochs;
  return EMPTY_EPOCHS;
}

const EMPTY_EPOCHS: Array<TrainLmEpoch | TrainDitEpoch> = [];

/** Row as the UI should render it: server truth + any un-saved optimistic edit. */
export function mergedSample(
  sample: TrainingSample | undefined,
  pending: PatchSampleInput | undefined,
): TrainingSample | undefined {
  if (!sample) return undefined;
  return pending ? { ...sample, ...pending } : sample;
}
