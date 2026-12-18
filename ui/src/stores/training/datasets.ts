// datasets.ts — the dataset slice.
//
// The list and the open dataset: one read each, one write each, and the
// reset that has to happen when the selection moves. `openSeq` lives here
// because a close, an open and a create all race each other, and only the
// newest one may set the selection.
//
// Everything in `blankDatasetRuns` is per-dataset state that belongs to the run
// slice but must be dropped HERE, at the moment the dataset changes — keeping
// it in the shell is what made a switch show the previous dataset's adapter
// card and its variant keys.

import { queryClient } from '@/queries/client';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { trainingQueries as tq } from '@/queries/training-data/queries';
import * as trainingApi from '@/services/trainingApi';
import type {
  CreateDatasetInput,
  PatchDatasetInput,
  TrainingDatasetDetail,
  TrainingSample,
} from '@/services/trainingApi';
import { errMessage, indexSamples, isCurrent } from './shared';
import { blankTrainSeries } from './stream';
import type { GetState, SetState, TrainingPhase } from './types';

// Bumped by every open and close: only the newest one may set the selection.
let openSeq = 0;

/** The run-scoped slices of one dataset, blanked. Shared by close and by an
 *  open that switches datasets. */
function blankDatasetRuns() {
  return {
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
    ...blankTrainSeries(),
  };
}

/** Navigation, the dataset list and the open dataset. */
export interface DatasetSlice {
  phase: TrainingPhase; // 'dataset' and 'preprocess' selectable
  step: 'label' | 'review' | 'build';
  selectedDatasetId: string | null;
  /** The open dataset. The LIST is not here: it is one observed read
   *  (`useTrainingDatasets()`), so every panel renders the same answer. */
  detail: TrainingDatasetDetail | null;
  samplesById: Record<string, TrainingSample>;
  sampleOrder: string[];
  loading: boolean;
  error: string | null;

  setPhase(phase: TrainingPhase): void;
  setStep(step: 'label' | 'review' | 'build'): void;
  closeDataset(): void;
  openDataset(id: string): Promise<void>;
  createDataset(input: CreateDatasetInput): Promise<string>;
  patchDataset(patch: PatchDatasetInput): Promise<void>;
  deleteDataset(id: string): Promise<void>;
  rescan(): Promise<void>;
}

export function createDatasetSlice(set: SetState, get: GetState): DatasetSlice {
  return {
    phase: 'dataset',
    step: 'label',
    selectedDatasetId: null,
    detail: null,
    samplesById: {},
    sampleOrder: [],
    loading: false,
    error: null,

    setPhase: (phase) => set({ phase }),
    setStep: (step) => set({ step }),

    closeDataset: () => {
      ++openSeq;
      set({
        selectedDatasetId: null,
        detail: null,
        samplesById: {},
        sampleOrder: [],
        activeJobId: null,
        jobLog: [],
        // Variant cards, adapter cards and previews are per-dataset; keeping them
        // would attribute one dataset's caches and runs to the next one opened.
        ...blankDatasetRuns(),
        selectedSampleIds: new Set<string>(),
        openSampleId: null,
        pendingEdits: {},
        savingSampleIds: new Set<string>(),
        saveError: null,
        // Leaving a dataset must not carry its error back to the list, where
        // TrainingStudio would read it as a fatal load failure.
        error: null,
        step: 'label',
      });
    },

    openDataset: async (id) => {
      const worker = get().trainingWorker;
      const seq = ++openSeq;
      // The newest open (or a close) owns the selection; an older read that
      // answers late must not put its dataset back on screen.
      const superseded = () => seq !== openSeq || get().trainingWorker !== worker;
      const isSwitch = get().selectedDatasetId !== id;
      set({ loading: true, error: null });
      try {
        const detail = await queryClient.query(tq.dataset(worker, id));
        if (superseded()) return;
        const { byId, order } = indexSamples(detail.samples);
        set({
          detail,
          selectedDatasetId: id,
          samplesById: byId,
          sampleOrder: order,
          loading: false,
          ...(isSwitch
            ? {
                step: detail.labeledCount > 0 ? ('review' as const) : ('label' as const),
                selectedSampleIds: new Set<string>(),
                openSampleId: null,
                pendingEdits: {},
                // A save still in flight belongs to the dataset being left.
                savingSampleIds: new Set<string>(),
                saveError: null,
                jobLog: [],
                // Per-dataset, exactly like closeDataset. The Preprocess panel's
                // own picker calls openDataset(), so without this A's variant
                // cards stay rendered under B — and Delete would then post B's id
                // with A's variantKey (identical keys across datasets, since the
                // key is just the DiT base name) and rm -rf the wrong cache.
                ...blankDatasetRuns(),
              }
            : {}),
        });
        if (detail.activeJobId) {
          try {
            await queryClient.query(tq.job(worker, detail.activeJobId));
            if (!superseded()) set({ activeJobId: detail.activeJobId });
          } catch {
            // Job may have just ended. On a switch, clear the old dataset's id so
            // its stream events don't leak into this dataset's projection.
            if (!superseded() && isSwitch) set({ activeJobId: null });
          }
        } else if (isSwitch) {
          set({ activeJobId: null });
        }
      } catch (err) {
        if (!superseded()) set({ error: errMessage(err), loading: false });
      }
    },

    createDataset: async (input) => {
      const worker = get().trainingWorker;
      const detail = await writeAndInvalidate(
        queryClient,
        () => trainingApi.createDataset(input, { worker }),
        keysPlan(tq.datasets(worker).queryKey),
      );
      queryClient.setQueryData(tq.dataset(worker, detail.id).queryKey, detail);
      if (get().trainingWorker !== worker) return detail.id;
      ++openSeq;
      const { byId, order } = indexSamples(detail.samples);
      set({
        detail,
        selectedDatasetId: detail.id,
        samplesById: byId,
        sampleOrder: order,
        step: 'label',
        selectedSampleIds: new Set<string>(),
        openSampleId: null,
        pendingEdits: {},
        jobLog: [],
        activeJobId: null,
      });
      // The list itself was invalidated by the write above; its observer
      // refetches, so there is nothing to project here.
      return detail.id;
    },

    patchDataset: async (patch) => {
      const { trainingWorker: worker, selectedDatasetId: id } = get();
      if (!id) return;
      try {
        const summary = await writeAndInvalidate(
          queryClient,
          () => trainingApi.patchDataset(id, patch, { worker }),
          keysPlan(tq.dataset(worker, id).queryKey, tq.datasets(worker).queryKey),
        );
        // The cache is updated for the scope the rename was made in, whatever
        // is selected now; the store only while it still shows that worker.
        queryClient.setQueryData(tq.dataset(worker, id).queryKey, (d) => d && { ...d, ...summary });
        queryClient.setQueryData(tq.datasets(worker).queryKey, (list) =>
          list?.map((d) => (d.id === id ? { ...d, ...summary } : d)),
        );
        if (get().trainingWorker !== worker) return;
        const detail = get().detail;
        set({ detail: detail && detail.id === id ? { ...detail, ...summary } : detail });
      } catch (err) {
        if (isCurrent(get, worker, id)) set({ error: errMessage(err) });
      }
    },

    deleteDataset: async (id) => {
      const worker = get().trainingWorker;
      await writeAndInvalidate(
        queryClient,
        () => trainingApi.deleteDataset(id, { worker }),
        keysPlan(tq.datasets(worker).queryKey),
      );
      queryClient.removeQueries({ queryKey: tq.dataset(worker, id).queryKey });
      if (get().trainingWorker !== worker) return;
      if (get().selectedDatasetId === id) get().closeDataset();
    },

    rescan: async () => {
      const { trainingWorker: worker, selectedDatasetId: id } = get();
      if (!id) return;
      set({ loading: true, error: null });
      try {
        const detail = await writeAndInvalidate(
          queryClient,
          () => trainingApi.rescanDataset(id, { worker }),
          keysPlan(tq.datasets(worker).queryKey),
        );
        queryClient.setQueryData(tq.dataset(worker, id).queryKey, detail);
        if (!isCurrent(get, worker, id)) {
          set({ loading: false });
          return;
        }
        const { byId, order } = indexSamples(detail.samples);
        set({ detail, samplesById: byId, sampleOrder: order, loading: false });
      } catch (err) {
        set(
          isCurrent(get, worker, id)
            ? { error: errMessage(err), loading: false }
            : { loading: false },
        );
      }
    },
  };
}
