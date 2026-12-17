// shared.ts — the helpers every training slice needs.
//
// Ledger 5.1's prerequisite. Before this module the sample PATCH pipeline
// (debounce timers → optimistic pending edits → one write → cache + rows) was
// interleaved with the stream reducer and the run actions, so none of the
// three could move without the other two.

import { queryClient } from '@/queries/client';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { trainingQueries as tq } from '@/queries/training-data/queries';
import * as trainingApi from '@/services/trainingApi';
import type {
  PatchSampleInput,
  TrainingJobSummary,
  TrainingSample,
} from '@/services/trainingApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { byText } from '@/utils/sort';
import type { GetState, SetState } from './types';

/** Fields the grid/drawer may edit inline. */
export type EditableField = keyof PatchSampleInput;

export const EDIT_DEBOUNCE_MS = 500;

// Debounce timers live outside React state — one per (sampleId, field).
export const editTimers = new Map<string, number>();

export function timerKey(sampleId: string, field: string): string {
  return `${sampleId}:${field}`;
}

export function clearTimer(key: string): void {
  const t = editTimers.get(key);
  if (t !== undefined) {
    window.clearTimeout(t);
    editTimers.delete(key);
  }
}

/** Split a detail payload into the row map + display order. */
export function indexSamples(samples: TrainingSample[]): {
  byId: Record<string, TrainingSample>;
  order: string[];
} {
  const byId: Record<string, TrainingSample> = {};
  for (const s of samples) byId[s.sampleId] = s;
  const order = [...samples].sort(byText((x) => x.relPath)).map((s) => s.sampleId);
  return { byId, order };
}

/** Replace one sample row in the cached detail of the scope it belongs to. */
export function cacheSample(
  worker: string | null,
  datasetId: string,
  sample: TrainingSample,
): void {
  queryClient.setQueryData(tq.dataset(worker, datasetId).queryKey, (d) => {
    if (!d) return d;
    const known = d.samples.some((s) => s.sampleId === sample.sampleId);
    return {
      ...d,
      samples: known
        ? d.samples.map((s) => (s.sampleId === sample.sampleId ? sample : s))
        : [...d.samples, sample],
    };
  });
}

/** The worker and dataset a request was made for are still the ones on
 *  screen. Every async write-back checks this: "Train on" or the open dataset
 *  can change while a request is in flight, and its answer then belongs to
 *  the old scope's cache entry only. */
export function isCurrent(get: GetState, worker: string | null, datasetId: string): boolean {
  const s = get();
  return s.trainingWorker === worker && s.selectedDatasetId === datasetId;
}

/** The selected job's cached summary, or null before the projection's first
 *  read/frame. Store code that needs the job's kind (metric routing, the
 *  post-job refresh) reads it here rather than keeping a second copy. */
export function jobOf(get: GetState, jobId = get().activeJobId): TrainingJobSummary | null {
  if (!jobId) return null;
  return (
    queryClient.getQueryData<TrainingJobSummary>(tq.job(get().trainingWorker, jobId).queryKey) ??
    null
  );
}

export function errMessage(err: unknown): string {
  return errorMessage(err);
}

/**
 * PATCH the given fields of one sample. Optimistic values are kept in
 * `pendingEdits` until the server confirms; on failure they are reverted so
 * the cell snaps back to the on-disk value.
 */
export async function flushFields(
  set: SetState,
  get: GetState,
  sampleId: string,
  fields: EditableField[],
): Promise<void> {
  const state = get();
  const { trainingWorker: worker, selectedDatasetId: datasetId } = state;
  const pending = state.pendingEdits[sampleId];
  if (!datasetId || !pending) return;

  const patch: PatchSampleInput = {};
  let any = false;
  for (const f of fields) {
    if (f in pending) {
      (patch as Record<string, unknown>)[f] = pending[f];
      any = true;
    }
  }
  if (!any) return;

  const saving = new Set(state.savingSampleIds);
  saving.add(sampleId);
  set({ savingSampleIds: saving });

  // Drop only what this request actually sent. If the user kept typing while it
  // was in flight, the newer value is still pending and must survive — clearing
  // it blindly loses those keystrokes and no-ops the queued flush.
  const dropFields = () => {
    const edits = { ...get().pendingEdits };
    const cur = edits[sampleId];
    if (cur) {
      const next = { ...cur } as Record<string, unknown>;
      for (const f of fields) {
        if (Object.is(next[f], (patch as Record<string, unknown>)[f])) delete next[f];
      }
      if (Object.keys(next).length === 0) delete edits[sampleId];
      else edits[sampleId] = next as PatchSampleInput;
    }
    return edits;
  };

  // Completion writes only into the scope the save was made in. Switching
  // worker or dataset reset the pending and saving state, so a late answer
  // must not touch the new scope's rows, even one with the same sample id.
  const finished = () => {
    const done = new Set(get().savingSampleIds);
    done.delete(sampleId);
    return done;
  };
  try {
    const sample = await writeAndInvalidate(
      queryClient,
      () => trainingApi.patchSample(datasetId, sampleId, patch, { worker }),
      keysPlan(tq.dataset(worker, datasetId).queryKey),
    );
    cacheSample(worker, datasetId, sample);
    if (!isCurrent(get, worker, datasetId)) return;
    set({
      samplesById: { ...get().samplesById, [sampleId]: sample },
      pendingEdits: dropFields(),
      savingSampleIds: finished(),
    });
  } catch (err) {
    if (!isCurrent(get, worker, datasetId)) return;
    set({
      pendingEdits: dropFields(), // revert the optimistic value
      savingSampleIds: finished(),
      saveError: { sampleId, message: errMessage(err) },
    });
  }
}
