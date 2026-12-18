// samples.ts — the SSE-sample slice.
//
// Owns the sample rows as the job stream reports them (`sample` frames) and
// every inline edit that rides on top of them: the optimistic `pendingEdits`
// map, the 500 ms per-(sample, field) debounce, the single PATCH and the
// revert path. The dataset cache entry is kept in step here too, because a
// reopen inside staleTime reads it instead of the server.
//
// What stays in the shell: `openDataset`/`rescan`, which build the row map from
// one dataset payload. This module only ever moves ONE row.

import { queryClient } from '@/queries/client';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { trainingQueries as tq } from '@/queries/training-data/queries';
import * as trainingApi from '@/services/trainingApi';
import type {
  BulkSetInput,
  PatchSampleInput,
  TrainingSample,
  TrainingStreamEvent,
} from '@/services/trainingApi';
import {
  cacheSample,
  clearTimer,
  EDIT_DEBOUNCE_MS,
  editTimers,
  errMessage,
  flushFields,
  isCurrent,
  timerKey,
} from './shared';
import type { EditableField } from './shared';
import type { GetState, SetState } from './types';

type SampleFrame = Extract<TrainingStreamEvent, { type: 'sample' }>;

/** The rows + optimistic edit state, and the actions that only ever touch them. */
export interface SampleSlice {
  selectedSampleIds: Set<string>;
  openSampleId: string | null;
  pendingEdits: Record<string, PatchSampleInput>; // optimistic, keyed by sampleId
  savingSampleIds: Set<string>;
  saveError: { sampleId: string; message: string } | null;

  editSample(sampleId: string, patch: PatchSampleInput): Promise<void>;
  toggleExcluded(sampleId: string, excluded: boolean): Promise<void>;
  flushSample(sampleId: string): Promise<void>;
  revertSampleField(sampleId: string, field: EditableField): void;
  clearSaveError(): void;
  bulkSet(bulk: BulkSetInput): Promise<void>;
  toggleSampleSelected(sampleId: string): void;
  setSelectedSampleIds(ids: string[]): void;
  clearSelection(): void;
  setOpenSampleId(sampleId: string | null): void;
}

/** One `sample` frame. Idempotent: REPLACE the row keyed by sampleId. The SSE
 *  buffer is replayed on every reconnect, so appending would duplicate rows. */
export function applySampleEvent(set: SetState, get: GetState, ev: SampleFrame): void {
  const prev = get().samplesById[ev.sampleId];
  const merged: TrainingSample | undefined = ev.sample
    ? ev.sample
    : prev
      ? { ...prev, labelStatus: ev.status, error: ev.error ?? null }
      : undefined;
  if (!merged) return;
  const order = get().sampleOrder.includes(ev.sampleId)
    ? get().sampleOrder
    : [...get().sampleOrder, ev.sampleId];
  // A finished row is authoritative — drop any optimistic edit for it.
  const edits = { ...get().pendingEdits };
  if (ev.sample) delete edits[ev.sampleId];
  set({
    samplesById: { ...get().samplesById, [ev.sampleId]: merged },
    sampleOrder: order,
    pendingEdits: edits,
  });
  // Keep the cached dataset detail in step, so a reopen within staleTime
  // does not restore the pre-label rows.
  const { trainingWorker, selectedDatasetId } = get();
  if (selectedDatasetId) cacheSample(trainingWorker, selectedDatasetId, merged);
}

export function createSampleSlice(set: SetState, get: GetState): SampleSlice {
  return {
    selectedSampleIds: new Set<string>(),
    openSampleId: null,
    pendingEdits: {},
    savingSampleIds: new Set<string>(),
    saveError: null,

    editSample: async (sampleId, patch) => {
      const sample = get().samplesById[sampleId];
      // Rows the job is currently rewriting are read-only.
      if (sample && sample.labelStatus === 'processing') return;

      // 1. Optimistic — the cell renders from samplesById merged with pendingEdits.
      set({
        pendingEdits: {
          ...get().pendingEdits,
          [sampleId]: { ...get().pendingEdits[sampleId], ...patch },
        },
        saveError: null,
      });

      // 2. Debounce 500 ms per (sampleId, field).
      for (const field of Object.keys(patch) as EditableField[]) {
        const key = timerKey(sampleId, field);
        clearTimer(key);
        const handle = window.setTimeout(() => {
          editTimers.delete(key);
          void flushFields(set, get, sampleId, [field]);
        }, EDIT_DEBOUNCE_MS);
        editTimers.set(key, handle);
      }
    },

    toggleExcluded: async (sampleId, excluded) => {
      const { trainingWorker: worker, selectedDatasetId: id } = get();
      const sample = get().samplesById[sampleId];
      if (!id || !sample) return;

      // PATCH 409s on a sample whose audio has vanished (§2.4), but excluding it
      // is the documented way to unblock Build (§5.5) — and the bulk endpoint
      // allows an exclude-only change on a missing file. Route it there.
      if (sample.fileMissing) {
        try {
          const result = await writeAndInvalidate(
            queryClient,
            () => trainingApi.bulkSetSamples(id, [sampleId], { excluded }, { worker }),
            keysPlan(tq.dataset(worker, id).queryKey),
          );
          if (result.failed.length > 0) throw new Error(result.failed[0].error);
          cacheSample(worker, id, { ...sample, excluded });
          if (!isCurrent(get, worker, id)) return;
          set({
            samplesById: { ...get().samplesById, [sampleId]: { ...sample, excluded } },
            saveError: null,
          });
        } catch (err) {
          if (isCurrent(get, worker, id)) set({ saveError: { sampleId, message: errMessage(err) } });
        }
        return;
      }

      await get().editSample(sampleId, { excluded });
      await get().flushSample(sampleId);
    },

    flushSample: async (sampleId) => {
      const pending = get().pendingEdits[sampleId];
      const fields = pending ? (Object.keys(pending) as EditableField[]) : [];
      for (const f of fields) clearTimer(timerKey(sampleId, f));
      if (fields.length === 0) return;
      await flushFields(set, get, sampleId, fields);
    },

    revertSampleField: (sampleId, field) => {
      clearTimer(timerKey(sampleId, field));
      const pending = get().pendingEdits[sampleId];
      if (!pending) return;
      const next = { ...pending };
      delete next[field];
      const edits = { ...get().pendingEdits };
      if (Object.keys(next).length === 0) delete edits[sampleId];
      else edits[sampleId] = next;
      set({ pendingEdits: edits, saveError: null });
    },

    clearSaveError: () => set({ saveError: null }),

    bulkSet: async (bulk) => {
      const { trainingWorker: worker, selectedDatasetId: id } = get();
      const ids = Array.from(get().selectedSampleIds);
      if (!id || ids.length === 0) return;
      try {
        await writeAndInvalidate(
          queryClient,
          () => trainingApi.bulkSetSamples(id, ids, bulk, { worker }),
          keysPlan(tq.dataset(worker, id).queryKey),
        );
        if (isCurrent(get, worker, id)) await get().openDataset(id);
      } catch (err) {
        if (isCurrent(get, worker, id))
          set({ saveError: { sampleId: '', message: errMessage(err) } });
      }
    },

    toggleSampleSelected: (sampleId) => {
      const next = new Set(get().selectedSampleIds);
      if (next.has(sampleId)) next.delete(sampleId);
      else next.add(sampleId);
      set({ selectedSampleIds: next });
    },

    setSelectedSampleIds: (ids) => set({ selectedSampleIds: new Set(ids) }),
    clearSelection: () => set({ selectedSampleIds: new Set<string>() }),
    setOpenSampleId: (sampleId) => set({ openSampleId: sampleId }),
  };
}
