// selection.ts — which job this studio is following, and when to reload it.
//
// Selection is client state; the job itself stays in the Query cache. A
// callback from a previous dataset/worker cannot adopt a job on this one.

import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import * as api from '@/services/trainingApi';
import { trainingQueries } from '@/queries/training-data/queries';
import { queryManager } from '@/queries/invalidation';
import type { Worker } from './queries';
import { useRunJob } from './jobs';

/** Only the selected id is client state. The job itself has one cache owner.
 *
 *  A selection is keyed by the scope it was made in, so a callback captured on
 *  a previous dataset/worker writes a row this render filters out rather than a
 *  job the studio would then follow. No ref is read during render. */
export function useJobSelection(worker: Worker, datasetId: string | null) {
  const client = useQueryClient();
  const scope = JSON.stringify([worker, datasetId]);
  const generation = useScopeGeneration(scope);
  // The newest generation, for callbacks to test themselves against. Written
  // in an effect, never during render.
  const latestGeneration = useRef(generation);
  useEffect(() => {
    latestGeneration.current = generation;
  }, [generation]);
  const [selection, select] = useState<{ generation: number; id: string } | null>(null);
  const query = useRunJob(worker, selection?.generation === generation ? selection.id : null);
  // Stable across renders: call sites put this in effect dependencies, and a
  // fresh function per render would re-run (and re-fetch) on every render.
  const setJob = useCallback(
    (job: api.TrainingJobSummary | null) => {
      // A callback from an earlier visit must not seed the cache either: by now
      // the studio is following another scope, and that job is not its job.
      if (latestGeneration.current !== generation) return;
      if (job) client.setQueryData(trainingQueries.job(worker, job.id).queryKey, job);
      select(job ? { generation, id: job.id } : null);
    },
    [client, generation, worker],
  );
  return [query.data ?? null, setJob] as const;
}

/** A counter that increments on every scope change, including a return to an
 *  earlier scope. A callback captured before the change carries the old
 *  counter and is therefore rejected — that is what makes adoption safe across
 *  a round trip, not the scope value alone. Held in state so no ref is read
 *  during render; React re-renders immediately after the adjustment. */
function useScopeGeneration(scope: string): number {
  const [current, setCurrent] = useState({ scope, generation: 0 });
  const generation = current.scope === scope ? current.generation : current.generation + 1;
  if (current.scope !== scope) setCurrent({ scope, generation });
  return generation;
}

export function useScopedId(worker: Worker, datasetId: string) {
  const scope = JSON.stringify([worker, datasetId]);
  const generation = useScopeGeneration(scope);
  const [selection, select] = useState<{ generation: number; id: string } | null>(null);
  const selectJob = useCallback(
    (id: string) => {
      select({ generation, id });
    },
    [generation],
  );
  return [selection?.generation === generation ? selection.id : '', selectJob] as const;
}

/** A reload signal invalidates an existing snapshot, rather than adding
 * another cache entry for every completion or refresh click. Mounts reuse it. */
export function useReload(key: readonly unknown[], revision: unknown) {
  const client = useQueryClient();
  const encoded = JSON.stringify(key);
  const previous = useRef({ encoded, revision });
  useEffect(() => {
    const before = previous.current;
    previous.current = { encoded, revision };
    if (
      revision === undefined ||
      before.encoded !== encoded ||
      Object.is(before.revision, revision)
    )
      return;
    void queryManager.invalidate(client, key);
    // The resource key is structural, not the allocation made each render.
  }, [client, encoded, revision, key]);
}
