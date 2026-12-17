// jobs.ts — reading the selected training job.
//
// One cache entry, one observer helper, one projection mount. Selection lives
// in selection.ts; the stream lives in stream.ts.

import { useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import * as api from '@/services/trainingApi';
import { trainingQueries } from '@/queries/training-data/queries';
import { pollWhile } from '@/queries/contract';
import { activeJob, type Worker } from './queries';
import { useTrainingStore } from '@/stores/trainingStore';
import { useRunEvents } from './stream';
import type { RunBridgeOptions } from './events';

export function useRunJob(
  worker: Worker,
  id: string | null | undefined,
  options?: RunBridgeOptions,
) {
  const query = useQuery({
    ...trainingQueries.job(worker, id ?? ''),
    enabled: !!id,
    refetchInterval: pollWhile<api.TrainingJobSummary>(activeJob),
  });
  // Resolve status before subscribing, including a restored terminal job.
  useRunEvents(query.data && activeJob(query.data) ? id : null, worker, options);
  return query;
}

/** The job the studio is following, read from the one Query cache entry. The
 *  store keeps only the selected id; the projection below is the single
 *  stream/poll owner that fills this entry. */
export function useActiveTrainingJob(): api.TrainingJobSummary | null {
  const worker = useTrainingStore((s) => s.trainingWorker);
  const id = useTrainingStore((s) => s.activeJobId);
  // A disabled observer: the projection writes this entry, and every card
  // reads it without opening a second stream or poll.
  const cached = useQuery({
    ...trainingQueries.job(worker, id ?? ''),
    enabled: false,
    staleTime: Infinity,
  });
  return cached.data ?? null;
}

/** One mount, beside the studio shell. It opens the job stream, polls the
 *  selected job and feeds the store's sample/log/preview/metric reducers.
 *  Terminal status runs the authoritative post-job refresh once. */
export function useTrainingJobProjection(): void {
  const worker = useTrainingStore((s) => s.trainingWorker);
  const id = useTrainingStore((s) => s.activeJobId);
  const jobTerminal = useTrainingStore((s) => s.jobTerminal);
  const job = useRunJob(worker, id, { projectStore: true }).data;
  const jobId = job?.id;
  const status = job?.status;
  useEffect(() => {
    if (!jobId || !status || status === 'queued' || status === 'running') return;
    jobTerminal(jobId);
  }, [jobId, status, jobTerminal]);
}
