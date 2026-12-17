// useAitkJobs.ts — the training job, preparation pipeline, local run list and
// their restore for the joint training card.

import { useCallback, useEffect, useMemo, useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { pollWhile } from '@/queries/contract';
import { trainingQueries } from '@/queries/training-data/queries';
import {
  useActiveTrainingJob,
  useReload,
  useRunEvents,
  useScopedId,
} from '@/queries/training-runs/hooks';
import { activeJob as isActiveJob, runQueries } from '@/queries/training-runs/queries';
import type { TrainingJobSummary } from '@/services/trainingApi';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { readStored, writeStored } from '@/components/training-studio/lib/trainingPresetStore';
import { byNumber } from '@/utils/sort';
import { JOB_KEY, PREP_KEY } from '../yue2AitkFormStorage';
import { isJointJob, isPrepareJob } from '../yue2AitkJobs';

export function useAitkJobs({
  datasetId,
  trainingWorker,
  setError,
  setPrepareJob,
}: {
  datasetId: string;
  trainingWorker: string | null;
  setError: (message: string) => void;
  setPrepareJob: (job: TrainingJobSummary | null) => void;
}) {
  const client = useQueryClient();
  // Keep the canonical Query owner, with the persisted terminal chart also
  // gating the bridge if the HTTP snapshot briefly lags completion.
  const [jobId, selectJob] = useScopedId(trainingWorker, datasetId);
  const jobQuery = useQuery({
    ...trainingQueries.job(trainingWorker, jobId),
    enabled: !!jobId,
    refetchInterval: pollWhile<TrainingJobSummary>(isActiveJob),
  });
  const job = jobQuery.data ?? null;
  // Status only: the replay effect below must not re-arm on every progress tick.
  const jobIsActive = !!job && isActiveJob(job);
  const jobStartedAt = job?.startedAt;
  const cachedTerminal = useMemo(() => {
    const saved = readStored<{ status?: TrainingJobSummary['status'] }>(
      `${JOB_KEY}${datasetId}:metrics:${jobId}`,
      {},
    );
    return !!saved.status && !isActiveJob({ status: saved.status });
  }, [datasetId, jobId]);
  useRunEvents(job && isActiveJob(job) && !cachedTerminal ? job.id : null, trainingWorker);
  const setJob = useCallback(
    (selected: TrainingJobSummary | null) => {
      if (selected)
        client.setQueryData(trainingQueries.job(trainingWorker, selected.id).queryKey, selected);
      selectJob(selected?.id ?? '');
    },
    [client, selectJob, trainingWorker],
  );
  const [jointPipelineId, setJointPipelineId] = useScopedId(trainingWorker, datasetId);
  const pipelineQuery = useQuery({
    ...runQueries.preparation(jointPipelineId),
    enabled: !!jointPipelineId,
  });
  const pipelineJobQuery = useQuery({
    ...runQueries.preparationJob(jointPipelineId),
    enabled: !!jointPipelineId,
    refetchInterval: pollWhile<TrainingJobSummary | null>(
      (data) => !!jointPipelineId && isActiveJob(data),
    ),
  });
  const runsQuery = useQuery({
    ...runQueries.jointRuns(datasetId),
    refetchInterval: pollWhile<
      Awaited<ReturnType<typeof import('@/services/trainingApi').listYue2AitkRuns>>
    >(
      (data) =>
        !data ||
        data.runs.some((run) => run.live) ||
        job?.status === 'queued' ||
        job?.status === 'running',
      5000,
    ),
  });
  const aitkRuns = runsQuery.data?.runs ?? [];
  useReload(runQueries.jointRuns(datasetId).queryKey, `${job?.id ?? ''}:${job?.status ?? ''}`);
  // Switching dataset (or worker) clears this scope's selection before the
  // history query runs. Render-time, keyed on the scope.
  const scope = `${datasetId}|${trainingWorker ?? ''}`;
  const [scopeSeen, setScopeSeen] = useState<string | null>(null);
  if (scopeSeen !== scope) {
    setScopeSeen(scope);
    setJob(null);
    setJointPipelineId('');
  }
  // A mount-time one-shot seeds the saved job and preparation job; it writes
  // through the same keys.
  const restore = useCallback(
    async (signal: AbortSignal) => {
      const storedId = readStored<string>(`${JOB_KEY}${datasetId}`, '');
      const storedPrepareId = readStored<string>(`${PREP_KEY}${datasetId}:job`, '');
      if (storedPrepareId) {
        try {
          const restored = await client.query(trainingQueries.job(trainingWorker, storedPrepareId));
          if (!signal.aborted && isPrepareJob(restored, datasetId)) setPrepareJob(restored);
        } catch {
          /* Fall back to the job list below. */
        }
      }
      if (storedId) {
        try {
          const restored = await client.query(trainingQueries.job(trainingWorker, storedId));
          if (!signal.aborted && isJointJob(restored, datasetId)) {
            setJob(restored);
            return;
          }
        } catch {
          /* Fall back to the dataset job list. */
        }
      }
      try {
        const result = await client.query(runQueries.jobs(trainingWorker, datasetId));
        const latestPrepare = result
          .filter((item) => isPrepareJob(item, datasetId))
          .sort(byNumber((x) => x.createdAt, 'desc'))[0];
        if (!signal.aborted && latestPrepare) {
          setPrepareJob(latestPrepare);
          writeStored(`${PREP_KEY}${datasetId}:job`, latestPrepare.id);
        }
        const latest = result
          .filter((item) => isJointJob(item, datasetId))
          .sort(byNumber((x) => x.createdAt, 'desc'))[0];
        if (!signal.aborted && latest) {
          setJob(latest);
          writeStored(`${JOB_KEY}${datasetId}`, latest.id);
        }
      } catch {
        /* The form remains usable when history is unavailable. */
      }
    },
    [client, datasetId, setJob, setPrepareJob, trainingWorker],
  );
  useAsyncEffect(restore);
  // "Perform all stages" runs in the store and can outlive this card: after a
  // page remount it starts training through the old instance, so the job never
  // reaches this one. Adopt any joint job the store reports for this dataset.
  const storeJob = useActiveTrainingJob();
  // Adopt the job the store reports (it can outlive this card). Render-time,
  // keyed on identity; the mark that adoption persists is written by an effect.
  if (storeJob && isJointJob(storeJob, datasetId) && storeJob.id !== job?.id) setJob(storeJob);
  useEffect(() => {
    if (storeJob && isJointJob(storeJob, datasetId))
      writeStored(`${JOB_KEY}${datasetId}`, storeJob.id);
  }, [datasetId, storeJob]);
  // The pipeline's job and its terminal state are derived during render; the
  // mark the adoption implies is written by an effect.
  const currentPipelineJob =
    pipelineJobQuery.data && isJointJob(pipelineJobQuery.data, datasetId)
      ? pipelineJobQuery.data
      : null;
  if (currentPipelineJob && currentPipelineJob.id !== job?.id) setJob(currentPipelineJob);
  const finishedPipeline =
    pipelineQuery.data &&
    ['done', 'failed', 'cancelled', 'interrupted'].includes(pipelineQuery.data.status)
      ? pipelineQuery.data
      : null;
  if (finishedPipeline) {
    if (finishedPipeline.error) setError(finishedPipeline.error);
    if (jointPipelineId) setJointPipelineId('');
  }
  useEffect(() => {
    if (currentPipelineJob) writeStored(`${JOB_KEY}${datasetId}`, currentPipelineJob.id);
  }, [datasetId, currentPipelineJob]);
  return {
    job,
    setJob,
    jobIsActive,
    jobStartedAt,
    jointPipelineId,
    setJointPipelineId,
    pipelineQuery,
    pipelineJobQuery,
    runsQuery,
    aitkRuns,
  };
}
