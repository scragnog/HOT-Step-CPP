// useAitkLadder.ts — the shown run record, gate history, previews and live
// chart for the joint training card.

import { useQuery } from '@tanstack/react-query';
import { pollWhile } from '@/queries/contract';
import { runQueries } from '@/queries/training-runs/queries';
import type { TrainingJobSummary } from '@/services/trainingApi';
import { pickLadderRun, type Yue2AitkRunRecord } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { byNumber } from '@/utils/sort';
import { finishedRecently, isJointJob } from '../yue2AitkJobs';
import { useAitkChart } from './useAitkChart';

export function useAitkLadder({
  datasetId,
  trainingWorker,
  job,
  jobIsActive,
  jobStartedAt,
  jointPipelineId,
  pipelineJobQuery,
  runsQuery,
  aitkRuns,
}: {
  datasetId: string;
  trainingWorker: string | null;
  job: TrainingJobSummary | null;
  jobIsActive: boolean;
  jobStartedAt: TrainingJobSummary['startedAt'] | undefined;
  jointPipelineId: string;
  pipelineJobQuery: { data?: TrainingJobSummary | null };
  runsQuery: { data?: { activeJob?: { id: string } | null } };
  aitkRuns: Yue2AitkRunRecord[];
}) {
  // The ladder shown under the run: the run picked (on the Review page or in
  // the ladder's run list), else the run this card's job made, else the live
  // one, else the newest. Its previews are fetched for that run.
  const pickedLadderRun = useTrainingStore((s) => s.refineLadderRun);
  const setPickedLadderRun = useTrainingStore((s) => s.setRefineLadderRun);
  const ladderJob = jointPipelineId ? pipelineJobQuery.data : job;
  const activeJob =
    ladderJob &&
    isJointJob(ladderJob, datasetId) &&
    (ladderJob.status === 'queued' || ladderJob.status === 'running')
      ? ladderJob
      : undefined;
  // A continuation has a new queue job but keeps its original ladder ID.
  // Match on the correct machine before using the mirrored or local record.
  const runForJob = (id: string | undefined) =>
    id
      ? aitkRuns.find((run) =>
          trainingWorker
            ? run.origin?.worker === trainingWorker &&
              (run.origin.remoteJobId === id || run.options.latestJobId === id)
            : !run.origin && (run.jobId === id || run.options.latestJobId === id),
        )
      : undefined;
  const jobRunId = runForJob(job?.id)?.jobId;
  const localActiveRun =
    activeJob && !trainingWorker && runsQuery.data?.activeJob?.id === activeJob.id
      ? aitkRuns.find((run) => !run.origin && run.live)
      : undefined;
  const activeRunId = (runForJob(activeJob?.id) || localActiveRun)?.jobId;
  // An unmatched active job is still waiting for its own run record.
  const ladderRunRec = pickLadderRun(
    aitkRuns,
    pickedLadderRun,
    activeJob ? (activeRunId ?? activeJob.id) : jointPipelineId ? undefined : jobRunId,
    !!jointPipelineId,
  );
  const newestRun = [...aitkRuns].sort(byNumber((x) => x.createdAt, 'desc'))[0];
  const viewingPreviousRun =
    !!ladderRunRec &&
    !!pickedLadderRun &&
    ((jointPipelineId && !activeJob) ||
      ladderRunRec.jobId !== (activeRunId ?? jobRunId ?? newestRun?.jobId));
  const ladderRunId = ladderRunRec?.jobId;
  const gateHistory = useQuery({
    ...runQueries.gateHistory(datasetId, ladderRunId ?? ''),
    enabled: !!ladderRunId,
    refetchInterval: pollWhile(() => !!ladderRunRec?.live, 5000),
  });
  const chartRunId = jobRunId ?? (job?.id === activeJob?.id ? activeRunId : undefined);
  const activeGateHistory = useQuery({
    ...runQueries.gateHistory(datasetId, chartRunId ?? ''),
    enabled: !!chartRunId,
    refetchInterval: pollWhile(() => job?.status === 'running', 5000),
  });
  const awaitingMirror = !ladderRunRec && !!activeJob && !!trainingWorker;
  const awaitingLadder = !ladderRunRec && (!!jointPipelineId || !!activeJob);
  const previewsQuery = useQuery({
    ...runQueries.previews(datasetId, ladderRunId ?? ''),
    enabled: !!ladderRunId,
    refetchInterval: pollWhile(
      () =>
        !!ladderRunRec?.live ||
        job?.status === 'queued' ||
        job?.status === 'running' ||
        finishedRecently(job?.finishedAt),
      5000,
    ),
  });
  const jointPreviews = previewsQuery.data?.previews ?? [];
  const chart = useAitkChart({ datasetId, job, jobStartedAt, jobIsActive, trainingWorker });
  return {
    setPickedLadderRun,
    viewingPreviousRun,
    chartRunId,
    gateHistory,
    activeGateHistory,
    awaitingMirror,
    awaitingLadder,
    previewsQuery,
    jointPreviews,
    ladderRunRec,
    ...chart,
  };
}
