import type { TrainingJobSummary } from '@/services/trainingApi';
import type { JointStepPoint } from './yue2AitkModel';

// `loss` is absent once the planner is frozen: the trainer then reports only
// the decoder's terms and the composite has no AR part. Those steps still
// count for progress, pace and the gradient norm.
export type JointMilestone = { epoch: number; loss: number; path: string; decoderOnly?: boolean };

/** The chart series a job keeps in storage, keyed by its id. */
export type ChartCache = {
  steps?: JointStepPoint[];
  milestones?: JointMilestone[];
  status?: TrainingJobSummary['status'];
  historyUnavailable?: boolean;
};

export function isJointJob(job: TrainingJobSummary, datasetId: string): boolean {
  return job.datasetId === datasetId && job.kind === 'yue2-joint-train';
}

export function isPrepareJob(job: TrainingJobSummary, datasetId: string): boolean {
  return job.datasetId === datasetId && job.kind === 'yue2-prepare-aitk';
}

/** A finished run stays polled for half an hour while its ladder settles. */
export function finishedRecently(finishedAt: number | null | undefined): boolean {
  return typeof finishedAt === 'number' && Date.now() - finishedAt < 30 * 60_000;
}
