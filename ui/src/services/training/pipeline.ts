// pipeline.ts — the batch training pipeline: stage order, item/status shapes
// and the start/pause/resume/cancel calls.
import type { LabelOptions } from './labels';
import {
  jsonBody,
  request,
  trainingBase,
  type TrainingReadOptions,
  type TrainingTarget,
} from './client';

//
// Verbatim copy of docs/plans/2026-07-28-training-batch-pipeline.md §2.1 /
// server/src/services/training/types.ts — keep both sides in sync by hand.

export type PipelineStage =
  'label' | 'build' | 'preprocess' | 'train-dit' | 'train-lm' | 'lyric-studio';
type PipelineStatus = 'running' | 'paused' | 'done' | 'failed' | 'cancelled';
type PipelineItemStatus = 'pending' | 'creating' | 'running' | 'done' | 'failed' | 'cancelled';

interface PipelineFolderSpec {
  sourceDir: string;
  /** Dataset name; omit = folder basename. */
  name?: string;
  /** Trigger word; omit = slugified name. */
  customTag?: string;
}

/** Per-run label-stage overrides applied to every dataset in the pipeline, on
 *  top of the stored label defaults. Lets a bulk re-caption skip Genius and
 *  Essentia and force the merge policy it needs. Absent field = default. */
/** The single-dataset label options minus per-sample targeting. scope 'all'
 *  re-labels every sample; default 'unlabeled' only fills gaps. */
type PipelineLabelOptions = Omit<LabelOptions, 'sampleIds' | 'useUnderstand' | 'understand'>;

export interface StartPipelineInput {
  folders: PipelineFolderSpec[];
  /** Which stages to run, in canonical order. Omit = all five. */
  stages?: PipelineStage[];
  labelOptions?: PipelineLabelOptions;
}

interface PipelineStageResult {
  stage: PipelineStage;
  jobId: string; // '' if the stage never started
  status: PipelineItemStatus;
  error: string | null;
  startedAt: number | null;
  finishedAt: number | null;
}

export interface PipelineItem {
  sourceDir: string;
  name: string;
  datasetId: string; // '' until created/resolved
  reusedExisting: boolean;
  status: PipelineItemStatus;
  currentStage: PipelineStage | null;
  stages: PipelineStageResult[];
  error: string | null;
}

export interface PipelineSummary {
  id: string;
  status: PipelineStatus;
  stages: PipelineStage[];
  items: PipelineItem[];
  createdAt: number;
  finishedAt: number | null;
  /** Pause asked for but the in-flight stage is still finishing; status flips
   *  to 'paused' once the runner parks. Absent on pre-pause snapshots. */
  pauseRequested?: boolean;
}
/** Canonical stage order, mirrors server pipelineRunner.ts's PIPELINE_STAGES —
 *  not itself part of the frozen contract, but keeping one copy avoids the UI
 *  re-deriving order from whatever sequence a checkbox row happens to render. */
export const PIPELINE_STAGES: readonly PipelineStage[] = [
  'label',
  'build',
  'preprocess',
  'train-dit',
  'train-lm',
  'lyric-studio',
];
// ─── Batch pipeline ────────────────────────────────────────────────────────

export async function startPipeline(
  input: StartPipelineInput,
  reqOpts?: TrainingTarget,
): Promise<PipelineSummary> {
  const data = await request<{ pipeline: PipelineSummary }>(
    '/pipeline',
    { method: 'POST', ...jsonBody(input) },
    reqOpts,
  );
  return data.pipeline;
}

export async function listPipelines(reqOpts?: TrainingReadOptions): Promise<PipelineSummary[]> {
  const data = await request<{ pipelines: PipelineSummary[] }>('/pipeline', undefined, reqOpts);
  return data.pipelines;
}

export async function pausePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/pipeline/${encodeURIComponent(id)}/pause`,
    { method: 'POST' },
    reqOpts,
  );
}

export async function resumePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/pipeline/${encodeURIComponent(id)}/resume`,
    { method: 'POST' },
    reqOpts,
  );
}
export async function cancelPipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/pipeline/${encodeURIComponent(id)}`,
    { method: 'DELETE' },
    reqOpts,
  );
}

/** Delete an ended run's history record; `withDatasets` also deletes the datasets it created. */
export async function deletePipelineRecord(
  id: string,
  withDatasets: boolean,
  reqOpts?: TrainingTarget,
): Promise<void> {
  await request<{ ok: boolean }>(
    `/pipeline/${encodeURIComponent(id)}/record${withDatasets ? '?datasets=1' : ''}`,
    { method: 'DELETE' },
    reqOpts,
  );
}

export async function clearFailedPipelines(
  ids: string[],
  reqOpts?: TrainingTarget,
): Promise<number> {
  return (
    await request<{ removed: number }>(
      '/pipeline/clear-failed',
      { method: 'POST', ...jsonBody({ ids }) },
      reqOpts,
    )
  ).removed;
}

/** "Run again": a new pipeline with the same folders, stages and label options. */
export async function clonePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ pipeline: PipelineSummary }>(
    `/pipeline/${encodeURIComponent(id)}/clone`,
    { method: 'POST' },
    reqOpts,
  );
}

export const pipelineLogUrl = (id: string, target?: TrainingTarget) =>
  `${trainingBase(target?.worker)}/pipeline/${encodeURIComponent(id)}/log`;
