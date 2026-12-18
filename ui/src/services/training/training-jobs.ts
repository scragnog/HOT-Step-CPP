// training-jobs.ts — capabilities, preprocess/build calls, LM/DiT training and
// job control, plus the stored training defaults.
import type { TrainingJobSummary, TrainingDefaults } from './shared';
import type { TrainingCapabilities } from './train-dit-types';
import type { LmSize, TrainLmOptions, TrainLmStatus } from './train-lm-types';
import type { TrainDitOptions, TrainDitStatus } from './train-dit-types';
import {
  jsonBody,
  request,
  trainingBase,
  type TrainingReadOptions,
  type TrainingTarget,
} from './client';

// ── Preprocess ───────────────────────────────────────────────────────────
export type PreprocessDtype = 'f32' | 'bf16';
export type PreprocessCompat = 'hotstep' | 'sidestep';
export type PreprocessNormalize = 'none' | 'peak';

export interface PreprocessOptions {
  /** DiT base model name from capabilities.preprocess.ditModels.
   *  Omitted → server uses capabilities.preprocess.defaultDit; if that is
   *  empty the request is rejected with 400. */
  ditModel?: string;
  vaeModel?: string; // default capabilities.preprocess.defaultVae
  textEncoder?: string; // default capabilities.preprocess.defaultTextEnc
  sampleIds?: string[]; // omit = every non-excluded, non-missing sample
  maxDuration?: number; // default 240; 0 = no truncation
  normalize?: PreprocessNormalize; // default 'peak'
  targetDb?: number; // default -1.0
  dtype?: PreprocessDtype; // default 'f32'
  compat?: PreprocessCompat; // default 'hotstep'
  maxCaptionTokens?: number; // default 256
  maxLyricTokens?: number; // default 512
  vaeChunk?: number; // default 384    (latent frames; ~15.4s tiles — VRAM-bounded)
  vaeOverlap?: number; // default 64     (latent frames)
  overwrite?: boolean; // default false
  stopEngine?: boolean; // default TRUE — stop ace-server for the job
  outputDir?: string; // default data/training/tensors/<slug>/<variantKey>
}

export interface PreprocessVariantStatus {
  variantKey: string; // directory name, e.g. 'acestep-v15-base-BF16'
  modelVariant: string; // exact DiT file name from preprocess_meta.json
  outputDir: string; // absolute
  createdAt: string; // ISO, '' if unknown
  compat: string; // 'hotstep' | 'sidestep' | '' (unknown/legacy)
  dtype: string; // 'F32' | 'BF16' | ''
  total: number; // songs the run attempted
  processed: number;
  failed: number;
  cachedCount: number; // .safetensors files actually present on disk
  staleCount: number; // cached entries whose source audio size/mtime changed
  missingCount: number; // current dataset samples with no cache entry
  bytes: number; // total size of the variant dir
  hasChannelStats: boolean;
}

export interface PreprocessStatus {
  tensorsRoot: string; // data/training/tensors/<slug>
  variants: PreprocessVariantStatus[]; // newest createdAt first
}

// ── Capabilities ─────────────────────────────────────────────────────────

export async function getCapabilities(
  reqOpts?: TrainingReadOptions,
): Promise<TrainingCapabilities> {
  return request<TrainingCapabilities>('/capabilities', undefined, reqOpts);
}

export async function startBuild(
  id: string,
  outputPath?: string,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/build`,
    { method: 'POST', ...jsonBody(outputPath ? { outputPath } : {}) },
    reqOpts,
  );
}

export async function startPreprocess(
  id: string,
  opts: PreprocessOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/preprocess`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function getPreprocessStatus(
  id: string,
  reqOpts?: TrainingReadOptions,
): Promise<PreprocessStatus> {
  return request<PreprocessStatus>(
    `/datasets/${encodeURIComponent(id)}/preprocess`,
    undefined,
    reqOpts,
  );
}

export async function deletePreprocessVariant(
  id: string,
  variantKey: string,
  reqOpts?: TrainingTarget,
): Promise<void> {
  await request<{ ok: boolean }>(
    `/datasets/${encodeURIComponent(id)}/preprocess/${encodeURIComponent(variantKey)}`,
    { method: 'DELETE' },
    reqOpts,
  );
}

export async function startTrainLm(
  id: string,
  opts: TrainLmOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/train-lm`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function getTrainLmStatus(
  id: string,
  q?: { variantKey?: string; adapterName?: string; lmSize?: LmSize },
  reqOpts?: TrainingReadOptions,
): Promise<TrainLmStatus> {
  const params = new URLSearchParams();
  if (q?.variantKey) params.set('variantKey', q.variantKey);
  if (q?.adapterName) params.set('adapterName', q.adapterName);
  if (q?.lmSize) params.set('lmSize', q.lmSize);
  const qs = params.toString();
  return request<TrainLmStatus>(
    `/datasets/${encodeURIComponent(id)}/train-lm${qs ? `?${qs}` : ''}`,
    undefined,
    reqOpts,
  );
}

export async function startTrainDit(
  id: string,
  opts: TrainDitOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/train-dit`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function getTrainDitStatus(
  id: string,
  q?: { variantKey?: string; adapterName?: string },
  reqOpts?: TrainingReadOptions,
): Promise<TrainDitStatus> {
  const params = new URLSearchParams();
  if (q?.variantKey) params.set('variantKey', q.variantKey);
  if (q?.adapterName) params.set('adapterName', q.adapterName);
  const qs = params.toString();
  return request<TrainDitStatus>(
    `/datasets/${encodeURIComponent(id)}/train-dit${qs ? `?${qs}` : ''}`,
    undefined,
    reqOpts,
  );
}

export async function getJob(
  jobId: string,
  reqOpts?: TrainingReadOptions,
): Promise<TrainingJobSummary> {
  return request<TrainingJobSummary>(`/jobs/${encodeURIComponent(jobId)}`, undefined, reqOpts);
}

export async function listJobs(
  datasetId?: string,
  reqOpts?: TrainingReadOptions,
): Promise<TrainingJobSummary[]> {
  const qs = datasetId ? `?datasetId=${encodeURIComponent(datasetId)}` : '';
  const data = await request<{ jobs: TrainingJobSummary[] }>(`/jobs${qs}`, undefined, reqOpts);
  return data.jobs;
}

export async function cancelJob(jobId: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/jobs/${encodeURIComponent(jobId)}`,
    { method: 'DELETE' },
    reqOpts,
  );
}

export const jobStreamUrl = (jobId: string, target?: TrainingTarget) =>
  `${trainingBase(target?.worker)}/jobs/${encodeURIComponent(jobId)}/stream`;

/** Built dataset.json, parsed. */
export async function getDatasetJson(
  id: string,
  reqOpts?: TrainingReadOptions,
): Promise<{ path: string; builtAt: string; dataset: unknown }> {
  return request<{ path: string; builtAt: string; dataset: unknown }>(
    `/datasets/${encodeURIComponent(id)}/dataset-json`,
    undefined,
    reqOpts,
  );
}

export async function getTrainingDefaults(
  reqOpts?: TrainingReadOptions,
): Promise<TrainingDefaults> {
  return request<TrainingDefaults>('/defaults', undefined, reqOpts);
}

export async function putTrainingDefaults(
  patch: Partial<TrainingDefaults>,
  reqOpts?: TrainingTarget,
): Promise<TrainingDefaults> {
  return request<TrainingDefaults>('/defaults', { method: 'PUT', ...jsonBody(patch) }, reqOpts);
}
