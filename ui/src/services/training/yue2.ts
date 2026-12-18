// yue2.ts — YuE2 calls: status, preprocess, joint/NAR/AR training, run lists,
// review rows, cleanup, rung and album scores, optimise and foundry helpers.
import { byNumber } from '@/utils/sort';
import type { TrainingJobKind, TrainingJobStatus, TrainingJobSummary } from './shared';
import type {
  Yue2ArStatus, Yue2ArTarget, Yue2SheetSourceDetail, Yue2SheetSourceStatus, Yue2StyleTemplate,
} from './yue2-ar-types';
import type {
  Yue2AlignRequest, Yue2ArRunSummary, Yue2ArTrainRequest, Yue2SheetRequest, Yue2StemsRequest,
  Yue2StemsResponse, Yue2TokenizeRequest,
} from './yue2-ar-request-types';
import type {
  Yue2AitkPrepareRequest, Yue2AitkRunRecord, Yue2JointPreviewRecord, Yue2JointTrainRequest,
  Yue2PreprocessRequest, Yue2RunSummary, Yue2TrainRequest,
} from './yue2-run-types';
import type { Yue2NarTarget, Yue2Status } from './yue2-types';
import { jsonBody, localRequest, request, LOCAL_BASE, type ReadOptions, type TrainingReadOptions, type TrainingTarget } from './client';

// ── YuE2 NAR LoRA training ───────────────────────────────────────────────

export async function getYue2Status(id: string, reqOpts?: TrainingReadOptions): Promise<Yue2Status> {
  return request<Yue2Status>(`/datasets/${encodeURIComponent(id)}/yue2`, undefined, reqOpts);
}

/** Audio -> cached VAE latents. Scans the dataset's source folder FLAT: the
 *  engine takes `--audio <folder>` and no manifest, so subfolders and the
 *  dataset's exclusions do not reach it. */
export async function startYue2Preprocess(
  id: string, opts: Yue2PreprocessRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; outDir: string; scannableFiles: number; datasetSamples: number;
             datasetExcluded: number; unsupportedFiles: number }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-preprocess`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Latents + a trigger word -> a NAR LoRA. Checkpoints land in the YuE2 adapter
 *  root as plain safetensors files, which is what `/yue2/select-model`'s
 *  `lm_adapter` field takes. */
export async function startYue2Train(
  id: string, opts: Yue2TrainRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; runName: string; outDir: string; clips: number; lmType: string;
             target: Yue2NarTarget; tensors: number; estimatedMs: number; license: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-train`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** POST /api/training/datasets/:id/yue2-joint-train */
export async function startYue2JointTrain(
  id: string, opts: Yue2JointTrainRequest, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; trainingMethod: 'aitk'; recipeVersion: string; outDir: string; steps: number; saveEvery: number }> {
  // silent: RefinePanel's Start error line is the sole notifier.
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-train`, { method: 'POST', ...jsonBody(opts), silent: true }, reqOpts);
}

/** Re-caption (from the audio) only the tracks with no .yue2.txt. jobId is
 *  null, with `skipped`, when every track already has one. */
export async function captionMissingYue2(
  id: string, opts: { provider?: 'gemini' | 'moss'; model?: string; checkOnly?: boolean }, reqOpts?: TrainingTarget,
): Promise<{ jobId?: string | null; skipped?: string; missing?: number }> {
  // silent: Yue2AitkTrainCard's captionMissing error line is the sole notifier
  // (both the start leg and the final checkOnly leg).
  return request(`/datasets/${encodeURIComponent(id)}/yue2-captions-missing`, { method: 'POST', ...jsonBody(opts), silent: true }, reqOpts);
}

export async function getYue2CalibrationDuration(id: string, reqOpts?: TrainingReadOptions): Promise<{ minutes: number | null }> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-calibration-duration`, { silent: true }, reqOpts);
}

/** The planner gate's default hold-out for a dataset, as Start will pick it. */
export interface Yue2HoldoutPreview { songs: number; holdoutIds: string[]; training: number; error?: string }
export async function getYue2JointHoldout(
  id: string, params: { seed: number }, reqOpts?: TrainingReadOptions,
): Promise<Yue2HoldoutPreview> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-holdout?seed=${params.seed}`, undefined, reqOpts);
}

/** Native AITK joint runs and their split AR/NAR checkpoint files. Always
 *  this machine's own index — a run record (and its blindLabels) is reviewed
 *  and scored from here, never from the worker that may have trained it. */
export async function listYue2AitkRuns(
  id: string, reqOpts?: ReadOptions,
): Promise<{ runs: Yue2AitkRunRecord[]; activeJob: TrainingJobSummary | null }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-runs`, undefined, reqOpts);
}

export async function getYue2GateHistory(id: string, run: string, opts?: ReadOptions): Promise<{ readings: Array<{ ep: number; loss: number }>; steps: Array<{ step: number; ep: number; narMse: number; frozen?: boolean }>; frozenAt?: number }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-runs/${encodeURIComponent(run)}/gate-history`, undefined, opts);
}

/** `core`: YuE2's latents, codes, lead sheets and prepared set, kept by every clear unless asked. */
export interface PreparedCache { name: string; path: string; files: number; bytes: number; core?: boolean }
export async function getPreparedData(id: string, reqOpts?: TrainingReadOptions, target?: 'heartmula'): Promise<{ slug: string; caches: PreparedCache[]; busy: boolean }> {
  return request(`/datasets/${encodeURIComponent(id)}/prepared-data${target ? '?target=heartmula' : ''}`, undefined, reqOpts);
}
export async function clearPreparedData(id: string, slug: string, includeYue2Core = false, reqOpts?: TrainingTarget, target?: 'heartmula'): Promise<{ cleared: PreparedCache[] }> {
  return request(`/datasets/${encodeURIComponent(id)}/prepared-data`,
    { method: 'DELETE', ...jsonBody({ confirm: slug, includeYue2Core, target }) }, reqOpts);
}

/** Previews of a run in this machine's own index (trained here, or mirrored
 *  down from a worker). */
export async function listYue2JointPreviewsLocal(
  id: string, run?: string, reqOpts?: ReadOptions,
): Promise<{ run: string; output: string; previews: Yue2JointPreviewRecord[] }> {
  const query = run ? `?run=${encodeURIComponent(run)}` : '';
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-previews${query}`, undefined, reqOpts);
}

/** Which run a ladder view shows: an explicit pick first, then the run
 *  behind the active job, then the live one, then the newest with history —
 *  but only once the active job (if any) is indexed locally. While it isn't,
 *  there is no history to fall back to: an older local run must never stand
 *  in for a live job that hasn't landed yet. */
export function pickLadderRun<T extends { jobId: string; live?: boolean; createdAt: number }>(
  runs: T[], pickedRun: string | undefined, activeJobId: string | undefined, starting = false,
): T | undefined {
  const byId = (id: string | undefined) => runs.find(r => r.jobId === id);
  const picked = byId(pickedRun);
  if (picked) return picked;
  if (starting && !activeJobId) return undefined;
  if (activeJobId && !byId(activeJobId)) return undefined;
  return byId(activeJobId) ?? runs.find(r => r.live) ?? [...runs].sort(byNumber(x => x.createdAt, 'desc'))[0];
}

/** Awaiting review: refinement ladders across datasets with score counts. */
export interface Yue2ReviewRow { datasetId: string; datasetSlug: string; datasetName: string; refineRun: string; status: string; createdAt: number; live: boolean; rungs: number; previews: number; scored: number; unscored: number; klMin: number | null; klMax: number | null; reviewed: boolean; best: { step: number; overall: number; blindLabel: string } | null; decoderOnly: boolean; baseMatched?: boolean; /** Linked and cleaned up: nothing left to finish. */ finished?: boolean; /** Mirrored from this training worker; absent/null = trained here. */ origin?: string | null; /** Absent = 'yue2' (an older server). */ family?: 'yue2' | 'mm3'; /** MM3: Lyric Studio albums using one of its checkpoints. */ linkedAlbums?: string[] }
export async function listYue2Review(reqOpts?: ReadOptions): Promise<{ rows: Yue2ReviewRow[] }> {
  return localRequest('/yue2-review', undefined, reqOpts);
}

/** Cleanup around a chosen refinement rung. */
export interface Yue2CleanupItem { count: number; bytes: number; detail?: string[] }
export interface Yue2CleanupPlan { run: string; step: number; keep: string; caches: Yue2CleanupItem; otherCheckpoints: Yue2CleanupItem; otherRuns: Yue2CleanupItem; resume: Yue2CleanupItem; otherPreviews: Yue2CleanupItem }
export type Yue2CleanupChoice = { caches?: boolean; otherCheckpoints?: boolean; otherRuns?: boolean; resume?: boolean; otherPreviews?: boolean };
// The cleanup plan and the link-to-preset call are read through
// services/trainingReviewApi.ts (`/api/training/ops/review/...`): the review
// flow owns both now, and `Yue2CleanupPlan`/`Yue2CleanupChoice` below are its
// shapes.

/** PATCH /datasets/:id/yue2-joint-runs/:jobId/params — the checkpoint and
 *  preview interval of the run training now, on the machine training it. */
export async function updateYue2JointIntervals(
  id: string, jobId: string, body: { saveEvery?: number; previewEvery?: number }, reqOpts?: TrainingTarget,
): Promise<{ saveEvery: number; previewEvery?: number }> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-runs/${encodeURIComponent(jobId)}/params`, { method: 'PATCH', ...jsonBody(body) }, reqOpts);
}

/** DELETE /datasets/:id/yue2-joint-runs/:jobId — a finished run and its checkpoints. */
export async function deleteYue2AitkRun(id: string, jobId: string): Promise<{ output: string }> {
  // silent: RefinePanel's remove error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-runs/${encodeURIComponent(jobId)}`, { method: 'DELETE', silent: true });
}

/** Refinement rung scores (Refine tab): the listener's judgement per rung
 *  beside the rung's facts, for cross-artist analysis later. */
export interface Yue2RungScore {
  id: number; datasetId: string; datasetSlug: string; sourceRun: string; refineRun: string; checkpointDir: string;
  step: number; kl: number | null; recon: number | null; drift: number | null; rung: boolean; frozen: boolean;
  settings: Record<string, unknown>; previews: Array<Record<string, unknown>>; metrics: Record<string, unknown>;
  likeness: number | null; corruption: number | null; notes: string; createdAt: string; updatedAt: string;
  blind: boolean; blindLabel: string;
}
export async function listYue2RungScores(id: string, run?: string, reqOpts?: ReadOptions): Promise<{ scores: Yue2RungScore[] }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-rung-scores${run ? `?run=${encodeURIComponent(run)}` : ''}`, undefined, reqOpts);
}
export async function scoreYue2Rung(id: string, body: { refineRun: string; step: number; likeness?: number | null; corruption?: number | null; notes?: string; blind?: boolean; blindLabel?: string }): Promise<{ score: Yue2RungScore }> {
  // silent: Yue2LadderReview's rung-score error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-rung-scores`, { method: 'PUT', ...jsonBody(body), silent: true });
}
/** Optimise phase: the dataset's _hotstep-optimisation.json and prepare readiness. */
interface Yue2BaseLossItem { file: string; frames: number; arTokens: number; arCe: number; narMse: number; narMseByT: number[] }
interface Yue2BaseLoss { measuredAt: string; base: string; companion: boolean; arTargets: string; narWindow: number; timesteps: number[]; seed: number;
  items: Yue2BaseLossItem[]; summary: { items: number; arCeMean: number; arCeTokenMean: number; narMseMean: number } }
export interface Yue2OptimiseStatus { file: string; data: { version: 1; baseLoss?: Yue2BaseLoss } | null; stages: { cache: boolean; codes: boolean; sheets: boolean }; missing: string[] }
export async function getYue2Optimise(id: string, reqOpts?: TrainingReadOptions): Promise<Yue2OptimiseStatus> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-optimise`, undefined, reqOpts);
}
export async function startYue2BaseLoss(id: string, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  // silent: Yue2OptimisePanel's measure error line is the sole notifier.
  return request(`/datasets/${encodeURIComponent(id)}/yue2-optimise/base-loss`, { method: 'POST', ...jsonBody({}), silent: true }, reqOpts);
}
/** A run's album verdict: how well the album trained overall, 1-5 (Dataset-Calibrated Training). */
export type Yue2TrainedDirection = 'under' | 'right' | 'over';
export interface Yue2AlbumScore { refineRun: string; datasetId: string; datasetSlug: string; score: number | null;
  instruments: Yue2TrainedDirection | null; vocals: Yue2TrainedDirection | null; notes: string; updatedAt: string }
export async function getYue2AlbumScore(id: string, run: string, reqOpts?: ReadOptions): Promise<{ score: Yue2AlbumScore | null }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-album-score?run=${encodeURIComponent(run)}`, undefined, reqOpts);
}
export async function scoreYue2Album(id: string, body: { refineRun: string; score?: number | null; instruments?: Yue2TrainedDirection | null; vocals?: Yue2TrainedDirection | null; notes?: string }): Promise<{ score: Yue2AlbumScore }> {
  // silent: Yue2LadderReview's album-score error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-album-score`, { method: 'PUT', ...jsonBody(body), silent: true });
}
export const yue2RungScoresExportUrl = (format: 'csv' | 'json') => `${LOCAL_BASE}/yue2-rung-scores/export?format=${format}`;
/** POST /datasets/:id/yue2-joint-previews/render — previews for one checkpoint, on demand. */
export async function renderYue2JointPreviews(
  id: string,
  body: {
    run: string;
    step: number;
    arStep?: number;
    seconds?: number;
    seed?: number;
    randomSeed?: boolean;
    previewSampleId?: string;
    takes?: number;
    arScale?: number;
    caption?: string;
    lyrics?: string;
    odeSteps?: number;
    narCacheRatio?: number;
    sampler?: Record<string, number | string>;
  },
): Promise<{ run: string; step: number; previews: Yue2JointPreviewRecord[] }> {
  // silent: Yue2LadderReview's render error line is the sole notifier.
  // timeout: 0 — a render still working past the old cap is not a failure.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-previews/render`, {
    method: 'POST',
    ...jsonBody(body),
    timeout: 0,
    silent: true,
  });
}

/** POST /api/training/datasets/:id/yue2-joint-prepare (CPU-only import). */
export async function startYue2AitkPrepare(
  id: string, opts: Yue2AitkPrepareRequest, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; status: TrainingJobStatus; output: string; manifest: string }> {
  // silent: Yue2AitkTrainCard's prepare error line is the sole notifier.
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-prepare`, { method: 'POST', ...jsonBody(opts), silent: true }, reqOpts);
}

/** A base the joint trainer can load: the ConvRot checkpoint or a yue2-lm GGUF.
 *  `runnable` is false for ConvRot on a build without CUDA. */
export interface Yue2JointBaseInfo { id: string; bytes: number; convrot: boolean; runnable: boolean }

export async function getYue2AitkPrepare(
  id: string, output?: string, reqOpts?: TrainingReadOptions,
): Promise<{ ready: boolean; manifest?: string; missing?: string[]; activeJob: TrainingJobSummary | null; jobs: TrainingJobSummary[]; defaults?: Partial<Yue2AitkPrepareRequest> & { models?: Partial<Yue2AitkPrepareRequest['models']> };
  bases?: Yue2JointBaseInfo[]; defaultBase?: string; defaultDevice?: string }> {
  const query = output ? `?output=${encodeURIComponent(output)}` : '';
  return request(`/datasets/${encodeURIComponent(id)}/yue2-joint-prepare${query}`, undefined, reqOpts);
}

/** Previous YuE2 runs and their checkpoint ladders, newest first. Read off disk
 *  each time — the run directory is the source of truth, not a database row. */
export async function listYue2Runs(
  id: string, reqOpts?: ReadOptions,
): Promise<{ runs: Yue2RunSummary[]; busy: boolean; adapterRoot: string }> {
  return localRequest<{ runs: Yue2RunSummary[]; busy: boolean; adapterRoot: string }>(
    `/datasets/${encodeURIComponent(id)}/yue2-runs`, undefined, reqOpts,
  );
}

// ── YuE2 AR LoRA training ────────────────────────────────────────────────

/** Per-stage cache state, per-stage model readiness and the defaults the form
 *  is a view of. Cheap and never throws server-side, so it is safe to poll for
 *  deciding what to enable. */
export async function getYue2ArStatus(id: string, reqOpts?: TrainingReadOptions): Promise<Yue2ArStatus> {
  return request<Yue2ArStatus>(`/datasets/${encodeURIComponent(id)}/yue2-ar`, undefined, reqOpts);
}

/** Cache stage 2: the manifest's sources -> `codes/` (codec_ids), rewritten
 *  into the same manifest. Takes no audio folder — the sources are whatever
 *  preprocess already named. */
export async function startYue2Tokenize(
  id: string, opts: Yue2TokenizeRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; manifest: string; sources: number;
             clips: number; tokenizer: string; license: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-tokenize`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Cache stage 3: the manifest's lyrics forced-aligned against vocal stems ->
 *  `cursor/` (cursor_words). `stemsReady` is echoed because a source without a
 *  stem is skipped silently and trains with the cursor loss off. */
export async function startYue2Align(
  id: string, opts: Yue2AlignRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; manifest: string; stemsDir: string;
             sources: number; stemsReady: number; aligner: string; license: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-align`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Cache stage — lead sheets: the manifest's sources -> abc/abc_error,
 *  rewritten into the same manifest. Independent of tokenize/align: reads a
 *  source's own audio, not its codes or cursor spans. */
export async function startYue2Sheet(
  id: string, opts: Yue2SheetRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; manifest: string; sources: number;
             sheetModel: string; license: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-sheet`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** The Lead-sheet preview picker: every source the manifest names, and which
 *  ones have a lead sheet to show. */
export async function listYue2SheetSources(id: string, reqOpts?: TrainingReadOptions): Promise<{ sources: Yue2SheetSourceStatus[] }> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-sheet`, undefined, reqOpts);
}

/** One source's rendered lead sheet (or its `abc_error`), for the preview. */
export async function getYue2SheetSource(id: string, name: string, reqOpts?: TrainingReadOptions): Promise<Yue2SheetSourceDetail> {
  return request(`/datasets/${encodeURIComponent(id)}/yue2-sheet/${encodeURIComponent(name)}`, undefined, reqOpts);
}

/** POST /datasets/:id/yue2-stems — separate vocals for the aligner. */
export async function startYue2Stems(
  id: string, opts: Yue2StemsRequest = {}, reqOpts?: TrainingTarget,
): Promise<Yue2StemsResponse> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-stems`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** All three caches + a trigger word -> an AR LoRA. `warnings` is advisory and
 *  the run has already started: a cache with partial codes or partial cursor
 *  spans trains, it just trains on less. No estimated duration — nothing has
 *  been measured for this stage, and a plausible number would read as one. */
export async function startYue2ArTrain(
  id: string, opts: Yue2ArTrainRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; kind: TrainingJobKind; runName: string; outDir: string;
             sources: number; clips: number; lmType: string; target: Yue2ArTarget;
             styleTemplate: Yue2StyleTemplate; steps: number; minted: string;
             ckptPickStep: number; warnings: string[]; license: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/yue2-ar-train`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Previous AR runs and their checkpoint ladders, newest first. A separate
 *  adapter root from the NAR runs', so a separate call. */
export async function listYue2ArRuns(
  id: string, reqOpts?: ReadOptions,
): Promise<{ runs: Yue2ArRunSummary[]; busy: boolean; adapterRoot: string }> {
  return localRequest<{ runs: Yue2ArRunSummary[]; busy: boolean; adapterRoot: string }>(
    `/datasets/${encodeURIComponent(id)}/yue2-ar-runs`, undefined, reqOpts,
  );
}
