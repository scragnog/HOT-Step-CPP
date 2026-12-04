// trainingApi.ts — API client for the Training Studio (Dataset phase)
//
// Talks to the Node server's /api/training endpoints. The type block below is
// a verbatim copy of the frozen contract shared with
// server/src/services/training/types.ts — keep both sides in sync by hand.

// The studio trains on this PC or on a training worker (server
// services/training/trainingWorkers.ts). API_BASE follows "Train on" and is
// for JOB CONTROL ONLY: start/cancel/status of a job running there — calls
// made through `request()`.
//
// Everything else — run records, previews, ladder review, rung/album scores,
// cleanup and finish — always reads and writes this machine's own index, via
// LOCAL_BASE / `localRequest()`, never API_BASE. A worker trains, nothing
// else: this PC's server mirrors each worker run's checkpoints and previews
// into its own folders as they land (services/training/yue2Mirror.ts), so a
// worker run is an ordinary local run here.
//
// Query reads and mutations capture their target instead of reading the
// mutable selection after scheduling: every API_BASE function takes a
// trailing `TrainingTarget` (mutations) or `TrainingReadOptions` (reads).
// `worker: undefined` keeps the current selection, `null` is this PC, a name
// is that worker. Mutations take no signal: aborting a read is fine, but a
// cancelled request must never be mistaken for cancelling a server job.
import { apiClient, type ReadOptions } from './httpClient';
import type { CaptionReplaceRequest, CaptionReplacePreview } from '../../../server/src/contracts/captionReplace';
import type { Sa3DatasetAssets } from '../../../server/src/contracts/training';
import type { Yue2TokenizerId } from '../../../server/src/contracts/preferences';
import type {
  HeartmulaCheckpointNowRequest, HeartmulaDatasetAssets, HeartmulaPrepareRequest, HeartmulaPreviewListResponse, HeartmulaPreviewRenderRequest,
  HeartmulaStatusResponse, HeartmulaTrainRequest,
} from '../../../server/src/contracts/heartmulaTraining';
import { byNumber } from '@/utils/sort';

/** `silent` rides here too: a caller that renders the command's failure
 *  itself (an inline error line) opts out of the global toast per call. */
export interface TrainingTarget { worker?: string | null; silent?: boolean }
export interface TrainingReadOptions extends TrainingTarget, ReadOptions {}

const WORKER_KEY = 'hotstep.trainingWorker';
const LOCAL_BASE = '/api/training';
const workerBase = (name: string | null) => name ? `/api/workers/${encodeURIComponent(name)}/api/training` : LOCAL_BASE;
let trainingWorker: string | null = (() => { try { return localStorage.getItem(WORKER_KEY) || null; } catch { return null; } })();
let API_BASE = workerBase(trainingWorker);
/** The base for a captured worker, or the current selection when undefined. */
const trainingBase = (worker?: string | null) => worker === undefined ? API_BASE : workerBase(worker);

export const getTrainingWorker = () => trainingWorker;
export function setTrainingWorker(name: string | null): void {
  trainingWorker = name;
  API_BASE = workerBase(name);
  try { if (name) localStorage.setItem(WORKER_KEY, name); else localStorage.removeItem(WORKER_KEY); } catch { /* per-viewer convenience only */ }
}

// ── Core enums ────────────────────────────────────────────────────────────
export type TagPosition = 'prepend' | 'append' | 'replace';

/** SA3 Medium DoRA-rows. Resume preserves the saved recipe and snapshot. */
export interface StartSa3TrainingRequest {
  adapterName?: string;
  steps?: number;
  rank?: number;
  alpha?: number;
  learningRate?: number;
  duration?: number;
  seed?: number;
  checkpointEvery?: number;
  exportEvery?: number;
  resumeRun?: string;
}

export type Sa3Recipe = Required<Omit<StartSa3TrainingRequest, 'adapterName' | 'resumeRun'>>;
export interface Sa3TrainingStatus {
  available: boolean;
  backend: string;
  missing: string[];
  defaults: Sa3Recipe;
  activeJob: TrainingJobSummary | null;
  runs: Array<{
    run: string; adapterName: string; recipe: Sa3Recipe; resumable: boolean;
    published: string | null; baseSha256?: string; inferenceSha256?: string;
  }>;
}

export function getSa3TrainingStatus(id: string, opts?: TrainingReadOptions): Promise<Sa3TrainingStatus> {
  return request(`/datasets/${encodeURIComponent(id)}/sa3-train`, undefined, opts);
}

export function startSa3Training(id: string, opts: StartSa3TrainingRequest, target?: TrainingTarget): Promise<{ jobId: string }> {
  return request(`/datasets/${encodeURIComponent(id)}/sa3-train`, { method: 'POST', ...jsonBody(opts) }, target);
}

// ── HeartMuLa backbone LoRA (contracts/heartmulaTraining.ts) ──────────────

export function getHeartmulaStatus(id: string, opts?: TrainingReadOptions): Promise<HeartmulaStatusResponse> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-status`, undefined, opts);
}

export function startHeartmulaPrepare(id: string, opts: HeartmulaPrepareRequest = {}, target?: TrainingTarget): Promise<{ jobId: string }> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-prepare`, { method: 'POST', ...jsonBody(opts) }, target);
}

export function startHeartmulaTraining(id: string, opts: HeartmulaTrainRequest, target?: TrainingTarget): Promise<{ jobId: string; run: string }> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-train`, { method: 'POST', ...jsonBody(opts) }, target);
}

/** Checkpoint now and stop; the run stays resumable. */
export function requestHeartmulaCheckpoint(id: string, body: HeartmulaCheckpointNowRequest, target?: TrainingTarget): Promise<{ ok: boolean }> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-checkpoint`, { method: 'POST', ...jsonBody(body) }, target);
}

/** Takes of one run (the newest run when `run` is omitted). Audio is played from each take's server-validated `audioUrl`. */
export function getHeartmulaPreviews(id: string, run: string, opts?: TrainingReadOptions): Promise<HeartmulaPreviewListResponse> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-previews?run=${encodeURIComponent(run)}`, undefined, opts);
}

/** Render, or retry, one take at the base (step 0) or a saved checkpoint. Resolves with the refreshed list. */
export function renderHeartmulaPreview(id: string, body: HeartmulaPreviewRenderRequest, target?: TrainingTarget): Promise<HeartmulaPreviewListResponse> {
  return request(`/datasets/${encodeURIComponent(id)}/heartmula-previews/render`, { method: 'POST', ...jsonBody(body) }, target);
}

export type MergePolicy =
  | 'fill_missing'        // default: only write fields currently empty
  | 'overwrite_caption'
  | 'overwrite_lyrics'
  | 'overwrite_all';

export type TrainingJobKind =
  | 'label' | 'enhance-genius' | 'enhance-caption' | 'enhance-yue2-caption' | 'normalise-lyrics' | 'build'
  | 'preprocess' | 'train-lm' | 'train-dit' | 'sa3-train'
  // HeartMuLa backbone LoRA; both GPU-lane and engine-stopping.
  | 'heartmula-prepare' | 'heartmula-train'
  | 'audition' | 'lm-calibrate' | 'dit-calibrate'
  // MiniMax-Music3. Both GPU-lane and engine-stopping — an MM3 training step
  // peaks at 31.7 GB of a 32 GB card.
  | 'mm3-codes' | 'mm3-train-lm'
  // YuE2 NAR LoRA. Both GPU-lane and engine-stopping: preprocess holds a 3.7 GB
  // encode buffer on top of the VAE, training peaks at 19.6 GB at rank 256.
  | 'yue2-preprocess' | 'yue2-nar-train'
  // YuE2 AR LoRA — the composer half, the one that carries artist likeness. It
  // needs two more cache stages on top of `yue2-preprocess`, both of which
  // rewrite the same manifest: 'yue2-tokenize' (codec_ids, what the next-token
  // loss is scored on) and 'yue2-align' (cursor_words, what --cursor-weight
  // reads). Each spawns ace-train, so each owns the card.
  | 'yue2-tokenize' | 'yue2-stems' | 'yue2-align' | 'yue2-ar-train' | 'yue2-sheet'
  | 'yue2-joint-train' | 'yue2-prepare-aitk'
  // Optimise phase: the base model's loss on every prepared song.
  | 'yue2-base-loss';

export type TrainingJobStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled';

// ─── MiniMax-Music3 training (mirrors server types.ts) ────────────────────

/** GET /api/training/datasets/:id/mm3 */
export type Mm3PresetName = 'fast' | 'balanced' | 'thorough';
export interface Mm3Preset { steps: number; lr: number; maxFrames: number; prefixFrames: number; prefixChunk: number }

export interface Mm3Status {
  codesDir: string;
  /** How many .codes files the cache holds (0 = never exported). */
  codes: number;
  /** Same, for the cover-laundered sibling cache. */
  codesLaundered?: number;
  /** Which encoder produced them, from codes.json ('' = unknown). */
  encoder: string;
  /** Per-stage, because the stages need different files. Non-empty = disable. */
  missingForCodes: string[];
  missingForLaunder?: string[];
  missingForTrain: string[];
  /** Bases actually installed, best fidelity first. The picker offers only
   *  these — listing a file that is not there moves the failure to spawn time. */
  bases: Mm3BaseInfo[];
  /** The card, from the engine's own reading. 0 = UNKNOWN (engine down or
   *  CPU-only), which must render as a greyed-out estimate rather than as a
   *  "will not fit" warning on a machine that would fit it fine. */
  gpuTotalMb: number;
  /** Base AND rank that fit this card, best fidelity first. Rank is included
   *  because on a 16 GB card nothing fits at the default rank 256, so a base
   *  alone would be advice the user cannot act on. */
  recommended: Mm3Recommendation;
  /** Coefficients for estimateMm3PeakMb below, so the form can re-estimate as
   *  rank and crop length move without carrying its own copy of measurements
   *  taken server-side. */
  vramModel: Mm3VramModel;
  /** previewEverySteps rides along so the form can default the preview cadence
   *  to the checkpoint cadence without hardcoding a second copy of it. */
  defaults: Mm3TrainLmRequest & { maxFrames: number; cropMode: string;
                                  previewEverySteps?: number;
                                  previewEveryMinutes?: number };
  /** Named recipes the form offers (2026-09-07): each a set of overrides on
   *  `defaults`. Absent on an older server, in which case the form shows no
   *  preset row and behaves as before. */
  presets?: Record<Mm3PresetName, Mm3Preset>;
  defaultPreset?: Mm3PresetName;
  /** Datasets usable as a prior-preservation corpus: they have RVQ codes and
   *  are not this one. Absent on an older server. */
  regCandidates?: Array<{ id: string; name: string; songs: number }>;
  /** Whether vramModel.flash carries a real measurement. False on every
   *  server today — see MM3_VRAM_MODEL.flash. The card must show a "pending
   *  measurement" caveat next to a flash estimate, never present it as
   *  calibrated, while this is false. Absent on an older server = false. */
  flashVramCalibrated?: boolean;
  /** Which GGML backend the engine build beside the server ships, read off the
   *  backend library on disk ('unknown' when it cannot be read). */
  engineBackend?: 'cuda' | 'hip' | 'vulkan' | 'metal' | 'cpu' | 'unknown';
  /** Whether `--attn flash` can run on that build at all. The fused
   *  attention-training op is CUDA + CPU only, so a Vulkan (AMD/Intel) or Metal
   *  engine refuses to start under flash — the form must grey the checkbox out
   *  rather than offer a setting that cannot launch (#149). Absent on an older
   *  server, which the form treats as "supported", exactly as before. */
  flashSupported?: boolean;
  /** Usable rows for the preview-song picker (Mm3TrainCard's select, default
   *  = auto). Empty when the dataset has no codes cache yet. */
  previewSongs?: Array<{
    id: string; filename: string; durationS: number; lyricsChars: number;
    usableLyrics: boolean; held: boolean;
  }>;
}

/** One installed base. `quality` and `lossDelta` are MEASURED against f16 on an
 *  identical seed and crop — see MM3_BASE_FACTS in services/training/mm3Train.ts.
 *  `lossDelta` null means "not measured", not "no difference". */
export interface Mm3BaseInfo {
  id: string;
  file: string;
  bytes: number;
  lossDelta: number | null;
  quality: 'reference' | 'excellent' | 'good' | 'fair' | 'poor';
  /** Measured excess over the fitted model — add it to any local estimate. */
  extraMb: number;
  peakMb: number;
}

export interface Mm3Recommendation {
  base: string;
  rank: number;
  /** Nothing in the catalogue fits this card at any rank on the ladder, so the
   *  values above are a best effort rather than a promise. */
  overBudget: boolean;
}

export interface Mm3VramModel {
  loadedOverheadMb: number;
  perRankMb: number;
  /** AdamW's second momentum buffer. Optional: an older server does not send it. */
  adamwPerRankMb?: number;
  perTokenMb: number;
  /** Quadratic sequence term (attention scores). Optional for the same reason. */
  perTokenSqMb?: number;
  promptTokens: number;
  constMb: number;
  /** Frozen KV prefix, MB per stored column. Optional: an older server does not
   *  send it, and without it a prefix estimate is simply 0. */
  prefixMbPerColumn?: number;
  /** Flash-attention's own coefficients, once measured. null/absent = not
   *  measured yet — estimateMm3PeakMb then falls back to the exact-mode
   *  quadratic term instead of guessing a saving. See MM3_VRAM_MODEL.flash. */
  flash?: { perTokenSqMb: number; perTokenMb?: number; constMb?: number } | null;
  /** Extra MB for Fast/Fastest precision on a non-BF16 base (the BF16 weight
   *  stage). Optional: an older server does not send it. */
  bf16StageMb?: number;
}

/** Whether `m.flash` carries a real measurement. False for any server that
 *  has not fitted one yet — the card should show a "pending measurement"
 *  caveat next to the estimate rather than presenting it as calibrated. */
export function mm3FlashVramCalibrated(m: Mm3VramModel): boolean {
  return !!m.flash;
}

/** Peak VRAM in MB. The coefficients come from the server, which fitted them to
 *  measured configurations; this is only the arithmetic. */
/** Extra peak from a frozen KV prefix, MB. Linear, which is the whole point:
 *  the quadratic term above is the backward retaining attention scores, and a
 *  prefix has no backward. Mirrors estimateMm3PrefixMb server-side. */
export function estimateMm3PrefixMb(prefixFrames: number, maxFrames: number, m: Mm3VramModel,
                                    chunk = 256): number {
  if (!(prefixFrames > 0) || !m.prefixMbPerColumn) return 0;
  const qMax = m.promptTokens + prefixFrames;
  const sMax = m.promptTokens + maxFrames + 1;   // +1: the window's lead frame
  const w    = Math.max(sMax, chunk);
  const mask = (qMax + w) * w * 4 / 1048576;
  return Math.round(m.prefixMbPerColumn * (qMax + sMax + chunk) + mask);
}

export function estimateMm3PeakMb(baseBytes: number, rank: number, maxFrames: number,
                                  m: Mm3VramModel,
                                  optimizer: 'muon' | 'adamw' | 'prodigy' = 'adamw',
                                  prefixFrames = 0, prefixChunk = 256,
                                  attn: 'exact' | 'flash' = 'exact'): number {
  const loaded  = baseBytes / 1048576 + m.loadedOverheadMb;
  const S       = m.promptTokens + Math.max(0, maxFrames);
  // The S term is QUADRATIC — the backward retains [S, S, heads] attention
  // scores for the live checkpoint segment. Older coefficients had only the
  // linear part, which was exact around S ~ 2642 and 6 GB low at S ~ 5238.
  // Muon one momentum buffer, AdamW two, Prodigy four (m, v, s, x0). Each extra
  // buffer is one adamwPerRankMb. Measured at rank 128: 14.2 / 17.5 / 20.2 GB.
  const extraBuffers = optimizer === 'adamw' ? 1 : optimizer === 'prodigy' ? 3 : 0;
  const perRank = m.perRankMb + extraBuffers * (m.adamwPerRankMb ?? 0);
  // 'flash' with no calibrated m.flash falls back to the exact-mode term —
  // see MM3_VRAM_MODEL.flash server-side. Never invent a saving.
  if (attn === 'flash' && m.flash) {
    // Calibrated flash curve (2026-09-11): linear in S on its own floor. Mirrors the server.
    const lin = (m.flash.perTokenMb ?? m.perTokenMb) * S;
    return Math.round(loaded + perRank * rank + lin + m.flash.perTokenSqMb * S * S + m.constMb
                      + (m.flash.constMb ?? 0) + estimateMm3PrefixMb(prefixFrames, maxFrames, m, prefixChunk));
  }
  const sq      = (m.perTokenSqMb ?? 0) * S * S;
  return Math.round(loaded + perRank * rank + m.perTokenMb * S + sq + m.constMb
                    + estimateMm3PrefixMb(prefixFrames, maxFrames, m, prefixChunk));
}

export interface Mm3CodesRequest {
  maxDuration?: number;
  /** Cover-launder the codes (rec7 states -> flow render -> champion encode).
   *  Writes to a separate cache; off = the standard export, unchanged. */
  launder?: boolean;
  /** Clear the dataset's codes cache before the job. */
  force?: boolean;
  /** Only tracks whose name contains this text. */
  only?: string;
  /** Cap on tracks encoded; 0/absent = all. */
  limit?: number;
}

/** Every field optional: omitted means the validated recipe, which lives
 *  server-side in services/training/mm3Train.ts and nowhere else. */
export interface Mm3TrainLmRequest {
  /** Named recipe laid under the fields by the route (fast / balanced / thorough). */
  preset?: Mm3PresetName;
  /** Train on the cover-laundered codes cache instead of the standard one.
   *  Requires a laundered export; absent/false = the standard cache. */
  launder?: boolean;
  rank?: number;
  alpha?: number;
  lr?: number;
  steps?: number;
  saveEvery?: number;
  keepResumeState?: boolean;
  /** Repoint linked Lyric Studio album presets at the final checkpoint (default true). */
  updateLinkedPresets?: boolean;
  /** Tracks longer than the window: exclude (default) or crop. */
  longTracks?: 'exclude' | 'crop';
  warmup?: number;
  /** Share of steps trained without lyrics; 0 = never. */
  lyricsDropout?: number;
  /** Where the LR decay ends, as a fraction of the peak. */
  lrEndFrac?: number;
  gradAccum?: number;
  seed?: number;
  maxFrames?: number;
  cropMode?: 'random' | 'beginning' | 'structured';
  cropStartFrac?: number;
  cropEndFrac?: number;
  cropStartTiles?: number;
  /** Acoustic loss through the frozen depth decoder; 0 = old objective (A/B only). */
  depthLossWeight?: number;
  depthLossFrames?: number;
  optimizer?: 'muon' | 'adamw' | 'prodigy';
  adapterType?: 'lora' | 'lokr';
  lokrFactor?: number;
  lokrDim?: number;
  lokrAlpha?: number;
  muonLrScale?: number;
  /** Any installed base id ('f16', 'q8_0', 'Q4_K_M', ...). All of them train:
   *  the frozen base is dequantized in-graph per matmul, so only its VRAM and
   *  its fidelity differ, not the mechanism. Validated server-side against what
   *  is on disk. */
  basePrecision?: string;
  /** Fraction of songs withheld for evaluation. 0 disables it, and then the
   *  training loss is the only signal — which cannot tell learning from
   *  memorising. */
  holdout?: number;
  evalEvery?: number;
  trigger?: string;
  /** Prepend `<trigger>, ` to every training caption at prompt assembly, which
   *  is what actually TRAINS the trigger. Default true.
   *
   *  It used to be impossible: `trigger` was recorded in the adapter sidecar and
   *  nothing put it in the prompt, so unless the captions already contained it
   *  the word was never learned. The first album C run shipped that way — 14 MOSS
   *  captions, none containing `albumC` — and rendering with the trigger
   *  then bolted an UNSEEN token sequence onto an in-distribution prompt. It
   *  measurably hurt: the same checkpoint sounded better with the trigger
   *  removed, and tolerated full adapter strength instead of half.
   *
   *  Captions on disk are untouched; the injection happens in memory. */
  triggerPrepend?: boolean;
  /** `song` (default) presents each crop at its TRUE position in the track.
   *  `zero` is the pre-2026-08-23 convention where every crop claimed to be the
   *  song's opening — a train/inference mismatch, since generation always
   *  starts at frame 0. Kept only to reproduce an older run. */
  cropAnchor?: 'song' | 'zero';
  /** Frames of no-grad history in front of each crop. 0 = off. Needs 'song'. */
  prefixFrames?: number;
  prefixChunk?: number;
  prefixSelftest?: boolean;
  /** Mid-run audio previews. Both cadence fields zero = off. */
  preview?: Mm3PreviewOptions;
  /** Prior preservation. Omitted, or no datasetId, = off. */
  regularisation?: Mm3RegularisationOptions;
  /** Which question the run answers. 'steps' runs a fixed number of them.
   *  'loss' runs until the loss reaches `targetLoss` — with `steps` demoted to
   *  a CAP, so a target that never arrives still ends the run. */
  stopMode?: 'steps' | 'loss';
  targetLoss?: number;
  /** 'train' is the mean of the last `targetLossEpochs` completed passes over
   *  the dataset and is always available. 'eval' is the held-out loss — the
   *  number that distinguishes learning from memorising — and needs holdout +
   *  evalEvery. */
  targetLossMetric?: 'train' | 'eval';
  targetLossEpochs?: number;
  /** Attention backend. 'flash' needs the mm3-lm-train --attn port (2026-09-05
   *  flag-contract work); on an engine that predates it the run is refused, not
   *  silently trained as 'exact'. */
  attnBackend?: 'exact' | 'flash';
  /** 'full' (default, FP32) | 'fast' (--weights bf16) | 'fastest' (also
   *  --attn flash-bf16 when attention is flash). */
  trainPrecision?: 'full' | 'fast' | 'fastest';
  /** LoRA-family parameterizations (2026-09-05). LoKr-incompatible and
   *  mutually exclusive with each other — see DitMethod in TrainDitForm.tsx
   *  for the same shape on the DiT trainer. */
  rslora?: boolean;
  dora?: boolean;
  hira?: boolean;
  loha?: boolean;
  pissa?: boolean;
  hotPizza?: boolean;              // PiSSA with the rank mask on the principal component (implies pissa)
  hra?: boolean;
  loraPlusRatio?: number;
  /** Soft prompt. '' or absent = no token. */
  artistToken?: string;
  artistTokenK?: number;
  artistTokenLr?: number;
  /** Trainable per-layer K/V prefix. 0/absent = off. NOT prefixFrames above —
   *  that one is the frozen real-audio history prefix, a different mechanism. */
  prefixN?: number;
}

// -- previous runs, and continuing one ---------------------------------------

export interface Mm3RunCheckpoint {
  step: number;
  name: string;
  dir: string;
  loss?: number;
}

export interface Mm3RunSummary {
  runName: string;
  dir: string;
  datasetId?: string;
  datasetName?: string;
  startedAt?: number;
  updatedAt: number;
  /** How many times this directory has been trained into. >1 = resumed. */
  launches: number;
  /** The step cap the last launch was given. */
  configuredSteps: number;
  lastStep: number;
  lastLoss?: number;
  outcome: 'completed' | 'target-reached' | 'halted' | 'failed' | 'unknown';
  failure?: string;
  checkpoints: Mm3RunCheckpoint[];
  best?: { step: number; loss: number };
  targetLoss?: number;
  targetLossMetric?: string;
  /** Absent = this run cannot be continued (no saved optimizer state). */
  resume?: {
    step: number;
    /** 'final' = saved on a clean exit, so continuing loses nothing. 'pause' =
     *  saved at a preview point the run then carried on past. */
    reason: 'pause' | 'final';
    savedAt: number;
    statePath: string;
    /** Steps that would be retrained, because the state is behind the last one
     *  the run reached. */
    behindBy: number;
    rank: number;
    alpha: number;
    optimizer: string;
    adapterType: string;
    samples: number;
    holdout: number;
    bestEval?: number;
  };
  /** 'manifest' = the run's own recorded recipe. 'log' = reconstructed from its
   *  training log, with today's defaults filling what the log does not carry. */
  optionsSource: 'manifest' | 'log' | 'none';
  sizeBytes: number;
  running?: boolean;
  /** The worker this run was mirrored from; null = trained here. */
  origin?: string | null;
}

export interface Mm3ResumeRequest {
  runName: string;
  /** Steps to add on top of where the state sits. Ignored if `steps` is set. */
  addSteps?: number;
  /** The new total cap, absolute. */
  steps?: number;
  saveEvery?: number;
  stopMode?: 'steps' | 'loss';
  targetLoss?: number;
  targetLossMetric?: 'train' | 'eval';
  targetLossEpochs?: number;
  preview?: Mm3PreviewOptions;
}

/** Prior preservation: some steps train against the FROZEN BASE MODEL'S OWN
 *  predictions on an unrelated corpus, so the adapter is punished for changing
 *  its mind about material that has nothing to do with the artist. */
export interface Mm3RegularisationOptions {
  datasetId: string;
  /** Every Nth step. 3 = one prior step per two style steps. */
  every?: number;
  /** Classes kept per position. Measured coverage of the base's probability
   *  mass: 64 -> 89.6%, 128 -> 94.1%, 256 -> 97.0%. */
  topK?: number;
}

/** Mid-run audio previews. Each preview point pauses training for roughly a
 *  minute: the trainer must leave the card entirely for the render (it holds
 *  ~22.6 GB of a 32.6 GB card and a warm MM3 stack is another 11.8 GB), so it
 *  saves its optimizer state, exits, and is relaunched with --resume. */
export interface Mm3PreviewOptions {
  everySteps?: number;
  everyMinutes?: number;
  seconds?: number;
  seed?: number;
  /** Blank = auto-pick: the first held-out song with real lyrics (not an
   *  "[Instrumental]" interlude) and, when the manifest carries a duration,
   *  at least 60s of it — see planMm3Previews / pickPreviewSong server-side. */
  caption?: string;
  lyrics?: string;
  /** Explicit song id (dataset.json row id) to preview, in place of the
   *  auto-pick. '' / absent = auto. Resolved server-side into caption/lyrics
   *  through the same path a manual override takes. */
  previewSongId?: string;
  control?: boolean;
  controlCaption?: string;
  baseline?: boolean;
  /** Adapter MLP scale for the preview render, independent of the scale
   *  generation uses. Defaults to 0.65 server-side. */
  scaleMlp?: number;
  scaleAttn?: number;
}

/** One rendered preview; the audio is at
 *  GET /api/training/mm3/preview?run=<run>&file=<file>. */
export interface TrainingPreview {
  id: string;
  step: number;
  totalSteps: number;
  kind: 'artist' | 'control';
  base: boolean;
  file: string;
  seconds: number;
  seed: number;
  caption: string;
  loss?: number;
  bytes: number;
  ms: number;
  /** Training pause around this take, ms; arrives in a second frame once training resumes. */
  pauseMs?: number;
  ts: number;
}

// ─── YuE2 NAR LoRA training (mirrors services/training/yue2Train.ts) ──────
//
// A second trainer pair, not a variant of the MM3 one: `yue2-preprocess` turns
// a FOLDER of audio into cached VAE latents, and `yue2-nar-train` trains a LoRA
// on the frozen NAR half from that cache's manifest. Neither reads dataset.json,
// so neither takes a dataset manifest, codes directory or tensor cache — which
// is why none of the Mm3* shapes above are reused.
//
// Every default and every coefficient below arrives from the server; nothing in
// the UI carries its own copy of a measurement.

export type Yue2NarTarget = 'nar_attn' | 'nar_attn_mlp' | 'nar_attn_mlp_proj';
/** Mirrors the server's own union (services/training/yue2Train.ts). 'ace' was
 *  missing here, so the one mode the AR half requires could not be typed, let
 *  alone offered: it parses the ACE sidecar into its fields and carries the
 *  caption AND the lyrics into the manifest, which is what the aligner reads. */
export type Yue2CaptionMode = 'ace' | 'yue2' | 'txt' | 'default' | 'none';
export type Yue2VaeVariant = 'standard' | 'legacy';
export type Yue2PresetName = 'fast' | 'balanced' | 'thorough';

/** What `yue2_preprocess.json` says it holds. */
export interface Yue2CacheSummary {
  sources: number;
  clips: number;
  clipFrames: number;
  captionMode: string;
  totalAudioSec: number;
  skipped: number;
  failed: number;
  /** null = cut before loudness normalization (2026-09-23). */
  loudnessLufs?: number | null;
}

/** An installed `yue2-lm-*.gguf`. DELIBERATELY NOT a quality ladder like
 *  Mm3BaseInfo: no YuE2 quant other than bf16 has been trained on, and
 *  `proven` marks the one that has rather than inventing a ranking. */
export interface Yue2BaseInfo {
  id: string;
  file: string;
  bytes: number;
  peakMb: number;
  proven: boolean;
}

/** Coefficients for estimateYue2PeakMb, fitted to two measured anchors
 *  (rank 128 -> 17.0 GB, rank 256 -> 19.6 GB, bf16 base included in both). */
export interface Yue2VramModel {
  optimizerBufferPerRankMb: number;
  perRankMb: number;
  constMb: number;
  fallbackBaseMb: number;
  /** The preprocess encode compute buffer — 3.7 GB measured. */
  encodeComputeMb: number;
  /** Measured seconds per optimizer step at those anchors. */
  secondsPerStep: number;
}

/** The measured recipe, shipped rather than duplicated client-side. */
export interface Yue2OptimOptions {
  /** 'adamw-lm' and `cautious` are joint-trainer only (Yue2OptimizerFields
   *  shows them under `joint`); the legacy trainers reject both. */
  optimizer: 'adamw' | 'adamw-lm' | 'prodigy' | 'muon';
  prodigyD0: number;
  muonLrScale: number;
  muonNsSteps: number;
  cautious?: boolean;
}

export interface Yue2Defaults extends Yue2OptimOptions {
  lmType: string;
  vaeVariant: Yue2VaeVariant;
  rank: number;
  alpha: number;
  target: Yue2NarTarget;
  lr: number;
  lrScheduler: 'cosine' | 'constant';
  warmup: number;
  steps: number;
  saveEvery: number;
  gradAccum: number;
  maxGradNorm: number;
  weightDecay: number;
  captionDropout: number;
  /** See Yue2ArDefaults.abcDropout — same meaning, NAR-half prefix. */
  abcDropout: number;
  tSampling: 'logit-normal' | 'uniform';
  seed: number;
  kvCache: number;
  clipBlock: number;
  logEvery: number;
  /** The engine deletes its resume state on a clean export. Reported, not
   *  offered — there is no server-side way to keep it. */
  deletesResumeStateOnFinish: boolean;
  clipSeconds: number;
  captionMode: Yue2CaptionMode;
  defaultCaption: string;
  decode: 'auto' | 'ffmpeg';
  tileFrames: number;
  haloFrames: number;
}

/** GET /api/training/datasets/:id/yue2 */
export interface Yue2Status {
  latentsDir: string;
  manifestPath: string;
  /** Null = nothing encoded yet. */
  cache: Yue2CacheSummary | null;
  sourceDir: string;
  recursive: boolean;
  /** What `yue2-preprocess`'s FLAT scan sees. Can legitimately differ from
   *  `datasetSamples` (subfolders, exclusions, .opus/.aac) and the card shows
   *  both rather than picking one. */
  scannableFiles: number;
  unsupportedFiles: number;
  filesNeedingFfmpeg: number;
  datasetSamples: number;
  datasetExcluded: number;
  ffmpeg: boolean;
  missingForPreprocess: string[];
  missingForTrain: string[];
  bases: Yue2BaseInfo[];
  vaeFile: string;
  /** 0 = UNKNOWN (engine down or CPU-only), never "no VRAM". */
  gpuTotalMb: number;
  preprocessPeakMb: number;
  vramModel: Yue2VramModel;
  /** How many scanned tracks came with a sidecar claiming a caption / a lyric
   *  sheet. The caption-mode default follows these rather than a constant. */
  sidecarsWithCaption?: number;
  sidecarsWithLyrics?: number;
  /** Tracks with a `<stem>.yue2.txt` planner caption beside them. */
  sidecarsWithYue2?: number;
  defaults: Yue2Defaults;
  presets: Record<Yue2PresetName, { steps: number; saveEvery: number }>;
  defaultPreset: Yue2PresetName;
  targetTensors: Record<Yue2NarTarget, number>;
  /** The dataset's own trigger word, which the trainer defaults to. */
  trigger: string;
  /** Weights-licence notice, verbatim from the backend module. Rendered as
   *  sent — never truncated, reworded or paraphrased. */
  license: string;
}

/** Peak VRAM in MB for a training configuration. Linear in rank, not quadratic
 *  in sequence length like MM3's: clip length is fixed by the manifest and the
 *  AR prefix is cached, so nothing scales with a crop the user can drag. */
export function estimateYue2PeakMb(baseBytes: number, rank: number, m: Yue2VramModel, optimizer: Yue2OptimOptions['optimizer'] = 'prodigy'): number {
  const loaded = baseBytes > 0 ? baseBytes / 1048576 : m.fallbackBaseMb;
  const extra = optimizer === 'prodigy' ? 2 * m.optimizerBufferPerRankMb : 0;
  return Math.round(loaded + (m.perRankMb + extra) * Math.max(0, rank) + m.constMb);
}

/** POST /api/training/datasets/:id/yue2-preprocess */
export interface Yue2PreprocessRequest {
  vaeVariant?: Yue2VaeVariant;
  clipSeconds?: number;
  captionMode?: Yue2CaptionMode;
  defaultCaption?: string;
  decode?: 'auto' | 'ffmpeg';
  tileFrames?: number;
  haloFrames?: number;
  only?: string;
  limit?: number;
  /** Re-cut an existing manifest at a different clip length. Cheap: the cached
   *  latents themselves are clip-length independent. */
  force?: boolean;
  /** `captionMode: 'txt'` is refused without this — the .txt beside each track
   *  is the ACE sidecar, and it is read raw and whole. */
  acknowledgeSidecarFormat?: boolean;
}

/** POST /api/training/datasets/:id/yue2-train */
export interface Yue2TrainRequest extends Partial<Yue2OptimOptions> {
  /** Informational: the route lays a named preset UNDER the fields below, so
   *  sending both trains the preset with those overrides. */
  preset?: Yue2PresetName;
  lmType?: string;
  trigger?: string;
  allowNoTrigger?: boolean;
  rank?: number;
  alpha?: number;
  target?: Yue2NarTarget;
  lr?: number;
  lrScheduler?: 'cosine' | 'constant';
  steps?: number;
  warmup?: number;
  saveEvery?: number;
  logEvery?: number;
  gradAccum?: number;
  maxGradNorm?: number;
  weightDecay?: number;
  captionDropout?: number;
  /** See Yue2ArDefaults.abcDropout — same meaning, NAR-half prefix. */
  abcDropout?: number;
  tSampling?: 'logit-normal' | 'uniform';
  seed?: number;
  kvCache?: number;
  clipBlock?: number;
}

export interface Yue2JointTrainRequest extends Partial<Yue2OptimOptions> {
  trainingMethod: 'aitk';
  /** 'convrot' or a yue2-lm GGUF id ('bf16', 'Q4_K_M', ...); '' = the server's default. */
  base?: string;
  /** Re-caption tracks with no .yue2.txt from the audio before training
   *  (ACE + MM3 + YuE2 sidecars). false = off; absent = on, default provider. */
  autoCaption?: false | { provider: 'gemini' | 'moss'; model?: string };
  /** Dataset-Calibrated Training (base-matched, new runs only): the server
   *  sizes steps and the default checkpoint interval to the album's minutes. Absent = off. */
  calibrated?: boolean;
  /** Scale the built-in preset interval when calibrating a fresh run. */
  saveEveryIsDefault?: boolean;
  autoPrepare?: boolean;
  preparation?: Partial<Yue2AitkPrepareRequest>;
  checkpoint: string;
  dataset: string;
  output: string;
  steps: number;
  saveEvery: number;
  seed: number;
  device: string;
  /** Physical NVIDIA GPU for this job; omitted follows Settings. */
  gpuUuid?: string;
  resume?: string;
  resumeRunId?: string;
  resumeStep?: number;
  /** LoRA rank / alpha. Engine defaults are 32 / 32.0. Under 'lokr', rank is
   *  unused and alpha is the LoKr alpha (engine default = lokrDim, scale 1). */
  rank?: number;
  alpha?: number;
  /** 'lora' (default), 'lokr' (kron-factor sites) or 'dora' (LoRA pairs plus a
   *  learned magnitude per output row). Engine defaults for LoKr are dim 32 /
   *  factor 8; the DiT's 512/6 is a trap at YuE2's dims. */
  adapterType?: 'lora' | 'lokr' | 'dora';
  lokrDim?: number;
  lokrFactor?: number;
  /** 'loss' trains until the windowed composite loss reaches targetLoss;
   *  'kl' until the planner's trailing AR KL to base reaches targetKl. steps
   *  stays the cap either way. */
  stopMode?: 'steps' | 'loss' | 'kl';
  targetLoss?: number;
  targetKl?: number;
  /** Optional lyric-timing objective. Omitted by older callers; native joint
   *  training defaults this to enabled for new configurations. */
  lyricTiming?: boolean;
  cursorWeight?: number;
  alignmentEnabled?: boolean;
  preview?: Yue2JointPreviewOptions;
  /** Advanced (optional — undefined means the engine default). AdamW learning
   *  rate and weight decay; the planner's KL anchor to the base model; the
   *  chance a lead-sheet example trains without its sheet; and the planner's
   *  learning rate as a multiple of `lr` (AdamW only). */
  lr?: number;
  weightDecay?: number;
  klWeight?: number;
  abcDropout?: number;
  captionDropout?: number;
  plannerLrScale?: number;
  narLrScale?: number;
  targetKlMode?: 'mean' | 'trend';
  /** KL stop: freeze the planner at its KL target, then train the decoder
   *  alone for this many more steps. 0/absent = stop at the KL. */
  narExtraSteps?: number;
  /** Held-out planner gate (GH #316); absent = off. Needs narExtraSteps above 0.
   *  holdoutIds is filled in at Start from the preview, never stored in the form. */
  plannerGate?: { every?: number; minEpochs?: number; patience?: number; epsilon?: number; evalSeed?: number; holdoutIds?: string[] };
  /** false keeps the engine running during training so generation stays
   *  available; both then share the GPU. Absent/true stops it (the default). */
  stopEngine?: boolean;
  /** Spike guard: skip updates whose gradient norm exceeds spikeFactor x the
   *  recent median (0 = off); spikeStop skips within spikeStopWindow steps
   *  end the run on the last pre-spike weights (0 = never). */
  spikeFactor?: number;
  spikeStop?: number;
  spikeStopWindow?: number;
  /** Decoder stop: with the planner frozen, end the run when the
   *  reconstruction meter improves by less than reconStop (fraction) over
   *  reconStopWindow checkpoints. 0 = train to the cap. */
  reconStop?: number;
  reconStopWindow?: number;
  /** Learning-rate schedule (LmOptim optimizers); absent = cosine. */
  lrSchedule?: 'cosine' | 'cosine-floor' | 'constant' | 'linear' | 'wsd' | 'sgdr';
  lrFloor?: number;
  lrDecaySteps?: number;
  lrDecayShape?: 'linear' | 'cosine';
  /** wsd + KL stop: act at once if the KL passes the target by this during the tail (engine default 0.1; 0 = off). */
  klOvershootMargin?: number;
  lrCycleSteps?: number;
  lrCycleMult?: number;
  /** Decoder training window in frames; 1500 default, 0 = whole song. */
  narCropFrames?: number;
  /** Planner training window: first N frames; 0/absent = whole song. */
  arCropFrames?: number;
  /** Decoder stop by value: a checkpoint at or under this reconstruction ends the run. */
  reconTarget?: number;
  /** Refinement pass (with resumeRunId/resumeStep): the planner stays frozen,
   *  the decoder trains on from the run's end at `saveEvery` spacing, and
   *  the reconstruction stop restarts its window. */
  refine?: boolean;
  /** Planner refinement (with resumeRunId/resumeStep): both halves train on
   *  to the KL ceiling `targetKl`, a rung checkpoint every klCheckpointEvery. */
  refinePlanner?: boolean;
  klCheckpointEvery?: number;
  /** Planner refinement: learning rate as a fraction of the source run's (default 0.3). */
  refineLrScale?: number;
  /** Main run: when it completes, the server starts a planner refinement of it. */
  autoRefine?: boolean;
  /** Further decoder training only: a checkpoint is kept when reconstruction
   *  has dropped by at least this since the last kept one. */
  reconKeepDelta?: number;
  /** Training method. Absent/'tuned' = the recipe every run before 2026-09-27
   *  used. 'base-matched' = how the YuE2 report says the base was trained; the
   *  server forces its fixed parts (no KL anchor or stops, one rate for both
   *  halves, AdamW with the report's betas, cosine to a floor) and fills the
   *  knobs below where blank. */
  method?: 'tuned' | 'base-matched' | 'fixed-recipe';
  /** Base-matched knobs (blank = the method's default). */
  warmup?: number;
  arLossWeight?: number;
  beta1?: number;
  beta2?: number;
  arTargets?: 'tuned' | 'base';
  gradAccum?: number;
  textDropout?: number;
  lyricDropout?: number;
  bothDropout?: number;
}

export interface Yue2JointPreviewOptions {
  /** Music adapter strength for previews. The sound adapter stays at 1. */
  arScale?: number;
  enabled: boolean;
  everySteps: number;
  /** Artist takes per preview point. */
  takes?: number;
  /** Draft renders: decoder ODE steps and NAR cache ratio for previews only. */
  odeSteps?: number;
  narCacheRatio?: number;
  /** Rung previews render while training continues (needs the VRAM for both). */
  parallel?: boolean;
  /** Take 1 = this rung's plan, take 2 = the ladder's shared lead sheet. */
  sharedSheet?: boolean;
  seconds: number;
  seed: number;
  previewMaxFrames: number;
  baseline: boolean;
  control: boolean;
  previewSongId?: string;
  previewSampleId?: string;
  caption?: string;
  lyrics?: string;
  /** Absent = the dataset's newest Lyric Studio generation (falling back to
   *  the dataset's own lyrics); 'dataset' always uses the dataset's lyrics. */
  lyricsSource?: 'dataset';
}

export interface Yue2AitkCheckpointRecord {
  step: number;
  dir: string;
  loss?: number;
  /** `loss` averaged decoder-only steps (the planner was frozen): it is the
   *  decoder's flow loss, not the planner+decoder composite. */
  decoderOnly?: boolean;
  /** From meters.json: planner KL reading, decoder reconstruction, frozen. */
  kl?: number;
  recon?: number;
  frozen?: boolean;
  /** A KL-rung checkpoint of a planner refinement (previews were rendered). */
  rung?: boolean;
  adapterPath?: string;
  optimizerPath?: string;
  arPath?: string;
  narPath?: string;
  /** Which `segments/segment-NNNNNN` folder this checkpoint lives under. */
  segment?: string;
}

export interface Yue2AitkRunRecord {
  live?: boolean;
  reviewComplete?: boolean;
  resumeError?: string;
  version: 1;
  jobId: string;
  datasetId: string;
  datasetSlug: string;
  method: 'aitk';
  output: string;
  options: Record<string, unknown>;
  status: 'running' | 'done' | 'failed' | 'cancelled' | 'interrupted';
  createdAt: number;
  updatedAt: number;
  error?: string;
  checkpoints: Yue2AitkCheckpointRecord[];
  blindLabels?: Record<string, string>;
  /** Set when this run was pulled from a training worker rather than
   *  trained here. */
  origin?: { worker: string; remoteJobId: string };
}

export interface Yue2JointPreviewRecord {
  alternateTrack?: string;
  endReason?: string;
  stageEndReasons?: Record<string, string>;
  score?: { verdict: string; reason: string; bars: number; vocalShare: number; sections: string[];
    /** Legibility flags on a plan the verdict passed (riff loops, few pitches, one chord, sections short of the lyric), worst first. */
    flags?: string[] };
  /** Planner re-plan attempts behind this take's accepted seed. */
  /** `clean` (2026-09-27): the rendered plan passed the judge AND carries no
   *  legibility flags. false = every attempt was flagged or broken, and the
   *  least-flagged one was rendered anyway. Absent on older records. */
  plan?: { seed: number; accepted: boolean; clean?: boolean; attempts: Array<{ seed: number; verdict: string; reason: string; flags?: string[] }> };
  /** Composer re-plans behind this take. */
  composerReplans?: number;
  /** Shared-sheet ladders: 'own' = this rung's plan; 'shared' = the ladder's lead sheet from sheetStep. */
  sheet?: 'own' | 'shared';
  sheetStep?: number;
  /** 'fixed': the ladder's seed, the same on every rung; 'random': a fresh seed. */
  seedKind?: 'fixed' | 'random';
  id: string;
  step: number;
  kind: 'artist' | 'baseline' | 'control';
  status: 'rendering' | 'done' | 'failed';
  file?: string;
  audioUrl?: string;
  error?: string;
  seconds: number;
  seed: number;
  previewMaxFrames: number;
  createdAt: number;
  updatedAt: number;
}

export interface Yue2AitkPrepareRequest {
  legacyManifest: string;
  checkpoint: string;
  tokenizer: string;
  output: string;
  models: { vae: string; semantic: string; sheetsage: string };
  lyricTiming?: boolean;
  captionGrammar?: 'fixed-recipe';
  /** Fixed recipe only: the base id to prepare against (default bf16). */
  base?: string;
}

/** A safetensors `__metadata__` block, as the exporter wrote it. */
export interface Yue2AdapterMeta {
  format?: string;
  rank?: number;
  alpha?: number;
  targets?: string;
  steps?: number;
  clipFrames?: number;
  trigger?: string;
  baseSha?: string;
  raw: Record<string, string>;
}

/** A checkpoint is a FILE here, not a directory: `<stem>_step<N>.safetensors`
 *  for the snapshots and `<stem>.safetensors` for the final export. */
export interface Yue2RunCheckpoint {
  step: number;
  name: string;
  /** Absolute. `/yue2/select-model`'s `lm_adapter` opens the path AS GIVEN. */
  path: string;
  bytes: number;
  final: boolean;
  loss?: number;
  meta?: Yue2AdapterMeta;
}

export interface Yue2RunSummary {
  runName: string;
  dir: string;
  datasetId?: string;
  datasetName?: string;
  startedAt?: number;
  updatedAt: number;
  launches: number;
  configuredSteps: number;
  lastStep: number;
  lastLoss?: number;
  outcome: 'completed' | 'halted' | 'failed' | 'unknown';
  failure?: string;
  checkpoints: Yue2RunCheckpoint[];
  best?: { step: number; loss: number };
  trigger?: string;
  rank?: number;
  alpha?: number;
  target?: string;
  /** Present only while `yue2_nar_ckpt.bin` is still on disk, which means the
   *  run stopped BEFORE its clean finish — the engine deletes it on export. */
  resume?: {
    step: number;
    savedAt: number;
    statePath: string;
    behindBy: number;
    exactWithinBuildOnly: true;
  };
  optionsSource: 'manifest' | 'checkpoint' | 'none';
  sizeBytes: number;
  running?: boolean;
}

// ─── YuE2 AR LoRA training (the composer half) ────────────────────────────
//
// THREE CACHE STAGES, ONE MANIFEST. The NAR types above cover stage 1 only,
// because the NAR half needs nothing else. The AR half needs `yue2-tokenize`
// (codes) and `yue2-align` (cursor spans) as well, and all three stages write
// into the SAME yue2_preprocess.json — so there is one manifest path throughout
// and how far a cache has got is read off its fields, not tracked anywhere
// else. A cache built before these stages existed is a stage-1 cache.
//
// As with the NAR half, every default and every threshold below arrives from
// the server; nothing here carries its own copy of the recipe.

export type Yue2ArTarget = 'attn' | 'attn_mlp';
/** How the artist style string is built from trigger + caption. GENERATION MUST
 *  COMPOSE THE SAME STRING, which is why it is stamped into the adapter. */
export type Yue2StyleTemplate = 'upstream' | 'bare';
export type Yue2ArAttn = 'exact' | 'flash' | 'flash-f32';
export type Yue2ArLrScheduler = 'cosine' | 'constant';

/** What the manifest says about the tokenize stage. */
export interface Yue2CodecIdsStatus {
  present: boolean;
  /** Basename of the tokenizer that produced them — the one thing that
   *  identifies a partially re-tokenized cache. */
  tokenizer: string;
  createdAt: string;
  sources: number;
  /** The AR trainer reads SOURCES; a source without codes is not trainable,
   *  however many of its clips have slices. */
  sourcesWithCodes: number;
  clips: number;
  clipsWithCodes: number;
}

/** What the manifest says about the align stage. No `present` flag to mirror:
 *  the aligner stamps a path per source, so the count is the state. */
export interface Yue2CursorWordsStatus {
  model: string;
  createdAt: string;
  sources: number;
  sourcesWithCursor: number;
}

export interface Yue2TokenizeDefaults {
  decode: 'auto' | 'ffmpeg';
  only: string;
  limit: number;
  force: boolean;
}

/** What the manifest says about the lead-sheet stage. A source with
 *  `abc_error` is real coverage (a soft failure the reference itself produces
 *  on ~4% of real tracks), not a gap — so it is its own count, not folded
 *  into `sourcesWithAbc`. */
export interface Yue2AbcStatus {
  present: boolean;
  /** This TOOL's identity ("ace-train yue2-sheet <version>"), distinct from
   *  each source's own model+precision+backend tag. */
  producer: string;
  createdAt: string;
  sources: number;
  sourcesWithAbc: number;
  sourcesWithError: number;
  /** Sources where engine/src/yue2/sheetsage-repair.h's repair pass actually
   *  changed something en route to the final abc/abc_error, whichever it
   *  ended up being. */
  sourcesWithRepair: number;
}

export interface Yue2SheetDefaults {
  only: string;
  force: boolean;
  /** `--fast`: skip the exact-load precision fix. Off is the recommended
   *  setting for this offline cache stage. */
  fast: boolean;
}

/** GET /datasets/:id/yue2-sheet — one row of the Lead-sheet preview picker.
 *  `sampleId` is the same id `sampleAudioUrl` expects: this source's original
 *  audio is the existing sample-audio route, not a second endpoint. */
export interface Yue2SheetSourceStatus {
  name: string;
  /** Carries a rendered lead sheet — the picker enables these. */
  ok: boolean;
  /** Non-empty `abc_error` — a soft failure; listed with the text, disabled. */
  error: string;
  /** Non-empty `abc_repaired` — the picker marks these with an amber note,
   *  whether the source ended up `ok` or still `error`. */
  repaired: string;
  sampleId: string;
}

/** GET /datasets/:id/yue2-sheet/:name — one source's full lead-sheet row. */
export interface Yue2SheetSourceDetail {
  name: string;
  abc: string;
  abc_error: string;
  /** engine/src/yue2/sheetsage-repair.h's own short description of what it
   *  dropped en route to `abc`/`abc_error` above; "" when no repair fired. */
  abc_repaired: string;
  abc_windows: number;
  abc_producer: string;
  sampleId: string;
}

export interface Yue2AlignDefaults {
  only: string;
  limit: number;
  /** Pin the backend to CPU. The engine sets GGML_BACKEND before any context
   *  exists, so this cannot change mid-run. */
  cpu: boolean;
}

/** The settled AR recipe, proven by ear, shipped rather than duplicated
 *  client-side. NOT the NAR recipe — none of those numbers apply here. */
export interface Yue2ArDefaults extends Yue2OptimOptions {
  lmType: string;
  rank: number;
  alpha: number;
  target: Yue2ArTarget;
  styleTemplate: Yue2StyleTemplate;
  lr: number;
  lrScheduler: Yue2ArLrScheduler;
  /** The cosine HORIZON, deliberately longer than the run: a 400-step run is
   *  the head of a 3000-step curve, not a complete decay. Moving `steps`
   *  without moving this changes where on the curve the run stops. */
  schedSteps: number;
  warmup: number;
  steps: number;
  gradAccum: number;
  maxGradNorm: number;
  weightDecay: number;
  adamBeta1: number;
  adamBeta2: number;
  /** One draw per micro-step: artist song or minted regulariser song. */
  artistFrac: number;
  captionDropout: number;
  /** Needs `cursor_words`, i.e. the align stage. 0 turns the term off. */
  cursorWeight: number;
  /** Chance a source WITH a manifest `abc` (the lead-sheet stage) trains
   *  cot=off instead of cot=full this draw (cot=full w.p. 1 - abcDropout). A
   *  source with `abc_error` or neither field always trains cot=off, never
   *  entering this draw. */
  abcDropout: number;
  seed: number;
  /** Whole songs, no crops. Also what the per-layer [H,S] buffers are sized
   *  by, which makes it the VRAM lever. */
  maxLen: number;
  attn: Yue2ArAttn;
  chunk: number;
  saveEvery: number;
  ckptFrom: number;
  evalEvery: number;
  logEvery: number;
  /** Which rung to preselect. A default, not a verdict: upstream's instruction
   *  is to pick the checkpoint by ear. */
  ckptPickStep: number;
  sidecars: boolean;
}

/** GET /api/training/datasets/:id/yue2-ar */
export interface Yue2ArStatus {
  manifestPath: string;
  latentsDir: string;
  stages: {
    preprocess: {
      done: boolean;
      cache: Yue2CacheSummary | null;
      missing: string[];
      /** What the cache was built with: 'ace', 'txt', 'default' or 'none'. */
      captionMode: string;
      /** False when the cache carries no captions and no lyrics, which is the
       *  right build for a NAR-only run and useless for the AR half — the AR
       *  prefix IS the caption, and the aligner reads the manifest's lyrics. */
      captionModeOk: boolean;
      /** True for a cache cut without the YuE2 caption mode while .yue2.txt
       *  planner captions exist beside the audio: it trains on the ACE
       *  captions. The chains re-cut it. */
      captionsStale?: boolean;
    };
    tokenize: {
      /** The engine's own flag says the stage RAN; `sourcesWithCodes` says how
       *  much of the corpus it covers. A partial run is legal, so neither is
       *  folded into the other. */
      done: boolean;
      status: Yue2CodecIdsStatus | null;
      missing: string[];
      tokenizerFile: string;
      /** The chosen tokenizer and every choice with whether it is installed
       *  (absent from a server older than the choice). */
      tokenizer?: Yue2TokenizerId;
      tokenizers?: Array<{ id: Yue2TokenizerId; label: string; installed: boolean; registryId: string }>;
      defaults: Yue2TokenizeDefaults;
    };
    align: {
      done: boolean;
      status: Yue2CursorWordsStatus | null;
      missing: string[];
      alignerFile: string;
      /** Separation happens elsewhere, so the stems are an INPUT this stage
       *  does not produce — and the engine skips by name, so with no stems it
       *  aligns nothing and still reports success. */
      stemsDir: string;
      stemsReady: number;
      /** How many sources the latent cache names, i.e. how many stems a
       *  complete separation would leave. The aligner skips a source whose stem
       *  is missing without saying so, so the card needs the shortfall and not
       *  just a boolean. */
      stemsNeeded: number;
      defaults: Yue2AlignDefaults;
    };
    sheet: {
      /** Requires EVERY source to carry abc OR abc_error, not just "some do"
       *  — a source with neither is untouched and silently trains cot=off
       *  forever, the same state as before this stage existed. */
      done: boolean;
      status: Yue2AbcStatus | null;
      missing: string[];
      sheetModelFile: string;
      defaults: Yue2SheetDefaults;
    };
    train: { missing: string[] };
  };
  /** Absent is a legitimate state that needs `allowNoMinted`, not an error —
   *  but it is a bad trade, so the file names are here to be named. */
  minted: { present: boolean; manifestPath: string; dir: string; files: string[] };
  bases: Yue2BaseInfo[];
  defaults: Yue2ArDefaults;
  /** Above this the server refuses without `allowOvertrain`. */
  overtrainSteps: number;
  adapterRoot: string;
  ffmpeg: boolean;
  trigger: string;
  license: string;
}

/** POST /api/training/datasets/:id/yue2-tokenize */
export interface Yue2TokenizeRequest {
  /** Must match what preprocess used: codes and latents are only frame-aligned
   *  because both come from identically decoded samples. */
  decode?: 'auto' | 'ffmpeg';
  only?: string;
  limit?: number;
  /** Re-encode sources whose codes are already cached. Without it an already
   *  complete source is skipped, which is what makes a resumed run cheap. */
  force?: boolean;
  /** Which tokenizer makes the codes; the stored choice when absent. */
  tokenizer?: Yue2TokenizerId;
}

/** POST /api/training/datasets/:id/yue2-stems
 *
 *  Cache stage 2a: separate every source's vocals so the aligner has something
 *  to read. Its own stage rather than a step inside align because separation
 *  costs minutes a track and alignment costs seconds — a failed alignment
 *  should cost one retry, not a whole corpus of separations. */
export interface Yue2StemsRequest {
  /** SuperSep quality level, 0-3. 0 is the default and the fastest. */
  level?: number;
  /** Re-separate sources whose stem is already on disk. Without it an existing
   *  stem is kept, which is what makes a resumed run cheap. */
  force?: boolean;
}

export interface Yue2StemsResponse {
  jobId: string;
  kind: TrainingJobKind;
  stemsDir: string;
  /** Audio files found in the dataset's source folder. */
  sources: number;
  /** Stems already on disk, which a run without `force` will skip. */
  alreadyHave: number;
}

/** POST /api/training/datasets/:id/yue2-align */
export interface Yue2AlignRequest {
  /** Defaults to the dataset's own stems folder. An explicit path must exist:
   *  the engine's answer to a wrong one is to skip every source and exit 0. */
  stemsDir?: string;
  /** Also the re-run mechanism, since this stage has no `force`: name the
   *  source whose lyrics you edited. */
  only?: string;
  limit?: number;
  cpu?: boolean;
}

/** POST /api/training/datasets/:id/yue2-sheet — the seventh cache stage,
 *  "Lead sheets". Independent of tokenize/align: SheetSage2 reads a source's
 *  own audio, not its codes or cursor spans. */
export interface Yue2SheetRequest {
  only?: string;
  /** Re-transcribe sources that already carry abc/abc_error. Without it an
   *  already-done source is skipped, which is what makes a resumed run cheap
   *  — a single transcription can run minutes. */
  force?: boolean;
  fast?: boolean;
}

/** POST /api/training/datasets/:id/yue2-ar-train. No preset field: the NAR
 *  ladder belongs to the other model half and none of its numbers mean
 *  anything here. */
export interface Yue2ArTrainRequest extends Partial<Yue2OptimOptions> {
  lmType?: string;
  trigger?: string;
  allowNoTrigger?: boolean;
  styleTemplate?: Yue2StyleTemplate;
  /** Fallbacks for a source with no sidecar. */
  style?: string;
  lyrics?: string;
  sidecars?: boolean;
  target?: Yue2ArTarget;
  rank?: number;
  alpha?: number;
  lr?: number;
  lrScheduler?: Yue2ArLrScheduler;
  schedSteps?: number;
  warmup?: number;
  steps?: number;
  /** Required past `overtrainSteps`, where upstream says the model stops
   *  learning the style and starts memorising the songs. */
  allowOvertrain?: boolean;
  gradAccum?: number;
  maxGradNorm?: number;
  weightDecay?: number;
  artistFrac?: number;
  adamBeta1?: number;
  adamBeta2?: number;
  captionDropout?: number;
  attn?: Yue2ArAttn;
  maxLen?: number;
  chunk?: number;
  cursorWeight?: number;
  abcDropout?: number;
  seed?: number;
  ckptFrom?: number;
  saveEvery?: number;
  evalEvery?: number;
  logEvery?: number;
  /** Train artist-only, without the regulariser pack. The refusal it overrides
   *  is the one worth reading: the pack is the counterweight to a real defect
   *  in our semantic encoder, and it is what holds looping off. */
  allowNoMinted?: boolean;
}

export interface Yue2ArAdapterMeta extends Yue2AdapterMeta {
  styleTemplate?: string;
  /** Written only when the run trained with dropout, and it is what says the
   *  adapter can be addressed by its trigger phrase alone. */
  captionDropout?: number;
  /** Mean frames per SONG, not per crop — the AR analogue of the NAR header's
   *  `clipFrames`, which is always undefined here. */
  songFrames?: number;
}

export interface Yue2ArRunCheckpoint {
  step: number;
  name: string;
  path: string;
  bytes: number;
  final: boolean;
  loss?: number;
  meta?: Yue2ArAdapterMeta;
}

export interface Yue2ArRunSummary {
  runName: string;
  dir: string;
  datasetId?: string;
  datasetName?: string;
  startedAt?: number;
  updatedAt: number;
  launches: number;
  configuredSteps: number;
  lastStep: number;
  lastLoss?: number;
  outcome: 'completed' | 'halted' | 'failed' | 'unknown';
  failure?: string;
  checkpoints: Yue2ArRunCheckpoint[];
  best?: { step: number; loss: number };
  trigger?: string;
  rank?: number;
  alpha?: number;
  target?: string;
  /** Read off the newest checkpoint: an adapter copied out of its run still
   *  says how its prompt was built. */
  styleTemplate?: string;
  captionDropout?: number;
  /** Present only while `yue2_ar_ckpt.bin` is still on disk, which means the
   *  run stopped BEFORE its clean finish. `behindBy` is the gap the state
   *  cannot close — it is rewritten only at each checkpoint. */
  resume?: {
    step: number;
    savedAt: number;
    statePath: string;
    behindBy: number;
    exactWithinBuildOnly: true;
  };
  optionsSource: 'manifest' | 'checkpoint' | 'none';
  sizeBytes: number;
  running?: boolean;
}

export type SampleLabelStatus =
  | 'unlabeled'   // no sidecar caption
  | 'labeled'     // sidecar caption present
  | 'pending'     // queued in an active job
  | 'processing'  // currently being labeled
  | 'error';      // last label attempt failed (see `error`)

export type FieldSource = 'sidecar' | 'understand' | 'essentia' | 'beat_this' | 'sheetsage' | 'genius' | 'hf-genius' | 'lrclib' | 'flamingo' | 'llm' | 'tags' | 'filename' | 'user';

// ── Dataset ──────────────────────────────────────────────────────────────
export interface TrainingDatasetSummary {
  id: string;                 // uuid v4
  slug: string;               // filesystem-safe, unique
  name: string;
  sourceDir: string;          // absolute path to the user's audio folder
  recursive: boolean;
  customTag: string;          // trigger word; '' = none
  tagPosition: TagPosition;
  genreRatio: number;         // 0-100
  defaultArtist: string;
  defaultAlbum: string;
  defaultGenre: string;
  defaultLanguage: string;   // language the user KNOWS the corpus is in; overrides understand's guess
  sampleCount: number;
  labeledCount: number;
  excludedCount: number;
  status: 'draft' | 'labeling' | 'labeled' | 'built' | 'error';
  builtAt: string;            // ISO or ''
  datasetJsonPath: string;    // absolute path or ''
  /** Friendly album name from the tracks' embedded tags — '' when unknown. */
  albumName: string;
  createdAt: string;          // ISO
  updatedAt: string;          // ISO
  /** What the dataset has on DISK beyond its row — attached by the list and
   *  detail endpoints, absent on the bare row a PATCH echoes back. */
  assets?: DatasetAssets;
  /** Lyric Studio artist, list endpoint only. */
  artistName?: string;
}

/** One trained adapter directory found on disk. */
export interface TrainingAdapterHit {
  path: string;               // absolute adapter run dir
  kind: 'dit' | 'lm' | 'mm3-lm' | 'yue2-nar' | 'yue2-ar';
  detail: string;             // dit-<base> shorthand / LM size — display only
  trainedAt: string;          // ISO or ''
}

/** Per-dataset pipeline progress, read fresh off disk on every request. Both
 *  the ACE fields and the `mm3`/`yue2` blocks are always present on the wire —
 *  the server computes them unconditionally — so DatasetAssetChips.tsx picks
 *  which block to render off the active backend. */
export interface DatasetAssets {
  /** Verified SA3 preparation, cache, snapshots and publication. */
  sa3?: Sa3DatasetAssets;
  /** Verified HeartMuLa prepare cache and published adapter. */
  heartmula?: HeartmulaDatasetAssets;
  labeled: boolean;          // at least one caption — shared across backends
  built: boolean;             // dataset.json written — shared across backends
  tensorVariants: number;     // preprocessed variant dirs
  tensorVariantKey: string;   // newest variant, '' when none
  tensorSamples: number;      // .safetensors files in that variant
  ditBase: string;            // base the newest variant was preprocessed against
  lm: TrainingAdapterHit | null;
  dit: TrainingAdapterHit | null;
  /** MiniMax-Music3 pipeline stages. */
  mm3?: {
    codesReady: boolean;
    codesCount: number;
    lmAdapter: TrainingAdapterHit | null;
  };
  /** YuE2 pipeline stages. */
  yue2?: {
    latentsReady: boolean;
    clips: number;
    codesReady: boolean;
    cursorReady: boolean;
    narAdapter: TrainingAdapterHit | null;
    arAdapter: TrainingAdapterHit | null;
  };
}

export interface TrainingSample {
  sampleId: string;           // sha1(relPath).slice(0,16) — stable
  relPath: string;            // path relative to sourceDir, forward slashes
  audioPath: string;          // absolute, OS-native separators
  filename: string;           // basename with extension
  sidecarPath: string;        // absolute path of <stem>.txt
  sidecarExists: boolean;
  fileMissing: boolean;       // audio file no longer on disk

  // Sidecar-backed editable fields
  caption: string;
  genre: string;
  bpm: number | null;
  key: string;                // e.g. "C minor"  (sidecar key `key`)
  signature: string;          // e.g. "4/4"
  language: string;           // ISO code or ''
  isInstrumental: boolean;
  lyrics: string;
  customTag: string;          // per-sample override; '' inherits dataset tag
  repeat: number;             // >= 1
  promptOverride: string | null;

  // Studio-private (labels/<sampleId>.json)
  excluded: boolean;
  labelStatus: SampleLabelStatus;
  error: string | null;
  hasAudioCodes: boolean;
  sources: Partial<Record<'caption' | 'lyrics' | 'genre' | 'bpm' | 'key' | 'signature' | 'language', FieldSource>>;

  // Derived / read-only
  duration: number;           // seconds, 0 if unknown
  sizeBytes: number;
  tagArtist: string;          // from embedded audio tags
  tagTitle: string;
  tagAlbum: string;
  labeledAt: string;          // ISO or ''
}

export interface TrainingDatasetDetail extends TrainingDatasetSummary {
  samples: TrainingSample[];
  warnings: string[];         // e.g. "Only 6 samples — 10+ recommended"
  activeJobId: string | null;
  preprocessedVariants: number;   // subdirs of data/training/tensors/<slug> with a preprocess_meta.json
}

/** YuE2 planner caption (`<stem>.yue2.txt`) — same on-demand pair as MM3. */
export async function getSampleYue2(id: string, sampleId: string, reqOpts?: TrainingReadOptions): Promise<{ text: string }> {
  return request(`/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/yue2`, undefined, reqOpts);
}

export async function saveSampleYue2(id: string, sampleId: string, text: string, reqOpts?: TrainingTarget): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/yue2`,
    { method: 'PUT', ...jsonBody({ text }) }, reqOpts,
  );
}

// ── Jobs ─────────────────────────────────────────────────────────────────
export interface TrainingJobSummary {
  id: string;
  datasetId: string;
  kind: TrainingJobKind;
  status: TrainingJobStatus;
  total: number;
  done: number;
  failed: number;
  currentSampleId: string | null;
  phase: string;              // free-form: 'essentia' | 'understand' | 'waiting-for-engine' | 'genius' | 'llm' | 'writing' | 'build'
                              // kind==='preprocess' adds: 'engine-stop' | 'loading-models'
                              //                          | 'preprocess' | 'stats' | 'engine-restart'
                              // kind==='train-lm'   adds: 'engine-stop' | 'loading-models' | 'extract'
                              //                          | 'train' | 'export' | 'engine-restart'
                              // kind==='train-dit'  adds: 'engine-stop' | 'loading-models'
                              //                          | 'train' | 'export' | 'engine-restart'
  engineQueueDepth: number;   // # of ace-server jobs ahead of ours; 0 if unknown
  error: string | null;
  createdAt: number;          // epoch ms
  startedAt: number | null;
  finishedAt: number | null;
}

/** Statuses that never change again: `done`, `failed`, `cancelled`. Pipelines
 *  add `interrupted` and keep their own rule. Everything job-like — training
 *  jobs, worker updates — shares this one: the server ends a terminal job's
 *  stream, so a subscriber left open only reconnects and replays the buffer. */
export const TERMINAL_STATUSES: ReadonlySet<string> = new Set(['done', 'failed', 'cancelled']);

export const isTerminalStatus = (status: string | undefined): boolean =>
  status !== undefined && TERMINAL_STATUSES.has(status);

// ── Preprocess ───────────────────────────────────────────────────────────
export type PreprocessDtype   = 'f32' | 'bf16';
export type PreprocessCompat  = 'hotstep' | 'sidestep';
export type PreprocessNormalize = 'none' | 'peak';

export interface PreprocessOptions {
  /** DiT base model name from capabilities.preprocess.ditModels.
   *  Omitted → server uses capabilities.preprocess.defaultDit; if that is
   *  empty the request is rejected with 400. */
  ditModel?: string;
  vaeModel?: string;          // default capabilities.preprocess.defaultVae
  textEncoder?: string;       // default capabilities.preprocess.defaultTextEnc
  sampleIds?: string[];       // omit = every non-excluded, non-missing sample
  maxDuration?: number;       // default 240; 0 = no truncation
  normalize?: PreprocessNormalize;  // default 'peak'
  targetDb?: number;          // default -1.0
  dtype?: PreprocessDtype;    // default 'f32'
  compat?: PreprocessCompat;  // default 'hotstep'
  maxCaptionTokens?: number;  // default 256
  maxLyricTokens?: number;    // default 512
  vaeChunk?: number;          // default 384    (latent frames; ~15.4s tiles — VRAM-bounded)
  vaeOverlap?: number;        // default 64     (latent frames)
  overwrite?: boolean;        // default false
  stopEngine?: boolean;       // default TRUE — stop ace-server for the job
  outputDir?: string;         // default data/training/tensors/<slug>/<variantKey>
}

export interface PreprocessVariantStatus {
  variantKey: string;      // directory name, e.g. 'acestep-v15-base-BF16'
  modelVariant: string;    // exact DiT file name from preprocess_meta.json
  outputDir: string;       // absolute
  createdAt: string;       // ISO, '' if unknown
  compat: string;          // 'hotstep' | 'sidestep' | '' (unknown/legacy)
  dtype: string;           // 'F32' | 'BF16' | ''
  total: number;           // songs the run attempted
  processed: number;
  failed: number;
  cachedCount: number;     // .safetensors files actually present on disk
  staleCount: number;      // cached entries whose source audio size/mtime changed
  missingCount: number;    // current dataset samples with no cache entry
  bytes: number;           // total size of the variant dir
  hasChannelStats: boolean;
}

export interface PreprocessStatus {
  tensorsRoot: string;                    // data/training/tensors/<slug>
  variants: PreprocessVariantStatus[];    // newest createdAt first
}

// ── LM training ──────────────────────────────────────────────────────────
export type LmSize = '0.6B' | '1.7B' | '4B';
export type TrainLmStage = 'extract' | 'train' | 'export';

export interface TrainLmOptions {
  /** Base LM size. 4B trains through the engine's low-VRAM path (per-layer
   *  gradient checkpointing + chunked CE); 0.6B/1.7B stay on the naive path. */
  lmSize?: LmSize;                 // default '0.6B'
  /** Explicit LM GGUF name from capabilities.trainLm.lmModels. Omit to let the
   *  server pick the BF16 model matching lmSize. */
  lmModel?: string;
  /** Which preprocess variant to train from. Omit = the newest variant. */
  variantKey?: string;
  /** Adapter directory stem; final dir is `<adapterName>-<lmSize>`.
   *  Omit = the dataset slug. */
  adapterName?: string;
  targetLoss?: number;             // default 0.1;  0 disables auto-stop
  epochs?: number;                 // default 16 (hard cap)
  rank?: number;                   // default 16
  alpha?: number;                  // default 32
  /** Adapter parameterization (2026-07-30). 'lora' is the shipped path and the
   *  default. 'lokr' writes lokr_weights.safetensors in the SAME LyCORIS layout
   *  the DiT trainer writes, gated by the LK1/LK2 rungs. */
  adapterType?: 'lora' | 'lokr';   // default 'lora'
  /** Optimizer (2026-07-30). 'adamw' is the default and the shipped path.
   *  'muon' puts every 2-D parameter whose short side is >= 16 on
   *  orthogonalized-momentum updates — FOR A LoRA THE SHORT SIDE IS THE RANK,
   *  so at rank 16 every matrix qualifies and at rank 8 none would. On the DiT
   *  Muon measured 1.41x fewer epochs to target; on the LM it is unproven. */
  optimizer?: 'adamw' | 'muon' | 'prodigy';    // default 'prodigy' for both LM and DiT (Rob, 2026-09-03)
  muonLrScale?: number;            // default 20 (the DiT's measured value)
  muonNsSteps?: number;            // default 5
  lokrDim?: number;                // default 512  (adapterType==='lokr' only)
  lokrAlpha?: number;              // default 512; 0 = dim
  lokrFactor?: number;             // default 6
  lokrDecomposeBoth?: boolean;     // default true
  learningRate?: number;           // default 0.0001
  gradAccum?: number;              // default 4
  gradClip?: number;               // default 1.0;  0 disables
  warmupRatio?: number;            // default 0.05
  weightDecay?: number;            // default 0.01
  maxLen?: number;                 // default 0 = auto-fit from free VRAM
  seed?: number;                   // default 42
  lossOnCot?: boolean;             // default true
  order?: 'shuffle' | 'fixed';     // default 'shuffle'
  milestoneStep?: number;          // default 0.1;  0 disables
  milestoneKeep?: number;          // default 6
  stages?: TrainLmStage[];         // default ['extract','train','export']
  overwrite?: boolean;             // default false — re-extract every song
  stopEngine?: boolean;            // default TRUE — stop ace-server for the job
  /** Resume: continue training from this exported adapter run dir
   *  (--init-adapter). Identity hyperparams are adopted from its
   *  lm_train_log.json by the engine; contradictions are refused.
   *  'latest' = newest non-calibrated run of this adapter name, or a scratch
   *  run when there is none. OMITTING THE FIELD MEANS 'latest' (2026-08-12);
   *  send '' to force training from scratch. */
  initAdapter?: string;            // default 'latest' = resume if there is one
  /** Run the post-training calibration job (eval candidates x scales, pick
   *  under guards, bake the winner, write hot_step_eval.json).
   *  Default FALSE (2026-08-12) — only an explicit `true` runs it. */
  calibrate?: boolean;
  /** Let calibration repoint this artist's album preset(s) at the served
   *  adapter. Default TRUE. Meaningless when calibrate is false. */
  calibrateRepoint?: boolean;
  /** Per-layer gradient checkpointing + chunked CE. 'auto' (default) turns it on
   *  for 4B, and for smaller bases only when the naive path would have to skip
   *  full-song samples. */
  lowVram?: 'auto' | 'on' | 'off';   // default 'auto'
  attnHeadBlock?: number;            // default 0 = engine picks
  chunk?: number;                    // default 0 = engine default (128)
  // ── LM speed levers (2026-07-28 plan §2.4). Verbatim contract text. ──────
  /** Projection GEMM dtype. 'f32-window' is the shipped per-segment F32 weight
   *  cast (still the CLI's own default, ace-train.cpp). 'bf16' runs the
   *  projections in BF16 and rewrites the backward activation-gradient nodes;
   *  ~1.65-1.78x on the projection mix, but it changes the trained weights
   *  (BF16 gradient rounding) and requires the CUDA backend + a BF16-native
   *  base + low-VRAM (the engine forces low-VRAM mode itself). Neither of the
   *  other two is a hard fatal any more (2026-07-29): a non-CUDA backend or a
   *  non-BF16-native base each warn and fall back to 'f32-window'
   *  (lm-train-run.h) — the same graceful-fallback treatment as the DiT
   *  mirror. The SERVER default is 'bf16' (training.ts train-lm handler). */
  weights?: 'f32-window' | 'bf16';   // default 'bf16'
  /** Micro-batch size 1..8, or 'auto' (largest of {1,2,4} that fits without
   *  dropping a song). >1 forces low-VRAM mode. */
  batch?: number | 'auto';           // default 1
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'outprod' is upstream ggml's out_prod(W, transpose(grad)), which ggml-cuda
   *  implements F32-only. 'mm' emits mul_mat(cont(transpose(W)), grad) — the
   *  same shape and the same maths, but dtype-agnostic, so a BF16 weight uses
   *  BF16 tensor cores (~1.7-1.8x per layer per step on an RTX 5090). Unlike
   *  `weights` it does NOT change which quantity is computed.
   *
   *  THE LM SERVER DEFAULT IS 'outprod', unlike train-dit's 'mm': `weights:
   *  'bf16'` already reaches the same mul_mat backward by rewriting ggml's
   *  out_prod nodes in place (lm-bf16.h), and that rewrite aborts when --bwd mm
   *  leaves it nothing to rewrite. The pair is refused with a 400. */
  bwd?: 'outprod' | 'mm';            // default 'outprod' (train-dit defaults to 'mm')
  // ── Caption dropout + prior preservation (2026-09-02) ────────────────────
  /** Fraction of style steps trained with the caption dropped. 0 = off. */
  captionDropout?: number;           // default 0.3 (2026-09-03; was 0), 0..1
  // ── Parameterization + soft prompt (2026-09-04). LoRA type only. ────────
  rslora?: boolean;                  // alpha/sqrt(r) scaling
  loraPlusRatio?: number;            // B at ratio x A's LR; 1 = off
  artistToken?: string;              // absent = on, named after the adapter; '' = off
  artistTokenK?: number;             // default 32
  artistTokenLr?: number;            // default 5e-3
  prefixN?: number;                  // K/V prefix columns per layer; 0 = off
  /** Prior-preservation cadence: every Nth step regularises against an
   *  unrelated corpus instead of the artist's codes. 0 = off; >=2 when on. */
  regEvery?: number;                 // default 3 (2026-09-03; was 0 = off)
  regTopk?: number;                  // default 64
  regSongs?: number;                 // default 24
  /** 'auto' picks up to 6 other 600s-cap artists server-side; an explicit
   *  array must be absolute lm_codes.jsonl paths. */
  regCorpora?: 'auto' | string[];    // default 'auto'
  /** Prior teacher (docs/plans/lm-attr-probe/OVERNIGHT.md "Live teacher spec").
   *  'cached' is today's byte-identical top-K prior (~18% coverage of the
   *  base's code-vocabulary mass). 'live' scores every reg step against the
   *  frozen base's FULL live next-token distribution instead — 100% coverage,
   *  no cache, no K. Meaningless when regEvery is 0. */
  regTeacher?: 'cached' | 'live';     // default 'cached'
  /** Attention backend (2026-09-02, docs/plans/2026-09-02-lm-flash-attn.md
   *  Stream B) — the DiT's attnBackend ported to train-lm. 'exact' is the
   *  byte-identical graph; 'flash' routes through the fused
   *  ggml_flash_attn_train/_back kernels. Experimental and unvalidated by ear
   *  on the LM — the Training Studio checkbox ships OFF, unlike the DiT's
   *  on-by-default. Mutually exclusive with attnHeadBlock > 0 (400). */
  attnBackend?: 'exact' | 'flash' | 'flash-f32'; // default 'exact'
}

export interface TrainLmEpoch {
  epoch: number;
  loss: number;
  lr: number;
  gradNorm: number;
  ms: number;
}

export interface TrainLmStatus {
  /** '' when the dataset has no preprocessed variant at all. */
  variantKey: string;
  tensorsDir: string;              // absolute, '' if none
  /** lm_codes.jsonl */
  codesPath: string;               // absolute, '' if none
  codesExists: boolean;
  codesCount: number;              // rows in lm_codes.jsonl
  codesStale: number;              // rows whose tensor file changed since extract
  codesMissing: number;            // cached tensors with no codes row
  adapterName: string;             // stem, without the -<size> suffix
  adapterDir: string;              // absolute; the newest trained run, else the artist dir
  adapterExists: boolean;          // adapter_model.safetensors present
  adapterBytes: number;
  lmSize: string;                  // from lm_train_log.json, '' if unknown
  trainedAt: string;               // ISO, '' if unknown
  finalLoss: number;               // -1 if unknown
  bestLoss: number;                // -1 if unknown
  epochsRun: number;               // 0 if unknown
  targetLoss: number;              // -1 if unknown
  stoppedOnTarget: boolean;
  epochs: TrainLmEpoch[];          // [] if unknown
  milestones: Array<{ loss: number; epoch: number; path: string }>;
}

export interface TrainLmCapabilities {
  available: boolean;              // ace-train binary found
  lmModels: string[];              // from the cached /props snapshot (models.lm)
  /** Sizes this build can train: ['0.6B','1.7B','4B']. */
  sizes: LmSize[];
  /** size -> preferred BF16 model name; '' when none is installed. */
  defaultLmBySize: Record<string, string>;
  adaptersRoot: string;            // <adapters>/lm
}

// ── DiT training ─────────────────────────────────────────────────────────
export type DitAdapterType = 'lora' | 'lokr';
export type TrainDitStage  = 'train' | 'export';

export interface TrainDitOptions {
  /** Which preprocess variant to train from. Omit = the newest variant. */
  variantKey?: string;
  /** Adapter directory name under <adapters>/. Omit = the dataset slug. */
  adapterName?: string;
  /** Engine CLI default stays 'lora' for back-compat; the UI form defaults
   *  to 'lokr' (K1). */
  adapterType?: DitAdapterType;    // default 'lora'
  rank?: number;                   // default 128 (adapterType==='lora' only)
  alpha?: number;                  // default 256 (adapterType==='lora' only)
  /** LyCORIS LoKR factors, per Rob's Uber-LoKR-4 preset (K2). Ignored unless
   *  adapterType==='lokr'. */
  lokrDim?: number;                // default 512, range [4,4096]
  lokrAlpha?: number;              // default 512, range (0,8192]; 0 -> dim
  lokrFactor?: number;             // default 6, -1 or [2,64]
  lokrDecomposeBoth?: boolean;     // default true (parity knob; inert at dim 512)
  targetMlp?: boolean;             // default true
  // ── Parameterization (2026-09-04). LoRA type only; dora/hira/loha exclusive.
  dora?: boolean;
  rslora?: boolean;
  hira?: boolean;
  loha?: boolean;
  pissa?: boolean;
  hotPizza?: boolean;              // PiSSA with the rank mask on the principal component (implies pissa)                 // principal-direction init; plain LoRA only
  hra?: boolean;                   // Householder reflections; rank must be even
  loraPlusRatio?: number;          // 1 = off
  layers?: number;                 // default 0 = auto (top-K depth)
  crop?: number;                   // default 0 = auto-fit
  cropMin?: number;                // default 375
  cropMax?: number;                // default 1250
  targetLoss?: number;             // default 0.1;  0 disables auto-stop
  epochs?: number;                 // default 400 (hard cap)
  learningRate?: number;           // default 0.0005 (lora) / 0.01 (lokr, K2)
  gradAccum?: number;              // default 4 (lora) / 20 (lokr — Side-Step's effective batch 20, which the lokr lr assumes)
  gradClip?: number;               // default 1.0;  0 disables
  warmupRatio?: number;            // default 0.05
  weightDecay?: number;            // default 0.01 (lora) / 0.001 (lokr, K2)
  lossWeighting?: 'none' | 'flow_snr';   // default 'flow_snr' (lora) / 'none' (lokr, K2)
  snrGamma?: number;               // default 5.0
  tBias?: number;                  // default 0.5
  channelBalance?: boolean;        // default true
  timestepMu?: number;             // default -0.4
  timestepSigma?: number;          // default 1.0
  tMin?: number;                   // default 0
  tMax?: number;                   // default 1
  cfgRatio?: number;               // default 0.15
  genreRatio?: number;             // default 30 (percent)
  seed?: number;                   // default 42
  order?: 'shuffle' | 'fixed';     // default 'shuffle'
  milestoneStep?: number;          // default 0.1;  0 disables
  milestoneKeep?: number;          // default 6
  vramReserveMb?: number;          // default 2048
  /** Resume: continue training from this exported adapter run dir
   *  (--init-adapter). Identity hyperparams are adopted from its
   *  dit_train_log.json by the engine; contradictions are refused.
   *  'latest' = newest non-calibrated run of this adapter name, or a scratch
   *  run when there is none. OMITTING THE FIELD MEANS 'latest' (2026-08-13);
   *  send '' to force training from scratch. */
  initAdapter?: string;            // default 'latest' = resume if there is one
  /** Run the post-training DiT calibration job (latent-Frechet eval of
   *  old-vs-new x scales, strict-win pick, bake, sidecar).
   *  Default FALSE (2026-08-13) — only an explicit `true` runs it. */
  calibrate?: boolean;
  /** Let calibration repoint this artist's album preset(s). Default TRUE. */
  calibrateRepoint?: boolean;
  /** Frozen-weight mirror precision. Three values covering two independent
   *  decisions — what a frozen trainable-layer weight is STORED as, and what
   *  its matmul is COMPUTED in:
   *    'f32'      store f32, compute f32. The original path. ~8 GB more
   *               resident on a 32-layer XL base, and under --attn flash that
   *               is crop: measured on mika_lifeincartoonmotion, auto-fit 610
   *               against 1632 for bf16.
   *    'bf16'     store bf16, compute bf16 (2026-07-29). Halves the mirror, but
   *               rounds ACTIVATIONS and GRADIENTS to bf16 at every
   *               trainable-layer GEMM — which Rob hears as coarse, "bitty"
   *               renders (2026-09-02).
   *    'bf16-f32' store bf16, compute f32 (2026-09-02). Same mirror bytes as
   *               'bf16'; the graph casts each weight to F32 at its mul_mat
   *               site, so the arithmetic is the f32 mirror's — measured
   *               bit-identical loss and gnorm over three epochs — for ~180 MB
   *               of transient arena and ~5 % of bf16's crop (1556 vs 1632).
   *  The bf16 half needs the CUDA backend either way; on CPU/Vulkan the engine
   *  warns and falls back to 'f32' itself (dit-train-run.h). */
  mirror?: 'f32' | 'bf16' | 'bf16-f32';   // server default 'bf16'; the UI sends 'bf16-f32'
  /** MUL_MAT activation-gradient formulation (HOT-ggml mm-backward).
   *  'outprod' is upstream ggml's out_prod(W, transpose(grad)), which ggml-cuda
   *  implements F32-only. 'mm' emits mul_mat(cont(transpose(W)), grad) — the
   *  same shape and the same maths, but dtype-agnostic, so a BF16 mirror uses
   *  BF16 tensor cores (~1.7-1.8x per layer per step on an RTX 5090). SERVER
   *  default is 'mm'. */
  bwd?: 'outprod' | 'mm';          // default 'mm'
  /** Optimizer for the trainable parameters (2026-07-30). 'adamw' is the
   *  shipped path and the default; 'muon' puts every 2-D parameter whose SHORT
   *  side is >= muonMinDim on orthogonalized-momentum (Newton-Schulz) updates
   *  and leaves the rest on AdamW — orthogonalizing a LoKR w1 of [4,5] is
   *  vacuous, so the hybrid is the design, not a compromise. Muon also carries
   *  ONE momentum buffer where AdamW carries two (~870 MB less at LoKR
   *  dim512). NOTE: dit-vram.h still charges for both, so the auto-fit is
   *  conservative rather than wrong. */
  optimizer?: 'adamw' | 'muon' | 'prodigy';    // default 'prodigy' for both LM and DiT (Rob, 2026-09-03)
  /** Multiplies the shared LR schedule, for MUON PARAMETERS ONLY. Muon's update
   *  is normalized by construction, so its LR does not mean AdamW's: measured
   *  parity with AdamW around 20 on a LoKR dim512 run (5 undershoots, 50
   *  overshoots). Inert unless optimizer === 'muon'. */
  muonLrScale?: number;            // default 1.0
  muonMomentum?: number;           // default 0.95
  muonNsSteps?: number;            // default 5, Newton-Schulz iterations
  /** Short-side floor for Muon eligibility; below it a parameter falls to
   *  AdamW. 16 keeps LoKR w1 ([4,5] at factor 6) on AdamW. */
  muonMinDim?: number;             // default 16
  /** Crops per micro-batch, from that many DIFFERENT songs (design §2.2 /
   *  C5). Effective samples/optimizer-step is batch x gradAccum.
   *  Default 1 = OFF (2026-07-29, measured): batching is ~2.5x SLOWER at full
   *  depth on a 32 GB card and ~2.4x faster on shallow/partial-depth runs, so
   *  raising it is a deliberate choice for the latter. */
  batch?: number;                  // default 1, range [1,16]
  /** Gradient-checkpointing segments (design §2.2 / C3). 0 = off (today's
   *  monolithic graph); 1 = auto (engine picks segment count from free
   *  VRAM); 2-32 = that many segments, fixed. */
  ckptSegments?: number;           // default 1 (auto); 0 = off; 2-32 fixed
  stages?: TrainDitStage[];        // default ['train','export']
  overwrite?: boolean;             // default false
  stopEngine?: boolean;            // default TRUE
  /** Attention backend (2026-09-01, docs/plans/2026-09-01-flash-attn-backward.md).
   *  Default 'exact' keeps today's byte-identical dit_attn_f32 graph. 'flash'
   *  routes through the fused ggml_flash_attn_train/_back kernels instead —
   *  experimental, and it is what makes full-song (much longer) training crops
   *  affordable, at some per-step speed cost. */
  // 'flash-f32' is the API-only strict-f32 variant of 'flash' (the fused ops
  // pinned to the scalar kernels instead of the TF32 tensor-core ones). The
  // Training Studio checkbox is two-state and never produces it.
  attnBackend?: 'exact' | 'flash' | 'flash-f32'; // default 'exact'
  /** --crop-jitter (2026-09-03, experimental): per-draw crop length uniform over
   *  [cropMin, crop], so a long crop cap still trains quiet intros/breakdowns. */
  cropJitter?: boolean; // default false
}

/** Structurally identical to TrainLmEpoch so LossSparkline is reused unedited. */
export interface TrainDitEpoch {
  epoch: number;
  loss: number;
  lr: number;
  gradNorm: number;
  ms: number;
}

export interface TrainDitStatus {
  variantKey: string;              // '' when the dataset has no preprocessed variant
  tensorsDir: string;              // absolute, '' if none
  ditModel: string;                // the variant's base, from preprocess_meta.json
  sampleCount: number;             // usable cached songs in the variant
  channelStats: boolean;           // channel_stats.json present
  adapterName: string;
  adapterDir: string;              // absolute; the newest trained run, else the artist dir
  adapterExists: boolean;          // adapter_model.safetensors OR lokr_weights.safetensors present
  adapterBytes: number;
  /** From dit_train_log.json's config.adapter_type; '' when the log is
   *  missing/unreadable (adapter trained elsewhere, or not trained yet). */
  adapterType: string;
  trainedAt: string;               // ISO, '' if unknown
  finalLoss: number;               // -1 if unknown
  bestLoss: number;                // -1 if unknown
  epochsRun: number;               // 0 if unknown
  targetLoss: number;              // -1 if unknown
  stoppedOnTarget: boolean;
  crop: number;                    // 0 if unknown
  layers: number;                  // 0 if unknown
  partialDepth: boolean;
  epochs: TrainDitEpoch[];         // [] if unknown
  milestones: Array<{ loss: number; epoch: number; path: string }>;
}

export interface TrainDitCapabilities {
  available: boolean;              // ace-train binary found
  adapterTypes: DitAdapterType[];  // ['lora','lokr']
  adaptersRoot: string;            // <adapters>
  /** Advisory floor for the UI banner, MB — NOT a gate. Was 16384 while the
   *  engine hard-refused any card under 16 GB (D9); that refusal was retired
   *  2026-09-02 in favour of a per-run floor the engine solves once the base is
   *  loaded, which moves with the mirror precision, `--attn`, `--ckpt`, depth
   *  and adapter size. Nothing in the UI may refuse a run on this number. */
  minVramMb: number;
}

// ── Capabilities ─────────────────────────────────────────────────────────
export interface TrainingCapabilities {
  engine: {
    up: boolean;
    ready: boolean;               // from /api/health engine.ready
    understandSupported: boolean; // lm && dit && vae registries all non-empty
    missingModels: string[];      // e.g. ['lm'] — which registries are empty
    queueDepth: number;           // ace-server GET /jobs length
    lmModels: string[];           // LM registry names, for the understand model picker
    defaultLmModel: string;       // server's pick (biggest LM, fast quant) when none is sent
  };
  essentia: { available: boolean; binPath: string };
  genius: { configured: boolean };
  /**
   * Local audio captioning via MOSS-Music-8B. Not a credential check — it is
   * "binary built + weights on disk", and `missing` names which one is absent
   * so the panel can say "download the GGUF" rather than "rebuild the engine".
   */
  moss: { available: boolean; missing: string };
  /** Music Flamingo: second local audio model (captions + local lyric transcription). */
  flamingo?: { available: boolean; missing: string };
  llm: {
    configured: boolean;
    defaultProvider: string;
    providers: Array<{ id: string; name: string; available: boolean; models: string[]; defaultModel: string; local: boolean }>;
  };
  preprocess: {
    available: boolean;      // ace-train binary found on disk
    binPath: string;         // '' when not found
    ditModels: string[];     // from the cached /props snapshot
    vaeModels: string[];
    textEncoders: string[];
    defaultDit: string;      // first /bf16/i match, else ''
    defaultVae: string;
    defaultTextEnc: string;
    modelsCachedAt: number;  // epoch ms of the snapshot; 0 = never probed
    engineSuspended: boolean;// true while a preprocess job owns the GPU
  };
  trainLm: TrainLmCapabilities;
  trainDit: TrainDitCapabilities;
}

// ── SSE stream ───────────────────────────────────────────────────────────

/** Structured training numbers (L21). Additive member of TrainingStreamEvent —
 *  consumers MUST ignore unknown `metric` values rather than throwing. */
export interface TrainingMetricEvent {
  type: 'metric';
  /** `eval` is held-out loss — the only series that can distinguish learning
   *  from memorising, and therefore the one worth watching. */
  /** `target` announces a target-loss run's stopping line once, at the top of
   *  the run, carrying `loss` (the target) and `totalSteps` (the cap the run
   *  still ends at if the target never arrives). */
  metric: 'vram' | 'data' | 'step' | 'epoch' | 'milestone' | 'eval' | 'target';
  ts: number;
  // epoch / step
  epoch?: number;
  epochs?: number;
  step?: number;
  totalSteps?: number;
  loss?: number;
  lr?: number;
  /** YuE2 joint: raw planner and cursor cross-entropy, absent on frozen steps. */
  arCe?: number;
  cursorCe?: number;
  arKl?: number;
  /** YuE2 joint: the decoder's flow loss for this step; the only loss once
   *  the planner is frozen. */
  narMse?: number;
  /** YuE2 joint: true once the planner is frozen (decoder-only steps). */
  plannerFrozen?: boolean;
  /** YuE2 joint: `loss` is the decoder's alone (planner frozen), so it is not
   *  comparable with the composite an earlier step reports. */
  decoderOnly?: boolean;
  /** YuE2 joint, at a checkpoint: reconstruction meter and drift from base. */
  narRecon?: number;
  narDrift?: number;
  gradNorm?: number;
  clipScale?: number;
  /** Wall time of THIS step, not elapsed. The direct spill signal. */
  stepMs?: number;
  /** YuE2 joint: cumulative training time for the run (sum of step_ms across
   *  preview segments and resumes; excludes loads, checkpoints, previews). */
  trainMs?: number;
  /** eval: how many fixed held-out crops the number averages. */
  crops?: number;
  /** YuE2 joint, on `eval`: one planner-gate reading (held-out CE). */
  plannerGate?: { ce: number; best: number; bestStep: number; stale: number; patience: number; armed: boolean; epoch: number; items: number };
  etaMs?: number;
  ms?: number;
  best?: boolean;
  /** Resumed runs: epochs of the earlier run. This run's `epoch` counts from 1 again. */
  priorEpochs?: number;
  // vram
  freeMb?: number;
  totalMb?: number;
  /** VRAM in USE. The ACE path reports free/total; MM3 reports used directly,
   *  because "how close to the ceiling is this run" is the number that decides
   *  whether a step takes 4 s or spills to host memory and takes ten times
   *  that. */
  usedMb?: number;
  estMb?: number;
  vramMb?: number;
  maxLen?: number;
  // data
  samples?: number;
  skippedLong?: number;
  stepsPerEpoch?: number;
  loraParams?: number;
  // milestone
  path?: string;
  // train-dit additions (§2.6). Optional fields on the EXISTING interface —
  // deliberately not a new union member, so every consumer keeps working.
  crop?: number;      // latent frames in the active crop window
  layers?: number;    // trained decoder-layer count (top-K)
  t?: number;         // last micro-step timestep (telemetry)
  ma5?: number;       // 5-epoch moving average (the target-loss quantity)
  rawLoss?: number;   // unweighted MSE, for telemetry
  // train-lm low-VRAM additions (4B plan §2.2). All optional, additive.
  mode?: string;      // 'naive' | 'lowvram'
  baseMb?: number;    // resident base weights
  ckptMb?: number;    // per-layer checkpoint buffers
  segPeakMb?: number; // transient peak of one segment graph
  // train-lm speed levers (2026-07-28 plan §2.2/§2.4). All optional, additive.
  // §2.4's verbatim three:
  weights?: string; batch?: number; padPct?: number;
  // …plus the rest of §2.2's JSONL fields, which the server relay forwards by
  // name and therefore need a home on this interface.
  batchSource?: string;  // vram: 'user' | 'auto'
  batches?: number;      // data: micro-batches per epoch
  padTokens?: number;    // data: padding tokens added by batching
  // NB `samples` (declared above under `data`) is reused by `step` as the
  // per-optimizer-step sample count (micro * B_cur); no new field needed.
  // Attention backend additions (2026-09-02 lm-flash-attn plan, Stream B).
  // `attn` is the requested mode; `attnPrec` is the RESOLVED precision the
  // flash kernels actually ran at ('tf32' vs 'f32') — op_params zero-init is
  // GGML_PREC_DEFAULT, so the requested mode alone cannot say which. Both
  // optional and additive on the `vram` event.
  attn?: string;
  attnPrec?: string;
}

export type TrainingStreamEvent =
  | { type: 'job'; job: TrainingJobSummary }                       // first event on connect + on any status change
  | {
      type: 'progress'; done: number; total: number; failed: number;
      phase: string; currentSampleId: string | null; engineQueueDepth: number;
    }
  | {
      type: 'sample'; sampleId: string; status: SampleLabelStatus;
      sample?: TrainingSample; error?: string;                      // `sample` present on success
    }
  | { type: 'log'; level: 'info' | 'warn' | 'error'; message: string; ts: number }
  | { type: 'preview'; run: string; preview: TrainingPreview }
  | TrainingMetricEvent
  | { type: 'status'; status: TrainingJobStatus; error?: string };  // terminal; server closes after this

// ── Request / response shapes ────────────────────────────────────────────

export interface ScanPreview {
  root: string;
  audioFiles: number;
  withSidecar: number;
  withCaption: number;
  hasDatasetJson: boolean;
  extensions: Record<string, number>;   // { ".flac": 12, ".mp3": 3 }
  sampleNames: string[];                // first 10 basenames
}

export interface CreateDatasetInput {
  name: string;
  sourceDir: string;
  recursive?: boolean;
  customTag?: string;
  tagPosition?: TagPosition;
  genreRatio?: number;
  defaultArtist?: string;
  defaultAlbum?: string;
  defaultGenre?: string;
  defaultLanguage?: string;  // default 'english'
}

export type PatchDatasetInput = Partial<{
  name: string;
  customTag: string;
  tagPosition: TagPosition;
  genreRatio: number;
  defaultArtist: string;
  defaultAlbum: string;
  defaultGenre: string;
  defaultLanguage: string;
  recursive: boolean;
}>;

export type PatchSampleInput = Partial<{
  caption: string;
  genre: string;
  bpm: number | null;
  key: string;
  signature: string;
  language: string;
  isInstrumental: boolean;
  lyrics: string;
  customTag: string;
  repeat: number;
  promptOverride: string | null;
  excluded: boolean;
}>;

export type BulkSetInput = Partial<{
  excluded: boolean;
  isInstrumental: boolean;
  genre: string;
  customTag: string;
  language: string;
  repeat: number;
}>;

export interface BulkResult {
  updated: number;
  failed: Array<{ sampleId: string; error: string }>;
}

export interface LabelOptions {
  sampleIds?: string[];
  scope?: 'all' | 'unlabeled';
  useEssentia?: boolean;   // default true  — local BPM/key (the analysis pass, whatever its sources)
  essentiaTempo?: { minTempo?: number; maxTempo?: number };
  tempoSource?: 'beat_this' | 'essentia';  // default beat_this
  keySource?: 'sheetsage' | 'essentia';    // default sheetsage (also saves the lead sheet)
  useGenius?: boolean;     // default false — canonical lyrics (needs token)
  /** Transcribe lyrics locally (Music Flamingo) where none are left after Genius. */
  localLyrics?: boolean;
  useCaption?: boolean;    // default false — LLM caption+genre (audio-grounded on gemini)
  useUnderstand?: boolean; // default false — LEGACY /understand path
  mergePolicy?: MergePolicy;
  caption?: { provider?: string; model?: string };
  understand?: {
    lmModel?: string;
    synthModel?: string;
    lmTemperature?: number;
    lmTopP?: number;
    lmTopK?: number;
    seed?: number;
  };
}

export interface NormaliseLyricsOptions {
  sampleIds?: string[];
  /** Untagged lyrics: recover sections from the audio (Music Flamingo transcript,
   *  aligned word by word; the existing words are kept). Needs the GPU. */
  retag?: boolean;
}

export interface GeniusOptions {
  sampleIds?: string[];
  mergePolicy?: MergePolicy;
  artist?: string;
  album?: string;
  sanitizeHeaders?: boolean;
}

export interface CaptionOptions {
  sampleIds?: string[];
  provider?: string;
  model?: string;
  mergePolicy?: MergePolicy;
  includeLyricsExcerpt?: boolean;
  temperature?: number;
}

// ─── Lyric Studio export ──────────────────────────────────────────────────
//
// A labeled dataset already holds everything a Lyric Studio artist/album entry
// needs (Genius lyrics, LLM caption+genre, Essentia bpm/key/signature), so a
// dataset can be exported straight into the lireek tables. Artist/album are
// DETECTED (embedded-tag majority vote → dataset defaults → folder name) and
// user-overridable; an existing artist+album set is updated in place, never
// duplicated. Trained adapters for the dataset are offered as the album preset.

export type LyricStudioFieldSource = 'tags' | 'default' | 'filename' | 'folder' | 'dataset-name';

export interface LyricStudioExportSong {
  instrumental: boolean;
  sampleId: string;
  title: string;
  album: string;              // per-song album (own tag first, set album else)
  hasCaption: boolean;
}

export interface LyricStudioAdapterHit {
  path: string;               // absolute adapter run dir (folder-only presets)
  kind: 'dit' | 'lm';
  detail: string;             // dit-<base> shorthand / LM size — display only
  trainedAt: string;          // ISO or ''
}

export interface LyricStudioExportPreview {
  mm3Adapter: string | null;
  artist: string;             // detected, pre-fills the override field
  album: string;
  artistSource: LyricStudioFieldSource;
  albumSource: LyricStudioFieldSource;
  songs: LyricStudioExportSong[];   // includable songs, dataset order
  skippedInstrumental: number;
  skippedNoLyrics: number;
  skippedExcluded: number;
  existingArtistId: number | null;    // COLLATE NOCASE match on the DETECTED names;
  existingLyricsSetId: number | null; // the commit re-resolves after overrides
  existingSongCount: number;
  ditAdapter: LyricStudioAdapterHit | null;
  lmAdapter: LyricStudioAdapterHit | null;
  referenceTrack: string | null;    // dataset track offered as the preset's
                                    // timbre/mastering reference; null = none usable
  geniusConfigured: boolean;  // album/artist art fetch will be attempted
}

export interface LyricStudioExportInput {
  artist?: string;            // override; omit/'' = detected value
  album?: string;
  linkAdapters?: boolean;     // default true — write the album preset from the
                              // trained adapters + a dataset reference track
}

export interface LyricStudioExportResult {
  artistId: number;
  lyricsSetId: number;
  updatedExisting: boolean;
  songCount: number;
  presetUpdated: boolean;
  imageUrl: string;           // album art fetched during export, '' if none
}

// ── Batch pipeline (multi-folder import + auto-chained stages) ─────────────
//
// Verbatim copy of docs/plans/2026-07-28-training-batch-pipeline.md §2.1 /
// server/src/services/training/types.ts — keep both sides in sync by hand.

export type PipelineStage =
  'label' | 'build' | 'preprocess' | 'train-dit' | 'train-lm' | 'lyric-studio';
export type PipelineStatus = 'running' | 'paused' | 'done' | 'failed' | 'cancelled';
export type PipelineItemStatus = 'pending' | 'creating' | 'running' | 'done' | 'failed' | 'cancelled';

export interface PipelineFolderSpec {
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
export type PipelineLabelOptions = Omit<LabelOptions, 'sampleIds' | 'useUnderstand' | 'understand'>;

export interface StartPipelineInput {
  folders: PipelineFolderSpec[];
  /** Which stages to run, in canonical order. Omit = all five. */
  stages?: PipelineStage[];
  labelOptions?: PipelineLabelOptions;
}

export interface PipelineStageResult {
  stage: PipelineStage;
  jobId: string;          // '' if the stage never started
  status: PipelineItemStatus;
  error: string | null;
  startedAt: number | null;
  finishedAt: number | null;
}

export interface PipelineItem {
  sourceDir: string;
  name: string;
  datasetId: string;      // '' until created/resolved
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

export interface TrainingDefaults {
  label: Record<string, unknown>;
  preprocess: Record<string, unknown>;
  trainLm: Record<string, unknown>;
  trainDit: Record<string, unknown>;
}

/** Canonical stage order, mirrors server pipelineRunner.ts's PIPELINE_STAGES —
 *  not itself part of the frozen contract, but keeping one copy avoids the UI
 *  re-deriving order from whatever sequence a checkbox row happens to render. */
export const PIPELINE_STAGES: readonly PipelineStage[] =
  ['label', 'build', 'preprocess', 'train-dit', 'train-lm', 'lyric-studio'];

// ── request helpers ───────────────────────────────────────────────────────

// All JSON traffic goes through the shared axios instance (axiosClient.ts):
// failures arrive as ApiError from the global interceptor, and the bearer is
// injected from the session accessor. `init` keeps the legacy RequestInit
// shape so call sites don't change; bodies are the JSON strings jsonBody()
// makes, parsed back to objects for the adapter to re-serialize identically.

/** Transport flags ride alongside the legacy RequestInit shape: `timeout` and
 *  `silent` (skip the global failure toast — for calls whose caller renders
 *  the error itself). */
type TrainingInit = RequestInit & { timeout?: number; silent?: boolean };

function initToArgs(init?: TrainingInit): { method: string; body?: unknown } {
  const method = (init?.method ?? 'GET').toUpperCase();
  const body = init?.body == null ? undefined
    : typeof init.body === 'string' ? JSON.parse(init.body) : init.body;
  return { method, body };
}

async function request<T>(path: string, init?: TrainingInit, target?: TrainingReadOptions): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: target?.signal, timeout: init?.timeout, baseURL: trainingBase(target?.worker), silent: init?.silent ?? target?.silent,
  });
}

/** Same as `request`, but always this machine — never "Train on". Use for
 *  run records, ladder review, finished-run previews, rung/album scores,
 *  cleanup and finish. See the API_BASE comment above. */
async function localRequest<T>(path: string, init?: TrainingInit, opts?: ReadOptions): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: opts?.signal, timeout: init?.timeout, baseURL: LOCAL_BASE, silent: init?.silent,
  });
}

function jsonBody(body: unknown): RequestInit {
  return { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body ?? {}) };
}

// ── Capabilities ─────────────────────────────────────────────────────────

export async function getCapabilities(reqOpts?: TrainingReadOptions): Promise<TrainingCapabilities> {
  return request<TrainingCapabilities>('/capabilities', undefined, reqOpts);
}

// ── Scan preview ─────────────────────────────────────────────────────────

export async function scanPreview(path: string, recursive = true, reqOpts?: TrainingReadOptions): Promise<ScanPreview> {
  return request<ScanPreview>(`/scan-preview?path=${encodeURIComponent(path)}&recursive=${recursive ? 1 : 0}`, undefined, reqOpts);
}

// ── Dataset CRUD ─────────────────────────────────────────────────────────

export async function listDatasets(reqOpts?: TrainingReadOptions): Promise<TrainingDatasetSummary[]> {
  const data = await request<{ datasets: TrainingDatasetSummary[] }>('/datasets', undefined, reqOpts);
  return data.datasets;
}

export async function createDataset(input: CreateDatasetInput, reqOpts?: TrainingTarget): Promise<TrainingDatasetDetail> {
  const data = await request<{ dataset: TrainingDatasetDetail }>('/datasets', { method: 'POST', ...jsonBody(input) }, reqOpts);
  return data.dataset;
}

export async function getDataset(id: string, reqOpts?: TrainingReadOptions): Promise<TrainingDatasetDetail> {
  return request<TrainingDatasetDetail>(`/datasets/${encodeURIComponent(id)}`, undefined, reqOpts);
}

export async function patchDataset(id: string, patch: PatchDatasetInput, reqOpts?: TrainingTarget): Promise<TrainingDatasetSummary> {
  const data = await request<{ dataset: TrainingDatasetSummary }>(
    `/datasets/${encodeURIComponent(id)}`, { method: 'PATCH', ...jsonBody(patch) }, reqOpts,
  );
  return data.dataset;
}

export async function rescanDataset(id: string, reqOpts?: TrainingTarget): Promise<TrainingDatasetDetail> {
  return request<TrainingDatasetDetail>(`/datasets/${encodeURIComponent(id)}/rescan`, { method: 'POST' }, reqOpts);
}

export async function deleteDataset(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' }, reqOpts);
}

// ── Sample edits ─────────────────────────────────────────────────────────

export async function patchSample(id: string, sampleId: string, patch: PatchSampleInput, reqOpts?: TrainingTarget): Promise<TrainingSample> {
  const data = await request<{ sample: TrainingSample }>(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}`,
    { method: 'PATCH', ...jsonBody(patch) }, reqOpts,
  );
  return data.sample;
}

export async function replaceCaptions(id: string, input: CaptionReplaceRequest, target: TrainingTarget): Promise<CaptionReplacePreview> {
  return request<CaptionReplacePreview>(
    `/datasets/${encodeURIComponent(id)}/samples/replace-captions`,
    { method: 'POST', ...jsonBody(input) }, target,
  );
}

export async function bulkSetSamples(id: string, sampleIds: string[], set: BulkSetInput, reqOpts?: TrainingTarget): Promise<BulkResult> {
  return request<BulkResult>(
    `/datasets/${encodeURIComponent(id)}/samples/bulk`,
    { method: 'POST', ...jsonBody({ sampleIds, set }) }, reqOpts,
  );
}

/** Direct audio URL for the preview player — never routed through the playback store. */
export function sampleAudioUrl(id: string, sampleId: string, target?: TrainingTarget): string {
  return `${trainingBase(target?.worker)}/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/audio`;
}

/** MM3 Structured Caption (`<stem>.mm3.txt`) — served on demand, not in the samples list. */
export async function getSampleMm3(id: string, sampleId: string, reqOpts?: TrainingReadOptions): Promise<{ text: string }> {
  return request(`/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/mm3`, undefined, reqOpts);
}

export async function saveSampleMm3(id: string, sampleId: string, text: string, reqOpts?: TrainingTarget): Promise<{ text: string }> {
  return request(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/mm3`,
    { method: 'PUT', ...jsonBody({ text }) }, reqOpts,
  );
}

// ── Jobs ─────────────────────────────────────────────────────────────────

export async function startLabel(id: string, opts: LabelOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(`/datasets/${encodeURIComponent(id)}/label`, { method: 'POST', ...jsonBody(opts) }, reqOpts);
}

export async function startGenius(id: string, opts: GeniusOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(`/datasets/${encodeURIComponent(id)}/enhance/genius`, { method: 'POST', ...jsonBody(opts) }, reqOpts);
}

export async function startNormaliseLyrics(id: string, opts: NormaliseLyricsOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(`/datasets/${encodeURIComponent(id)}/enhance/normalise-lyrics`, { method: 'POST', ...jsonBody(opts) }, reqOpts);
}

export async function startCaption(id: string, opts: CaptionOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(`/datasets/${encodeURIComponent(id)}/enhance/caption`, { method: 'POST', ...jsonBody(opts) }, reqOpts);
}

/** Write the one-sentence YuE2 planner caption (`<stem>.yue2.txt`) for each
 *  track from its existing label facts and ACE caption. Text-only: any chat
 *  provider, never MOSS. */
export async function startYue2Caption(
  id: string, opts: { sampleIds?: string[]; provider?: string; model?: string; temperature?: number }, reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(`/datasets/${encodeURIComponent(id)}/enhance/yue2-caption`, { method: 'POST', ...jsonBody(opts) }, reqOpts);
}

export async function startBuild(id: string, outputPath?: string, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/build`,
    { method: 'POST', ...jsonBody(outputPath ? { outputPath } : {}) }, reqOpts,
  );
}

export async function startPreprocess(id: string, opts: PreprocessOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/preprocess`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

export async function getPreprocessStatus(id: string, reqOpts?: TrainingReadOptions): Promise<PreprocessStatus> {
  return request<PreprocessStatus>(`/datasets/${encodeURIComponent(id)}/preprocess`, undefined, reqOpts);
}

export async function deletePreprocessVariant(id: string, variantKey: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(
    `/datasets/${encodeURIComponent(id)}/preprocess/${encodeURIComponent(variantKey)}`,
    { method: 'DELETE' }, reqOpts,
  );
}

// ── MiniMax-Music3 training ──────────────────────────────────────────────

export async function getMm3Status(id: string, reqOpts?: TrainingReadOptions): Promise<Mm3Status> {
  return request<Mm3Status>(`/datasets/${encodeURIComponent(id)}/mm3`, undefined, reqOpts);
}

export async function startMm3Codes(id: string, opts: Mm3CodesRequest = {}, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/mm3-codes`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Checkpoints land in the MM3 adapter folder, so a finished run shows up in
 *  the generation panel's adapter picker with no install step. */
export async function startMm3TrainLm(
  id: string, opts: Mm3TrainLmRequest = {}, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; runName: string; outDir: string }> {
  return request<{ jobId: string; runName: string; outDir: string }>(
    `/datasets/${encodeURIComponent(id)}/mm3-train-lm`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** Previous MM3 LM runs for a dataset, newest first. Read off disk each time —
 *  a run directory is the source of truth, not a database row. */
export async function listMm3Runs(id: string, reqOpts?: ReadOptions): Promise<{ runs: Mm3RunSummary[]; busy: boolean }> {
  return localRequest<{ runs: Mm3RunSummary[]; busy: boolean }>(
    `/datasets/${encodeURIComponent(id)}/mm3-runs`, undefined, reqOpts,
  );
}

/** One saved MM3 preview take (server mm3Ladder.ts). `pruned`: cleanup
 *  removed its audio, and `audioUrl` is empty. */
export type Mm3LadderPreview = TrainingPreview & { audioUrl: string; pruned?: boolean };
/** An ear score on one MM3 checkpoint (server mm3Review.ts). */
export interface Mm3RungScore {
  run: string; step: number; checkpointDir: string; loss: number | null;
  likeness: number | null; corruption: number | null; notes: string;
  blind: boolean; blindLabel: string; updatedAt: string;
}
export interface Mm3AlbumScore {
  run: string; score: number | null; instruments: Yue2TrainedDirection | null; vocals: Yue2TrainedDirection | null;
  notes: string; updatedAt: string;
}
/** An MM3 run's checkpoint ladder: GET /datasets/:id/mm3-previews?run=. */
export interface Mm3Ladder {
  dataset: { id: string; revision: string };
  datasetName: string;
  run: string;
  running: boolean;
  createdAt: number;
  /** The worker this run was mirrored from; null = trained here. */
  origin: string | null;
  /** Marked reviewed without scoring every rung. */
  reviewComplete: boolean;
  /** The adapter the dataset's album presets use now, or null. */
  inUse: string | null;
  checkpoints: Array<{ step: number; ref: string; loss?: number }>;
  previews: Mm3LadderPreview[];
  /** Blind letter per checkpoint step. */
  blindLabels: Record<string, string>;
  scores: Mm3RungScore[];
  album: Mm3AlbumScore | null;
}
/** Same items as YuE2's: "other runs" is the dataset's other MM3 runs. */
export type Mm3CleanupPlan = Yue2CleanupPlan;

export function getMm3Ladder(id: string, run: string, reqOpts?: ReadOptions): Promise<Mm3Ladder> {
  return localRequest<Mm3Ladder>(`/datasets/${encodeURIComponent(id)}/mm3-previews?run=${encodeURIComponent(run)}`, undefined, reqOpts);
}

/** One more take of a saved step (0 = base), at the given length and MLP
 *  scale (absent = the run's own). Silent: the ladder shows the error. */
export function renderMm3LadderTake(id: string, run: string, step: number,
  opts: { seconds?: number; scaleMlp?: number } = {}): Promise<{ previews: TrainingPreview[] }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/mm3-previews/render`,
    { method: 'POST', ...jsonBody({ run, step, ...opts }), timeout: 0, silent: true });
}

/** Delete an MM3 run folder (and its mirror record). `purge` also unlinks any
 *  Lyric Studio album using it and drops its scores. Silent: the caller shows the error. */
export function deleteMm3Run(id: string, run: string, purge = false): Promise<{ run: string; unlinked?: string[] }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/mm3-runs/${encodeURIComponent(run)}${purge ? '?purge=1' : ''}`, { method: 'DELETE', silent: true });
}

/** Mark an MM3 ladder reviewed without scoring every rung. */
export function setMm3ReviewComplete(id: string, run: string, complete: boolean): Promise<{ reviewComplete: boolean }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/mm3-review-complete`, { method: 'POST', ...jsonBody({ run, complete }), silent: true });
}

/** Continue a previous run: same adapter directory, same recipe, more steps.
 *  Everything not named here comes from what that run was trained with. */
export async function resumeMm3TrainLm(
  id: string, opts: Mm3ResumeRequest, reqOpts?: TrainingTarget,
): Promise<{ jobId: string; runName: string; outDir: string; from: number; steps: number;
             optionsSource: string }> {
  return request<{ jobId: string; runName: string; outDir: string; from: number; steps: number;
                   optionsSource: string }>(
    `/datasets/${encodeURIComponent(id)}/mm3-resume-lm`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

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

/** Link a saved joint checkpoint's AR/NAR pair to this dataset's album preset. */
export async function linkYue2JointCheckpointPreset(
  id: string, checkpointDir: string,
): Promise<{ updated: number; arPath: string; narPath: string }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-preset`,
    { method: 'POST', ...jsonBody({ checkpointDir }) });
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
export async function getYue2CleanupPlan(id: string, run: string, step: number, reqOpts?: ReadOptions): Promise<Yue2CleanupPlan> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-cleanup-plan?run=${encodeURIComponent(run)}&step=${step}`, undefined, reqOpts);
}
export async function runYue2Cleanup(id: string, body: { run: string; step: number; blind?: boolean; blindLabel?: string } & Yue2CleanupChoice): Promise<{ freedBytes: number; done: string[]; finishError?: string }> {
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-cleanup`, { method: 'POST', ...jsonBody(body) });
}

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
export interface Yue2BaseLossItem { file: string; frames: number; arTokens: number; arCe: number; narMse: number; narMseByT: number[] }
export interface Yue2BaseLoss { measuredAt: string; base: string; companion: boolean; arTargets: string; narWindow: number; timesteps: number[]; seed: number;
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
export const mm3RungScoresExportUrl = (format: 'csv' | 'json') => `${LOCAL_BASE}/mm3-rung-scores/export?format=${format}`;

/** POST /datasets/:id/yue2-joint-previews/render — previews for one checkpoint, on demand. */
export async function renderYue2JointPreviews(
  id: string, body: { run: string; step: number; seconds?: number; seed?: number; randomSeed?: boolean; previewSampleId?: string;
    takes?: number; arScale?: number; caption?: string; lyrics?: string; odeSteps?: number; narCacheRatio?: number; sampler?: Record<string, number | string> },
): Promise<{ run: string; step: number; previews: Yue2JointPreviewRecord[] }> {
  // silent: Yue2LadderReview's render error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-joint-previews/render`, { method: 'POST', ...jsonBody(body), timeout: 0, silent: true });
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

export async function startTrainLm(id: string, opts: TrainLmOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/train-lm`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

export async function getTrainLmStatus(
  id: string,
  q?: { variantKey?: string; adapterName?: string; lmSize?: LmSize }, reqOpts?: TrainingReadOptions,
): Promise<TrainLmStatus> {
  const params = new URLSearchParams();
  if (q?.variantKey) params.set('variantKey', q.variantKey);
  if (q?.adapterName) params.set('adapterName', q.adapterName);
  if (q?.lmSize) params.set('lmSize', q.lmSize);
  const qs = params.toString();
  return request<TrainLmStatus>(
    `/datasets/${encodeURIComponent(id)}/train-lm${qs ? `?${qs}` : ''}`, undefined, reqOpts,
  );
}

export async function startTrainDit(id: string, opts: TrainDitOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/train-dit`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

export async function getTrainDitStatus(
  id: string,
  q?: { variantKey?: string; adapterName?: string }, reqOpts?: TrainingReadOptions,
): Promise<TrainDitStatus> {
  const params = new URLSearchParams();
  if (q?.variantKey) params.set('variantKey', q.variantKey);
  if (q?.adapterName) params.set('adapterName', q.adapterName);
  const qs = params.toString();
  return request<TrainDitStatus>(
    `/datasets/${encodeURIComponent(id)}/train-dit${qs ? `?${qs}` : ''}`, undefined, reqOpts,
  );
}

export async function getJob(jobId: string, reqOpts?: TrainingReadOptions): Promise<TrainingJobSummary> {
  return request<TrainingJobSummary>(`/jobs/${encodeURIComponent(jobId)}`, undefined, reqOpts);
}

export async function listJobs(datasetId?: string, reqOpts?: TrainingReadOptions): Promise<TrainingJobSummary[]> {
  const qs = datasetId ? `?datasetId=${encodeURIComponent(datasetId)}` : '';
  const data = await request<{ jobs: TrainingJobSummary[] }>(`/jobs${qs}`, undefined, reqOpts);
  return data.jobs;
}

export async function cancelJob(jobId: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' }, reqOpts);
}

export const jobStreamUrl = (jobId: string, target?: TrainingTarget) => `${trainingBase(target?.worker)}/jobs/${encodeURIComponent(jobId)}/stream`;

/** Built dataset.json, parsed. */
export async function getDatasetJson(id: string, reqOpts?: TrainingReadOptions): Promise<{ path: string; builtAt: string; dataset: unknown }> {
  return request<{ path: string; builtAt: string; dataset: unknown }>(`/datasets/${encodeURIComponent(id)}/dataset-json`, undefined, reqOpts);
}

// ── Lyric Studio export ──────────────────────────────────────────────────

// Always this PC, never the "Train on" worker: the album lands in this
// machine's Lyric Studio, and a worker holds only the copy pushed for training.
export async function getLyricStudioPreview(id: string, reqOpts?: ReadOptions): Promise<LyricStudioExportPreview> {
  return localRequest<LyricStudioExportPreview>(`/datasets/${encodeURIComponent(id)}/lyric-studio`, undefined, reqOpts);
}

export async function exportToLyricStudio(
  id: string, input: LyricStudioExportInput,
): Promise<LyricStudioExportResult> {
  // SendToLyricStudio renders failures itself (the modal's error line), so the
  // transport stays quiet — one notifier per failure.
  return localRequest<LyricStudioExportResult>(
    `/datasets/${encodeURIComponent(id)}/lyric-studio`,
    { method: 'POST', ...jsonBody(input), silent: true },
  );
}

// ─── Codes audition (pure-LM preview) ─────────────────────────────────────

/** Which half of an A/B a preview file belongs to. A single-sided audition
 *  (sample codes, or a milestone with no baseline) always uses 'base'. */
export type AuditionSlot = 'base' | 'adapter';

export type AuditionKind = 'ab' | 'sample' | 'milestone';

/** One LM run to perform. Both sides of an A/B are identical except lmAdapter. */
export interface AuditionSideSpec {
  slot: AuditionSlot;
  label: string;            // free text shown on the player, e.g. 'Base 4B' / 'abba-4B'
  lmAdapter: string;        // '' = base LM; else a registry name or a path inside adapters/lm
  lmAdapterScale: number;   // default 1.0, clamp 0..2
}

export interface AuditionSideResult {
  slot: AuditionSlot;
  label: string;
  lmAdapter: string;
  lmAdapterScale: number;
  ok: boolean;
  error: string;            // '' when ok
  audioUrl: string;         // '' when !ok — /api/training/previews/<id>/<slot>
  codesCount: number;       // number of 5 Hz codes the LM emitted
  codesSha1: string;        // sha1 of the raw audio_codes string — the determinism receipt
  durationSec: number;      // codesCount / 5, rounded to 0.1
  caption: string;          // the plan the LM handed back (C13)
  lyrics: string;
  bpm: number;              // 0 = not reported
  keyscale: string;
  timesignature: string;
  lmMs: number;             // wall clock of the /lm job
  decodeMs: number;         // wall clock of the /codes-decode job
  /** Opt-in DiT render of this side's codes (same DiT/seed/steps both sides,
   *  NO sound adapter — the LM adapter stays the only variable). Absent on
   *  previews recorded before the feature and when renderDit was off. */
  renderUrl?: string;       // /api/training/previews/<id>/<slot>-render
  renderMs?: number;        // wall clock of the /synth render
  renderError?: string;     // render failed; the codes sketch above is still valid
  /** Opt-in SECOND render through the dataset's trained DiT adapter — with
   *  renderUrl this gives the 2×2 {base LM, LM adapter} × {bare DiT, DiT adapter}. */
  renderAdapterUrl?: string;   // /api/training/previews/<id>/<slot>-render-adapter
  renderAdapterMs?: number;
  renderAdapterError?: string;
}

export interface AuditionPreview {
  previewId: string;        // uuid v4
  datasetId: string;
  kind: AuditionKind;
  createdAt: string;        // ISO
  seed: number;             // the lm_seed actually used — never -1
  caption: string;          // the prompt that went IN
  lyrics: string;           // '' = the LM was asked to write its own
  durationSec: number;      // requested duration
  lmModel: string;
  ditModel: string;         // the DiT whose FSQ detokenizer decoded the codes
  vaeModel: string;
  sampleId: string;         // '' unless kind === 'sample' or the prompt came from a sample
  variantKey: string;       // '' when the prompt was free text
  sides: AuditionSideResult[];
  /** Set when the sides carry DiT renders — reproducibility receipt. */
  renderDitModel?: string;
  renderSteps?: number;
  /** The resolved DiT-adapter run dir the *-render-adapter files used. */
  renderDitAdapter?: string;
  /** Mirrored-generation receipts — what "Send to Custom-Gen" replays.
   *  Absent on previews recorded before the feature. */
  captionInput?: string;    // the caption BEFORE the trigger tag was applied
  bpm?: number;             // metadata pins (0/'' = LM predicted)
  keyscale?: string;
  timesignature?: string;   // numerator form ('4')
  lmTemperature?: number;
  lmTopP?: number;
  lmCfgScale?: number;
  lmRepPenalty?: number;
}

export interface AuditionOptions {
  sides: AuditionSideSpec[];      // 1..2 entries, slots must be distinct
  caption: string;                // required, 1..4000 chars
  lyrics?: string;                // default ''
  seed?: number;                  // >= 0; omitted or < 0 → the server picks one and records it
  durationSec?: number;           // default 30, clamp 10..300
  lmModel?: string;               // default: the newest variant's LM, else registry[0]
  ditModel?: string;              // default: variantDitModel(slug, variantKey)
  vaeModel?: string;              // default: engine's resolve_name default
  variantKey?: string;            // default: newestVariantKey(slug)
  sampleId?: string;              // when set, caption/lyrics default from its lm_codes.jsonl row
  /** Explicit metadata pins (Lyric Studio prompt source) — force_fields'd into
   *  the CoT like the sample-row pins; win over the row when both present. */
  bpm?: number;
  keyscale?: string;
  timesignature?: string;
  temperature?: number;           // default 0.85, clamp 0.1..2
  topP?: number;                  // default 0.9,  clamp 0.05..1
  cfgScale?: number;              // default 2.0,  clamp 0..10
  repPenalty?: number;            // default 1.0,  clamp 1..1.5
  format?: 'wav16' | 'mp3';       // default 'wav16' (C10)
  coResident?: boolean;           // default true (C15)
  kind?: 'ab' | 'milestone';      // default 'ab'
  /** Also render each side's codes through a DiT so the A/B is audible as
   *  MUSIC, not a 5 Hz sketch. Same DiT, same seed, same steps on both sides
   *  and never a sound adapter — the LM adapter stays the only variable. */
  renderDit?: boolean;            // default false
  renderSteps?: number;           // default 8, clamp 2..60
  renderDitModel?: string;        // default: newest installed xl-turbo, else the detok DiT
  /** With renderDit: ALSO render each side through the dataset's latest trained
   *  DiT adapter (2×2 matrix). Server resolves the adapter and pins every
   *  render to its training base; 409 when nothing is trained. */
  renderDitAdapter?: boolean;     // default false
  renderDitAdapterName?: string;  // default: the dataset slug
}

export interface AuditionListResponse {
  previews: AuditionPreview[];    // newest first, max 20
  engineReady: boolean;
  engineSuspended: boolean;       // true while a preprocess/train job owns the GPU
}

/** Sync response of the sample-codes audition. */
export interface SampleAuditionResponse {
  preview: AuditionPreview;       // kind 'sample', exactly one side, slot 'base'
  source: 'lm_codes' | 'label';   // which stored-codes source was used (C12 / §5.3)
}

/** POST the A/B (or milestone) audition. Returns the training job id — the two
 *  `/lm` runs are far too slow for a synchronous response (C6). */
export async function startAudition(id: string, opts: AuditionOptions, reqOpts?: TrainingTarget): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/audition`,
    { method: 'POST', ...jsonBody(opts) }, reqOpts,
  );
}

/** One Lyric Studio generation, offered as an audition prompt. */
export interface LsGeneration {
  id: number;
  title: string;
  caption: string;
  lyrics: string;
  bpm: number;          // 0 = unknown
  key: string;          // '' = unknown
  duration: number;     // seconds, 0 = unknown
  createdAt: string;
}

export interface LsGenerationsResponse {
  lyricsSetId: number;  // 0 = this dataset has no linked Lyric Studio album
  artist: string;
  album: string;
  generations: LsGeneration[];
}

/** Generated lyrics of the dataset's linked Lyric Studio album (persisted
 *  link, falling back to artist/album detection which then persists). */
export async function getLsGenerations(id: string, reqOpts?: TrainingReadOptions): Promise<LsGenerationsResponse> {
  return request<LsGenerationsResponse>(
    `/datasets/${encodeURIComponent(id)}/ls-generations`, undefined, reqOpts,
  );
}

/** Preview history for one dataset, newest first. */
export async function getAuditions(id: string, limit = 20, reqOpts?: TrainingReadOptions): Promise<AuditionListResponse> {
  return request<AuditionListResponse>(
    `/datasets/${encodeURIComponent(id)}/audition?limit=${encodeURIComponent(String(limit))}`, undefined, reqOpts,
  );
}

/** Decode a sample's STORED codes. Synchronous (C7) — no `/lm` call happens. */
export async function auditionSample(
  id: string,
  sampleId: string,
  format?: 'wav16' | 'mp3', reqOpts?: TrainingTarget,
): Promise<SampleAuditionResponse> {
  return request<SampleAuditionResponse>(
    `/datasets/${encodeURIComponent(id)}/samples/${encodeURIComponent(sampleId)}/audition`,
    { method: 'POST', ...jsonBody(format ? { format } : {}) }, reqOpts,
  );
}

/** Range-served preview audio. `AuditionSideResult.audioUrl` already carries
 *  this string; this helper exists for callers that only hold id + slot. */
export function previewAudioUrl(previewId: string, slot: AuditionSlot, target?: TrainingTarget): string {
  return `${trainingBase(target?.worker)}/previews/${encodeURIComponent(previewId)}/${encodeURIComponent(slot)}`;
}

// ─── Batch pipeline ────────────────────────────────────────────────────────

export async function startPipeline(input: StartPipelineInput, reqOpts?: TrainingTarget): Promise<PipelineSummary> {
  const data = await request<{ pipeline: PipelineSummary }>('/pipeline', { method: 'POST', ...jsonBody(input) }, reqOpts);
  return data.pipeline;
}

export async function listPipelines(reqOpts?: TrainingReadOptions): Promise<PipelineSummary[]> {
  const data = await request<{ pipelines: PipelineSummary[] }>('/pipeline', undefined, reqOpts);
  return data.pipelines;
}

export async function getPipeline(id: string, reqOpts?: TrainingReadOptions): Promise<PipelineSummary> {
  return request<PipelineSummary>(`/pipeline/${encodeURIComponent(id)}`, undefined, reqOpts);
}

export async function pausePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/pipeline/${encodeURIComponent(id)}/pause`, { method: 'POST' }, reqOpts);
}

export async function resumePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/pipeline/${encodeURIComponent(id)}/resume`, { method: 'POST' }, reqOpts);
}

/** Delete an ended run's history record; `withDatasets` also deletes the datasets it created. */
export async function deletePipelineRecord(id: string, withDatasets: boolean, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/pipeline/${encodeURIComponent(id)}/record${withDatasets ? '?datasets=1' : ''}`, { method: 'DELETE' }, reqOpts);
}

export async function clearFailedPipelines(ids: string[], reqOpts?: TrainingTarget): Promise<number> {
  return (await request<{ removed: number }>('/pipeline/clear-failed', { method: 'POST', ...jsonBody({ ids }) }, reqOpts)).removed;
}

/** "Run again": a new pipeline with the same folders, stages and label options. */
export async function clonePipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ pipeline: PipelineSummary }>(`/pipeline/${encodeURIComponent(id)}/clone`, { method: 'POST' }, reqOpts);
}

export const pipelineLogUrl = (id: string, target?: TrainingTarget) => `${trainingBase(target?.worker)}/pipeline/${encodeURIComponent(id)}/log`;

// ── YuE2 batch (server-owned, resumable) ───────────────────────────────
export type Yue2BatchStage = 'prepare' | 'captions' | 'cache' | 'codes' | 'sheet' | 'stems' | 'align' | 'train' | 'refine' | 'nar' | 'finish';
export type Yue2BatchItemStatus = 'pending' | 'running' | 'done' | 'failed' | 'cancelled';
export interface Yue2BatchStageResult { stage: Yue2BatchStage; jobId: string; status: Yue2BatchItemStatus; error: string | null; startedAt: number | null; finishedAt: number | null }
export interface Yue2BatchItem { datasetId: string; name: string; status: Yue2BatchItemStatus; currentStage: Yue2BatchStage | null; stages: Yue2BatchStageResult[]; error: string | null; refineRun?: string; pickStep?: number }
export interface Yue2BatchSummary {
  family?: 'yue2' | 'heartmula' | 'mm3';
  id: string;
  status: 'running' | 'paused' | 'done' | 'failed' | 'cancelled';
  items: Yue2BatchItem[];
  currentDatasetId: string | null;
  lyricTiming: boolean;
  recipe: Partial<Yue2JointTrainRequest> & Record<string, unknown>;
  createdAt: number;
  finishedAt: number | null;
  pauseRequested?: boolean;
}
export async function startYue2Batch(input: { datasetIds: string[]; lyricTiming: boolean; clearCache?: boolean; recipe: Partial<Yue2JointTrainRequest> }, reqOpts?: TrainingTarget): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>('/yue2-batch', { method: 'POST', ...jsonBody(input) }, reqOpts);
  return data.batch;
}
/** One MM3 recipe (the mm3-train-lm body, minus per-dataset fields) for every dataset, in turn. */
export async function startMm3Batch(datasetIds: string[], recipe: Mm3TrainLmRequest, reqOpts?: TrainingTarget, clearCache?: boolean): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>('/mm3-batch', { method: 'POST', ...jsonBody({ datasetIds, recipe, ...(clearCache ? { clearCache } : {}) }) }, reqOpts);
  return data.batch;
}
export async function startHeartmulaBatch(datasetIds: string[], recipe: HeartmulaTrainRequest, reqOpts?: TrainingTarget): Promise<Yue2BatchSummary> {
  const data = await request<{ batch: Yue2BatchSummary }>('/heartmula-batch', { method: 'POST', ...jsonBody({ datasetIds, recipe }) }, reqOpts);
  return data.batch;
}
export async function listYue2Batches(reqOpts?: TrainingReadOptions): Promise<Yue2BatchSummary[]> {
  const data = await request<{ batches: Yue2BatchSummary[] }>('/yue2-batch', undefined, reqOpts);
  return data.batches;
}
export async function setYue2ReviewComplete(id: string, run: string, complete: boolean): Promise<{ reviewComplete: boolean }> {
  // silent: RefinePanel's reviewed-toggle error line is the sole notifier.
  return localRequest(`/datasets/${encodeURIComponent(id)}/yue2-review-complete`, { method: 'POST', ...jsonBody({ run, complete }), silent: true });
}
/** NAR further training from each ladder's best-scored rung, then link + cleanup. */
export async function finishYue2Ladders(entries: Array<{ datasetId: string; refineRun: string }>, knee = true): Promise<Yue2BatchSummary> {
  const data = await localRequest<{ batch: Yue2BatchSummary }>('/yue2-batch/finish', { method: 'POST', ...jsonBody({ entries, knee }) });
  return data.batch;
}
/** The batch `finishYue2Ladders` just started/joined: always local (NAR
 *  further training + link + cleanup run on this machine, never a worker),
 *  so it must be read back from the local base too — the worker-aware
 *  `listYue2Batches` below never sees it. */
export async function listYue2BatchesLocal(reqOpts?: ReadOptions): Promise<Yue2BatchSummary[]> {
  const data = await localRequest<{ batches: Yue2BatchSummary[] }>('/yue2-batch', undefined, reqOpts);
  return data.batches;
}
export async function pauseYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> { await request<{ ok: boolean }>(`/yue2-batch/${encodeURIComponent(id)}/pause`, { method: 'POST' }, reqOpts); }
export async function resumeYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> { await request<{ ok: boolean }>(`/yue2-batch/${encodeURIComponent(id)}/resume`, { method: 'POST' }, reqOpts); }
export async function addToYue2Batch(id: string, datasetIds: string[], reqOpts?: TrainingTarget): Promise<void> { await request<{ batch: Yue2BatchSummary }>(`/yue2-batch/${encodeURIComponent(id)}/items`, { method: 'POST', ...jsonBody({ datasetIds }) }, reqOpts); }
export async function cancelYue2Batch(id: string, reqOpts?: TrainingTarget): Promise<void> { await request<{ ok: boolean }>(`/yue2-batch/${encodeURIComponent(id)}`, { method: 'DELETE' }, reqOpts); }

// ── Training workers (/api/workers, always this PC's server) ───────────────

export interface TrainingWorkerStatus {
  name: string; url: string; online: boolean; version?: string; versionMatch?: boolean; engine?: string; error?: string;
  commit?: string; dirty?: boolean; relation?: 'current' | 'behind' | 'diverged'; behind?: number;
  engineVersion?: string; engineBuiltAt?: string | null; gpu?: { memoryUsedMiB: number; utilization: number } | null;
  tensorCoreUnlock?: 'on' | 'off' | 'unknown';
  job?: { kind: string; dataset: string; done: number; total: number; status: string } | null; idle?: boolean;
}
export interface WorkerDispatchItem { datasetId: string; name: string; status: 'pending' | 'captioning' | 'pushing' | 'queued' | 'failed'; error: string | null; sent?: number; bytes?: number }
export interface WorkerDispatch { worker: string; family?: 'yue2' | 'mm3'; batchId: string | null; items: WorkerDispatchItem[]; running: boolean; startedAt: number }

async function workersRequest<T>(path: string, init?: TrainingInit, opts?: ReadOptions): Promise<T> {
  const { method, body } = initToArgs(init);
  return apiClient.request<T>(method, path, body, {
    signal: opts?.signal, timeout: init?.timeout, baseURL: '/api/workers', silent: init?.silent,
  });
}
export async function listTrainingWorkers(reqOpts?: ReadOptions): Promise<TrainingWorkerStatus[]> {
  return (await workersRequest<{ workers: TrainingWorkerStatus[] }>('', undefined, reqOpts)).workers;
}
/** Caption here, push, and queue each dataset on the worker's YuE2 batch. */
export async function dispatchYue2Batch(worker: string, input: { datasetIds: string[]; lyricTiming: boolean; clearCache?: boolean; recipe: Partial<Yue2JointTrainRequest> }): Promise<WorkerDispatch> {
  // silent: Yue2AitkTrainCard's batch-dispatch error line is the sole notifier.
  return (await workersRequest<{ dispatch: WorkerDispatch }>(`/${encodeURIComponent(worker)}/yue2-dispatch`, { method: 'POST', ...jsonBody(input), silent: true })).dispatch;
}
/** Push each dataset (audio, .mm3.txt captions, manifest) and queue it on the worker's MM3 batch. */
export async function dispatchMm3Batch(worker: string, input: { datasetIds: string[]; clearCache?: boolean; recipe: Mm3TrainLmRequest }): Promise<WorkerDispatch> {
  // silent: the store error line under Mm3TrainCard is the sole notifier.
  return (await workersRequest<{ dispatch: WorkerDispatch }>(`/${encodeURIComponent(worker)}/mm3-dispatch`, { method: 'POST', ...jsonBody(input), silent: true })).dispatch;
}
export async function getWorkerDispatch(worker: string, reqOpts?: ReadOptions): Promise<WorkerDispatch | null> {
  return (await workersRequest<{ dispatch: WorkerDispatch | null }>(`/${encodeURIComponent(worker)}/yue2-dispatch`, undefined, reqOpts)).dispatch;
}
/** Fetch the worker's linked adapters and link them to this PC's presets. */
export async function pullWorkerAdapters(worker: string): Promise<Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }>> {
  return (await workersRequest<{ pulled: Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }> }>(`/${encodeURIComponent(worker)}/pull`, { method: 'POST' })).pulled;
}
/** One worker's background mirror: runs it trains are copied down here file by file. */
export interface MirrorStatus { worker: string; running: boolean; lastPassAt: number | null; lastError: string | null; online: boolean; pendingFiles: number; pendingBytes: number; runs: number }
export async function getWorkerMirror(worker: string, reqOpts?: ReadOptions): Promise<MirrorStatus | null> {
  return (await workersRequest<{ mirror: MirrorStatus | null }>(`/${encodeURIComponent(worker)}/mirror`, undefined, reqOpts)).mirror;
}
/** Run one mirror pass now; resolves when the pass ends. */
export async function syncWorkerMirror(worker: string): Promise<MirrorStatus> {
  // silent: ReviewPanel's sync error line is the sole notifier.
  return (await workersRequest<{ mirror: MirrorStatus }>(`/${encodeURIComponent(worker)}/mirror`, { method: 'POST', silent: true })).mirror;
}

export async function cancelPipeline(id: string, reqOpts?: TrainingTarget): Promise<void> {
  await request<{ ok: boolean }>(`/pipeline/${encodeURIComponent(id)}`, { method: 'DELETE' }, reqOpts);
}

export async function getTrainingDefaults(reqOpts?: TrainingReadOptions): Promise<TrainingDefaults> {
  return request<TrainingDefaults>('/defaults', undefined, reqOpts);
}

// Worker update jobs always live on this PC, even while Training Studio is
// viewing a remote worker through the training proxy.
export type WorkerUpdatePhase =
  | 'preparing' | 'uploading' | 'verifying' | 'resetting'
  | 'engine-submodule' | 'server-install' | 'ui-install'
  | 'ui-build' | 'engine-build' | 'restarting'
  | 'done' | 'failed' | 'cancelled';

export interface WorkerUpdateStatus {
  id: string; worker: string; status: WorkerUpdatePhase; cancellable: boolean; lines: string[]; error?: string;
}
export async function getWorkerUpdate(worker: string, reqOpts?: ReadOptions): Promise<WorkerUpdateStatus | null> {
  return (await workersRequest<{ update: WorkerUpdateStatus | null }>(`/${encodeURIComponent(worker)}/update`, undefined, reqOpts)).update;
}
export async function startWorkerUpdate(worker: string): Promise<WorkerUpdateStatus> {
  // silent: WorkersPanel's update error line is the sole notifier.
  return (await workersRequest<{ update: WorkerUpdateStatus }>(`/${encodeURIComponent(worker)}/update`, { method: 'POST', silent: true })).update;
}
export async function cancelWorkerUpdate(worker: string): Promise<void> {
  // silent: WorkersPanel's update error line is the sole notifier.
  await workersRequest(`/${encodeURIComponent(worker)}/update`, { method: 'DELETE', silent: true });
}

export async function putTrainingDefaults(patch: Partial<TrainingDefaults>, reqOpts?: TrainingTarget): Promise<TrainingDefaults> {
  return request<TrainingDefaults>('/defaults', { method: 'PUT', ...jsonBody(patch) }, reqOpts);
}
