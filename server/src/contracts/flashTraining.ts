// Flash adapter training contracts shared by the Node server and the React UI
// and their pure helpers. HOTSTEP-1582 (W4), plan: HOTSTEP-1510.
//
// The server half (prepare and train runners, run folders, ladder, scores) and the
// UI half (Training Studio target `flash`) build on these. Change this file first,
// in the same commit as the code that needs the change.
//
// Routes these types describe (all scoped by the dataset, never by a path the
// browser supplies), mounted under /api/training:
//   GET    /datasets/:id/flash                       -> FlashStatusResponse
//   GET    /flash-review                             -> { rows: FlashReviewRow[] }  (every dataset's runs, newest first)
//   POST   /datasets/:id/flash-prepare               <- FlashPrepareRequest, -> { jobId, job }  (202)
//   POST   /datasets/:id/flash-train                 <- FlashTrainRequest,   -> FlashTrainStarted & { job }  (202)
//   GET    /datasets/:id/flash-previews?run=         -> FlashLadderResponse
//   GET    /datasets/:id/flash-previews/score?run=&take= -> FlashPreviewScoreResponse
//   POST   /datasets/:id/flash-previews/render       <- { run, step }, -> { previews: FlashLadderPreview[] }  (step 0 = base)
//   POST   /datasets/:id/flash-follow                <- { run }, -> { jobId, job }  (202; the score check)
//   GET    /flash/preview?run=&file=                 -> audio bytes
//   DELETE /datasets/:id/flash-runs/:run             -> { run, unlinked }
//   POST   /datasets/:id/flash-review-complete       <- { run, complete }, -> { reviewComplete }
//   POST   /flash-batch                              <- FlashBatchRequest, -> { batch }  (202; Train multiple,
//          run by services/training/yue2BatchRunner.ts as family 'flash', listed under /yue2-batch)
//   POST   /ops/flash/score | /ops/flash/album | /ops/flash/select | /ops/flash/cleanup
//          (registerTrainingOperations('flash'), under /api/training/ops; select and cleanup take the
//          same snapshot envelope as MM3's: { datasetId, runName, step[, blindLabel, choice] } -> select
//          returns { ref, plan: FlashCleanupPlan }, cleanup returns { freedBytes, done })
// Stopping a run is the generic job cancel; the trainer then saves its state and the
// run can be continued with `resumeRun`.

/** Metadata for an installed file in either Flash LM slot. */
export interface FlashLmAdapterMeta {
  flashKind: 'plan' | 'music' | 'combined' | 'unknown';
  datasetName?: string;
  runCreatedAt?: number;
  step?: number;
  kept?: true;
  trainedLm?: string;
  planAdapter?: string;
  ditAdapter?: string;
}

/** Member of TRAINING_TARGET_IDS in ./training.ts. */
export const FLASH_TARGET_ID = 'flash' as const;
export const FLASH_DEFAULT_LATENT_ENCODER = 'flash-latent-encoder-ms2-f16';
export const FLASH_ROMAN_LATENT_ENCODER = 'flash-latent-encoder-roman-v2-f16';

/** The latent encoder a prepare uses when none is chosen: MS2 if installed, else Roman V2 if installed,
 *  else MS2, so the missing-model error names the one to install. */
export function flashLatentEncoderFor(encoders: ReadonlyArray<{ id: string; installed: boolean }> | undefined): string {
  const has = (id: string) => !!encoders?.some(e => e.id === id && e.installed);
  return !has(FLASH_DEFAULT_LATENT_ENCODER) && has(FLASH_ROMAN_LATENT_ENCODER) ? FLASH_ROMAN_LATENT_ENCODER : FLASH_DEFAULT_LATENT_ENCODER;
}

/** Job kinds the Flash pipeline submits. Members of TrainingJobKind. */
export const FLASH_JOB_KINDS = ['flash-prepare', 'flash-train', 'flash-follow'] as const;

/** Optional diagnostics emitted by Flash trainers; absent when not sampled. */
export interface FlashStepStats {
  grad_norm?: number;
  adapter_norm?: number;
  t?: number;
  prefix?: number;
  abc?: boolean;
}
export type FlashJobKind = typeof FLASH_JOB_KINDS[number];

/** Runs live in `<adapters>/flash-lm-adapters/<run>/`, so every saved rung is already in
 *  the generation picker (the backend lists `*.safetensors` up to three folders deep). */
export const FLASH_ADAPTER_DIR = 'flash-lm-adapters';

/** Previews render beside training when the selected card has at least this much VRAM.
 *  Measured peaks (HOTSTEP-1585, RTX 4090): training 7.9 GB, one render 6.0 GB, both
 *  13.1 GB, so 20 GB leaves room for the desktop and the render's allocator slack.
 *  Smaller or unknown cards pause: checkpoint, stop, render, resume. */
export const FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB = 20 * 1024;

/** Joint trainer peak (HOTSTEP-1725 gate C, RTX 4090, 6 songs): the LM-alone peak plus about 3.6 GB,
 *  about 14 GB in all; rank 64 adds about 0.07 GB. The LM peak follows the longest song, and cards
 *  report a little under their nominal size, so joint needs a 24 GB card for now (same convention as
 *  the parallel preview floor). One render adds 6.0 GB. */
export const FLASH_JOINT_TRAIN_MIN_VRAM_MB = 20 * 1024;
export const FLASH_JOINT_PARALLEL_PREVIEW_MIN_VRAM_MB = 23 * 1024;

export type FlashDitMode = 'together' | 'independent';

export function flashJointTrainingFits(vramMb: number | null): boolean {
  return vramMb !== null && vramMb >= FLASH_JOINT_TRAIN_MIN_VRAM_MB;
}

export type FlashTargets = 'hard' | 'soft';

/** How much the base Flash LM's score counts against the token head's when Prepare re-ranks the music tokens
 *  (`ace-train flash-rerank --strength`). */
export const FLASH_RERANK_STRENGTH = 3;

export const FLASH_ADAPTER_TYPES = ['lora', 'lokr', 'dora'] as const;
export type FlashAdapterType = typeof FLASH_ADAPTER_TYPES[number];
export const FLASH_LOKR_LIMIT = 65_536;

/** Every flag `ace-train flash-lm-train` has, with the T2 recipe (HOTSTEP-1563) as the default. */
export interface FlashRecipe {
  steps: number;
  saveEvery: number;
  rank: number;
  /** Absent on legacy LoRA runs. */
  adapterType?: FlashAdapterType;
  lokrDim?: number;
  lokrFactor?: number;
  /** The adapter scale is alpha / rank, or alpha / dim for factored LoKr sites. */
  alpha: number;
  learningRate: number;
  weightDecay: number;
  warmup: number;
  /** Trained tokens per step. */
  window: number;
  /** Core loop visits, as the songs were rendered: 1 to 3. */
  depth: 1 | 2 | 3;
  seed: number;
  /** Songs held out of training (the last n by id), read for a held-out loss at every save. 0 trains on all
   *  of them. New runs hold out 1 on an album of FLASH_HOLDOUT_MIN_SONGS or more (flashHoldoutFor). */
  holdout: number;
  /** `soft` passes `--soft` and needs the head's top-8 files from flash-prepare. */
  targets: FlashTargets;
  /** Train on music tokens the base Flash LM re-ranked in Prepare (FLASH_RERANK_STRENGTH), for Music and the DiT.
   *  Absent on runs from before it, which trained on the token head's own picks. */
  rerank?: boolean;
  /** Chance a music step trains a song that has an ABC score without it, as YuE2's ABC dropout.
   *  Default 0.5. A song without a score always trains without one. */
  abcDropout?: number;
  /** Fraction of earlier music hidden on Music steps. Runs saved before this setting use 0. */
  historyDropout?: number;
  /** Every n-th step trains a song's score text instead of its music; 0 = never. Absent on runs
   *  from before score training. The default for new runs is 5. */
  scoreEvery?: number;
  /** Opt in to a separate plan and ABC score adapter before music training. */
  planScore?: { enabled: boolean };
  /** Plan & score stopping rule. Absent on runs and presets saved before target mode. */
  stopOn?: 'budget' | 'target';
  /** Target mode only: test every save against its written score and stop the LM after two in a row that no
   *  longer follow it. On for new target-mode runs; absent on runs from before the test, which train on. */
  scoreStop?: boolean;
  /** With `scoreStop` and Train DiT: the DiT stops at the step the score test stops the LM at. On for new runs; absent on
   *  runs from before the option, whose DiT trains on by itself. A resume may change it. */
  ditScoreStop?: boolean;
  /** The DiT's own last step, from 1 to `steps`, when Train DiT is on. Absent: the DiT trains for `steps`.
   *  Together, the DiT stops here while the LM goes on; a resume may name another value at a save. */
  ditSteps?: number;
  /** Independent mode only: the DiT trainer's own save interval. Absent: `saveEvery`. */
  ditSaveEvery?: number;
  /** The DiT adapter's alpha. New LoKr runs get their dim, a scale of 1 as LoRA's 16/16 has. Absent: 16, which LoRA and
   *  DoRA use and older LoKr runs started with. The DiT's state is tied to it, so a resume keeps what is stored. */
  ditAlpha?: number;
}

export const FLASH_RECIPE_DEFAULTS: Required<Omit<FlashRecipe, 'planScore' | 'scoreStop' | 'ditScoreStop' | 'ditSteps' | 'ditSaveEvery' | 'ditAlpha'>> = {
  steps: 1000, saveEvery: 250, rank: 32, alpha: 32, learningRate: 8e-5, weightDecay: 0,
  adapterType: 'lora', lokrDim: 32, lokrFactor: 8,
  warmup: 25, window: 512, depth: 2, seed: 1, holdout: 1, targets: 'hard', rerank: true, abcDropout: 0.5, historyDropout: 0, scoreEvery: 5, stopOn: 'budget',
};

export interface FlashPlanMeterPoint {
  step: number;
  /** Paired likeness gain (LLR against the same prompts and seeds at base). */
  score: number | null;
  se: number | null;
  /** Longest sequence of note steps shared with any training score. */
  guard: number;
  eligible: boolean;
}

/** One reading of the DiT stop meter at a save (HOTSTEP-1759), in log-loss units de-noised by 100-step block. */
export interface FlashDitMeterPoint {
  step: number;
  /** Gain over the last 500 steps, against the 500 before them. */
  recent: number;
  /** Gain from the first block to the last 500 steps. */
  total: number;
}

export interface FlashDitTarget {
  curve: FlashDitMeterPoint[];
  /** The step the DiT stopped at because its loss had levelled off. Absent while it trains, or if the budget ended it. */
  stop?: number;
}

/** Why the score test could not judge a run, which then trains to its budget: SheetSage2 is missing, the LM writes no
 *  scores, the base LM loses both songs too, or a test failed. */
export type FlashScoreStopBlock = FlashFollowProblem | 'base' | 'error';

/** What a target-mode run did, for the Train card and the Review ladder. Absent on fixed-budget runs. */
export interface FlashTargetResult {
  /** Music's budget, which it trains to unless the score test stops it. */
  steps: number;
  /** Music reached its budget (the LM's last saved step) or its stop. Until then it is still training, or was interrupted. */
  musicDone: boolean;
  /** The score test is on for this run. */
  scoreStop?: boolean;
  /** The save Music stopped at: it and the one before no longer followed the score. */
  musicStop?: number;
  /** Why the score test did not judge the run. */
  scoreStopBlocked?: FlashScoreStopBlock;
  /** The whole run finished: the DiT, if any, reached its budget or stop too. */
  done: boolean;
  /** Plan & score ran: its likeness readings, and the step it kept (0 = the base plan; absent until chosen). */
  plan?: { curve: FlashPlanMeterPoint[]; step?: number };
  /** The DiT trained: its budget and the loss readings, with the step it stopped at when the loss levelled off, or
   *  `withLm`, the step it stopped at with the LM although it had training left. */
  dit?: { budget: number; curve: FlashDitMeterPoint[]; stop?: number; withLm?: number };
}

/** Smaller albums train on every song by default: one held out would cost too large a share of them. */
export const FLASH_HOLDOUT_MIN_SONGS = 5;

/** The default hold-out for an album of `songs` songs; the contract default when the count is unknown. */
export const flashHoldoutFor = (songs?: number): number =>
  songs !== undefined && songs < FLASH_HOLDOUT_MIN_SONGS ? 0 : FLASH_RECIPE_DEFAULTS.holdout;

/** Score settings for saved recipes that predate ABC training. */
export const FLASH_LEGACY_ABC_SETTINGS = { abcDropout: 1, scoreEvery: 0 } as const;

/** Derived total steps are clamped after allowing for score steps. Balanced targets
 *  10 music passes, the recipe that passed by ear on two albums. */
export const FLASH_STEP_LIMITS = { min: 300, max: 3000 } as const;
export const FLASH_PRESET_IDS = ['hot-approved', 'fast', 'balanced', 'thorough'] as const;
export type FlashPresetId = typeof FLASH_PRESET_IDS[number];
export type FlashPassPreset = Exclude<FlashPresetId, 'hot-approved'>;
export const FLASH_PRESET_PASSES = { fast: 5, balanced: 10, thorough: 15 } as const;
/** The Train form's starting point, and what its preset button goes back to. The form also turns on Plan & score and Train
 *  DiT, in the mode the GPU has room for. Stored runs and API requests still fall back to FLASH_RECIPE_DEFAULTS. */
export const FLASH_HOT_APPROVED = { steps: 1400, saveEvery: 200, lokrDim: 128, lokrFactor: 4, alpha: 128, adapterType: 'lokr', historyDropout: 0.5,
  rerank: true, stopOn: 'target', scoreStop: true, ditScoreStop: true } as const;
export const FLASH_PRESET_HEARD: Record<FlashPresetId, boolean> = { 'hot-approved': false, fast: false, balanced: true, thorough: false };

/** Flash LM and DiT projections. Both have 18 delta and six attention layers. Loop visits share weights. */
const FLASH_MLP = [[2048, 6144], [2048, 6144], [6144, 2048]];
const FLASH_LM_DELTA = [[2048, 8192], [2048, 32], [2048, 2048], ...FLASH_MLP];
const FLASH_DIT_DELTA = [[2048, 6144], [2048, 2048], [2048, 16], [2048, 16], [2048, 2048], ...FLASH_MLP];
const FLASH_ATTN = [[2048, 4096], [2048, 512], [2048, 512], [2048, 2048], ...FLASH_MLP];

/** The smaller factor selected by the trainer's LyCORIS rule in lokr-common.h. */
function smallerLokrFactor(size: number, factor: number): number {
  if (factor > 0 && size % factor === 0) return Math.min(factor, size / factor);
  let divisor = Math.floor(Math.min(Math.sqrt(size), factor < 0 ? size : factor));
  while (size % divisor !== 0) divisor--;
  return divisor;
}

/** F32 payload of one saved adapter, excluding the safetensors header. */
export function flashAdapterBytes(recipe: Pick<FlashRecipe, 'rank' | 'adapterType' | 'lokrDim' | 'lokrFactor'>, model: 'lm' | 'dit' = 'lm'): number | null {
  const { rank, adapterType, lokrDim = FLASH_RECIPE_DEFAULTS.lokrDim, lokrFactor = FLASH_RECIPE_DEFAULTS.lokrFactor } = recipe;
  if (adapterType === 'lokr' ? !validLokr(lokrDim, lokrFactor) : !Number.isInteger(rank) || rank < 1 || rank > 256) return null;
  const siteParams = ([input, output]: number[]) => {
    if (adapterType !== 'lokr') return rank * (input + output) + (adapterType === 'dora' ? output : 0);
    const inM = smallerLokrFactor(input, lokrFactor), inN = input / inM;
    const outL = smallerLokrFactor(output, lokrFactor), outK = output / outL;
    const w2 = lokrDim < Math.max(inN, outK) / 2 ? lokrDim * (inN + outK) : inN * outK;
    return inM * outL + w2 + 1; // Per-site scale scalar.
  };
  const delta = (model === 'dit' ? FLASH_DIT_DELTA : FLASH_LM_DELTA).map(siteParams).reduce((sum, count) => sum + count, 0);
  const attention = FLASH_ATTN.map(siteParams).reduce((sum, count) => sum + count, 0);
  return 4 * (18 * delta + 6 * attention + 1); // File-wide scale scalar.
}

function validLokr(dim: number, factor: number): boolean {
  return Number.isInteger(dim) && dim >= 1 && dim <= FLASH_LOKR_LIMIT
    && Number.isInteger(factor) && factor >= -1 && factor !== 0 && factor <= FLASH_LOKR_LIMIT;
}

/** Steps for a number of passes over `tokens` prepared tokens, clamped to FLASH_STEP_LIMITS. */
export function flashStepsForPasses(tokens: number, window: number, passes: number, scoreEvery = 0): number {
  const perPass = Math.max(1, tokens / Math.max(1, window));
  const musicSteps = Math.round(passes * perPass);
  const steps = flashStepsWithCadence(musicSteps, scoreEvery);
  return Math.min(FLASH_STEP_LIMITS.max, Math.max(FLASH_STEP_LIMITS.min, steps));
}

/** Add the steps reserved for a different target at each multiple of cadence. */
export function flashStepsWithCadence(targetSteps: number, cadence: number): number {
  return cadence >= 2 ? Math.floor(targetSteps * cadence / (cadence - 1)) : targetSteps;
}

/** Passes a step count is, for the label beside the field; null when nothing is prepared. */
export function flashPassesForSteps(tokens: number, window: number, steps: number, scoreEvery = 0): number | null {
  const musicSteps = scoreEvery >= 2 ? steps - Math.floor(steps / scoreEvery) : steps;
  return tokens > 0 && window > 0 ? musicSteps * window / tokens : null;
}

/** A quarter of the steps, rounded to 25, at least 25. */
export const flashSaveEveryFor = (steps: number): number => Math.max(25, Math.round(steps / 4 / 25) * 25);

// ── Previews ─────────────────────────────────────────────────────────────

export interface FlashPreviewOptions {
  /** Render a take at every saved rung during the run. */
  enabled: boolean;
  /** Prefer rendering beside training; the runner turns it off on a card under the threshold. */
  parallel: boolean;
  /** One take with no adapter, once, before training. */
  baseline: boolean;
  /** Adapter strength for previews, 0 to 2. */
  adapterScale: number;
  /** Starting seed. Every rung uses the same seed and score after the score checks. */
  seed: number;
  /** Dataset sample whose caption and lyrics the previews use. Absent: the first sung track's caption with
   *  the newest Lyric Studio lyrics for the dataset's artist, so rungs sing words they never trained on. */
  songId?: string;
  /** 'dataset' keeps the first sung track's own lyrics when no track is picked. */
  lyricsSource?: 'dataset';
}

export const FLASH_PREVIEW_DEFAULTS: FlashPreviewOptions = {
  enabled: true, parallel: true, baseline: true, adapterScale: 1, seed: 424242,
};

// ── Requests ─────────────────────────────────────────────────────────────

export interface FlashPrepareRequest {
  /** Engine device, as for training. */
  gpuUuid?: string;
  latentEncoderId?: string;
  modelWrittenPlans?: boolean;
  /** Re-rank the music tokens with the base Flash LM once the scores are in. On unless false. */
  rerank?: boolean;
}

export interface FlashTrainRequest {
  recipe: Partial<FlashRecipe>;
  /** Compute the step budget after Prepare when the form has no token count yet. */
  passPreset?: FlashPassPreset;
  /** Installed Flash LM filename for a new run. Resume uses the run's recorded file. */
  lm?: string;
  trainDit?: boolean;
  /** Training mode for a new DiT run. Existing callers default to independent. */
  ditMode?: FlashDitMode;
  preview?: Partial<FlashPreviewOptions>;
  gpuUuid?: string;
  /** Continue a stopped run from its newest saved state (same recipe identity; steps may rise). */
  resumeRun?: string;
}

/** Train multiple: one recipe for every dataset, in order. Each dataset is prepared (skipped when
 *  its corpus is current, and has latents when `trainDit` is on), then trained as a new run. */
export interface FlashBatchRecipe extends Omit<FlashTrainRequest, 'resumeRun'> {
  /** Prepare options for datasets that need it. With `trainDit` and no encoder: the default encoder. */
  prepare?: FlashPrepareRequest;
}

export interface FlashBatchRequest {
  datasetIds: string[];
  recipe: FlashBatchRecipe;
}

/** One run on the Review page, which lists every dataset's Flash runs (a batch spreads them). */
export interface FlashReviewRow {
  datasetId: string;
  datasetName: string;
  run: string;
  state: FlashRunState;
  step: number;
  steps: number;
  /** LM rungs saved; DiT rungs when the run trained DiT. */
  checkpoints: number;
  ditCheckpoints: number | null;
  createdAt: number;
  /** The training worker it was mirrored from; null when trained here. */
  origin: string | null;
  reviewed: boolean;
  /** A rung was picked and the run cleaned up. */
  finished: boolean;
}

export interface FlashTrainStarted {
  jobId: string;
  run: string;
  /** What the runner decided at start: previews beside training, or pausing it. */
  previewMode: 'parallel' | 'pause' | 'off';
}

// ── Status ───────────────────────────────────────────────────────────────

/** The corpus was prepared with the other re-ranking setting, or at another strength. */
export const flashRerankDiffers = (prepared: Pick<FlashPreparedCorpus, 'rerank'>, rerank: boolean): boolean =>
  (prepared.rerank ?? 0) !== (rerank ? FLASH_RERANK_STRENGTH : 0);

/** The work a new run needs before it can train. Re-ranking reads the scores, so new scores mean new tokens.
 *  A song a finished pass could not transcribe is not tried again: only `scoresPending` asks for the missing scores. */
export function flashPreparationNeeded(prepared: FlashPreparedCorpus | null, trainDit: boolean, planScore: boolean, rerank: boolean): 'full' | 'scores' | undefined {
  if (!prepared?.songs || prepared.stale || (trainDit && !prepared.latentEncoderId) || flashRerankDiffers(prepared, rerank)) return 'full';
  if (planScore && (!prepared.hasAbc || prepared.scoresPending)) return rerank ? 'full' : 'scores';
}

export interface FlashPreparedCorpus {
  songs: number;
  /** Total music tokens (25 a second), the base of the pass count. */
  tokens: number;
  /** True when the head's top-8 files exist, so soft targets can run. */
  hasTopK: boolean;
  /** True when at least one manifest row carries an ABC score. */
  hasAbc: boolean;
  /** Number of corpus songs with a lead sheet; absent on older servers. */
  scoredSongs?: number;
  /** Songs without a score that no finished pass has tried: it was stopped, failed, turned off or had no transcriber. */
  scoresPending?: boolean;
  /** Encoder registry id when every song has a latent from the same encoder. */
  latentEncoderId?: string;
  /** The strength every song's tokens were re-ranked at; absent when they are the token head's own picks. */
  rerank?: number;
  preparedAt: string;
  /** The dataset changed (revision or sample list) after this was prepared. */
  stale: boolean;
}

export type FlashRunState = 'running' | 'finished' | 'stopped' | 'failed';

export interface FlashRunSummary {
  run: string;
  lm?: string;
  state: FlashRunState;
  startedAt: number;
  updatedAt: number;
  steps: number;
  /** Last saved step (0 = none). */
  step: number;
  /** A state file exists, so `resumeRun` can continue it. */
  resumable: boolean;
  checkpoints: number;
  recipe: FlashRecipe;
  preview: FlashPreviewOptions;
  target?: FlashTargetResult;
  dit?: { encoderId: string; mode?: FlashDitMode; state: 'pending' | 'running' | 'finished'; target?: FlashDitTarget; alone?: number; checkpoints: Array<{ step: number; ref: string; previewUrl?: string }> };
}

export interface FlashTrainingLm {
  filename: string;
  name: string;
}

/** Strip the GGUF precision suffix while keeping the model's checkpoint family. */
export function flashLmFamily(file: string): string {
  return file.toLowerCase().replace(/(?:[-_.](?:bf16|f16|f32|i?q[1-9][a-z0-9_]*))?\.gguf$/, '');
}

export function flashLmMismatch(trained: string | undefined, selected: string): boolean {
  return !!trained && !!selected && flashLmFamily(trained) !== flashLmFamily(selected);
}

export interface FlashStatusResponse {
  /** False on Vulkan, HIP, CPU and unknown engines: Train is disabled with `blockedReason`. */
  trainable: boolean;
  blockedReason?: string;
  engineBackend: string;
  /** Registry file ids for missing preparation files or, when no LM is installed, the stock LM. */
  missingModels: string[];
  /** Installed training LMs, with the stock family first when present. */
  lmModels: FlashTrainingLm[];
  latentEncoders: Array<{ id: string; name: string; installed: boolean }>;
  prepared: FlashPreparedCorpus | null;
  defaults: FlashRecipe;
  previewDefaults: FlashPreviewOptions;
  /** Selected card's VRAM and the preview mode a run would use now. */
  parallel: { minVramMb: number; vramMb: number | null; supported: boolean };
  runs: FlashRunSummary[];
  /** Run folder of the job running for this dataset, if any. */
  activeRun: string | null;
  /** A training worker is preparing or training this dataset in its Flash batch; its runs are
   *  copied here as they land, so the view keeps refreshing. */
  remoteActive: boolean;
  /** The DiT training weights (Flash DiT Training Pack) are installed; `trainDit` needs them. */
  ditModelInstalled: boolean;
  /** Tracks eligible for Flash Prepare, including instrumentals. */
  usableTracks: number;
  /** Eligible tracks with an ABC sidecar. */
  tracksWithScores: number;
  /** Model files required to transcribe source audio. */
  missingSheetModels: string[];
  /** Dataset samples the previews can use (sung, with a caption). */
  previewSongs: Array<{ id: string; title: string }>;
}

/** What "Use this rung" offers to remove: YuE2's cleanup plan, with no caches (the corpus stays). */
export interface FlashCleanupPlan {
  run: string; step: number; keep: string;
  keptAdapters: FlashRungAdapters;
  caches: FlashCleanupItem;
  /** Other Music and DiT checkpoints and their states. */
  otherCheckpoints: FlashCleanupItem;
  otherRuns: FlashCleanupItem;
  /** Resume files for the kept checkpoints and the Plan phase. */
  resume: FlashCleanupItem;
  otherPreviews: FlashCleanupItem;
}
export interface FlashCleanupItem { count: number; bytes: number; detail?: string[] }

/** Dataset asset block for the chips (datasetAssets.ts). */
export interface FlashDatasetAssets {
  prepared: boolean;
  songs: number;
  /** At least one run has a saved rung. */
  trained: boolean;
  runs: number;
}

// ── Ladder, scores ───────────────────────────────────────────────────────

export interface FlashLadderPreview {
  id: string;
  /** 0 for the base take. */
  step: number;
  base: boolean;
  /** Filename inside the run's previews/ folder. */
  file: string;
  audioUrl: string;
  seconds: number;
  seed: number;
  caption: string;
  /** The LM file it rendered on. */
  renderBase?: string;
  loss?: number;
  /** Wall time of the render. */
  ms: number;
  ts: number;
  /** Not the run's fixed seed: a new random take, not comparable across rungs. */
  extra: boolean;
  /** true: the LM wrote its stop token. false: it hit the length or context limit. null: not recorded. */
  endedOnItsOwn: boolean | null;
  /** The finished DiT it was heard with, on a run whose LM stopped first and whose DiT trained on. */
  ditStep?: number;
  /** Cleanup removed the audio. */
  pruned?: boolean;
  /** The take's saved record contains an ABC score. */
  hasScore?: boolean;
  /** The lyrics have words but the saved score has no vocal notes. */
  noVocalNotes?: boolean;
  /** The rung's mark comes from other songs. */
  differentTestSong?: boolean;
}

export interface FlashPreviewScoreResponse {
  abc: string;
}

/** Whisper's count against the lyrics, or why this render has no count. Never used to stop training. */
export type FlashWords = { right: number; total: number } | 'instrumental' | 'language' | 'no-model' | 'no-cli' | 'failed' | 'unclear';

/** How close one render came to its written score, as shares of the notes heard (server flashFollow.ts).
 *  Null: the score has no such voice, or too little was sung to say. */
export interface FlashFollowReading {
  seed: number;
  vocal: number | null;
  instruments: number | null;
  /** The vocal again, allowing it to be up to 30 s late or early. */
  late: number | null;
  /** The render could not be transcribed; the numbers are then null. */
  error?: string;
  /** Absent on checks made before word counting. */
  words?: FlashWords;
}
export interface FlashFollowSong extends FlashFollowReading {
  follows: boolean;
  vocalFollows: boolean;
  /** false: the base LM loses this song too, so it says nothing about a step. */
  judges: boolean;
}
export type FlashFollowMark = 'follows' | 'partly' | 'loses' | 'unknown';
/** The score check: which saved LM steps still play the score written for them. Never picks a step. */
export interface FlashFollowResult {
  base: FlashFollowSong[];
  /** Tested steps only. */
  steps: Array<{ step: number; mark: FlashFollowMark; songs: FlashFollowSong[] }>;
  /** The last tested step that follows the score. */
  lastFollowing?: number;
}
/** Why the score check cannot run: the SheetSage2 transcriber is not installed, or the run's LM writes no scores. */
export type FlashFollowProblem = 'transcriber' | 'no-score';

export interface FlashRungScore {
  run: string; step: number; checkpointDir: string; loss: number | null;
  likeness: number | null; corruption: number | null; notes: string;
  blind: boolean; blindLabel: string; updatedAt: string;
}

export type FlashTrainedDirection = 'under' | 'right' | 'over';

export interface FlashAlbumScore {
  run: string; score: number | null; instruments: FlashTrainedDirection | null; vocals: FlashTrainedDirection | null;
  notes: string; updatedAt: string;
}

export interface FlashLossPoint { step: number; loss: number }

export interface FlashRungAdapters {
  flashLmAdapter: string;
  flashPlanAdapter: string;
  flashDitAdapter: string;
}

export interface FlashAlbumAdapterPaths {
  flash_lm_adapter_path?: string | null;
  flash_plan_adapter_path?: string | null;
  flash_dit_adapter_path?: string | null;
}

export function flashAlbumAdapterParams(preset: FlashAlbumAdapterPaths | null, useLmAdapter: boolean): FlashRungAdapters {
  return {
    flashLmAdapter: useLmAdapter ? preset?.flash_lm_adapter_path || '' : '',
    flashPlanAdapter: useLmAdapter ? preset?.flash_plan_adapter_path || '' : '',
    flashDitAdapter: preset?.flash_dit_adapter_path || '',
  };
}

export interface FlashLadderResponse {
  dataset: { id: string; revision: string };
  datasetName: string;
  run: string;
  running: boolean;
  createdAt: number;
  reviewComplete: boolean;
  /** Absolute adapter path of the rung the generation picker holds, or null. */
  inUse: string | null;
  /** `ref` is the absolute adapter path the generation picker and `flashLmAdapter` carry. */
  checkpoints: Array<{ step: number; ref: string; loss?: number }>;
  planAdapter?: string;
  previews: FlashLadderPreview[];
  /** Blind letter per checkpoint step. */
  blindLabels: Record<string, string>;
  scores: FlashRungScore[];
  album: FlashAlbumScore | null;
  /** The run's training loss, thinned to at most 600 points, for the chart on a finished run. */
  loss: FlashLossPoint[];
  holdout: FlashLossPoint[];
  recipe: FlashRecipe;
  target?: FlashTargetResult;
  follow?: FlashFollowResult;
  followProblem?: FlashFollowProblem;
  /** The dataset's running job is the score check of this run. */
  following?: boolean;
}
