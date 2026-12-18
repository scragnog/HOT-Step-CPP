// Flash adapter training contracts shared by the Node server and the React UI
// (types and constants only). HOTSTEP-1582 (W4), plan: HOTSTEP-1510.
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
//   POST   /datasets/:id/flash-previews/render       <- { run, step }, -> { previews: FlashLadderPreview[] }  (step 0 = base)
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
export const FLASH_JOB_KINDS = ['flash-prepare', 'flash-train'] as const;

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

export type FlashTargets = 'hard' | 'soft';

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
  /** Songs held out of training (the last n by id). 0 trains on all of them. */
  holdout: number;
  /** `soft` passes `--soft` and needs the head's top-8 files from flash-prepare. */
  targets: FlashTargets;
  /** Chance a music step trains a song that has an ABC score without it, as YuE2's ABC dropout.
   *  Default 0.5. A song without a score always trains without one. */
  abcDropout?: number;
  /** Every n-th step trains a song's score text instead of its music; 0 = never. Absent on runs
   *  from before score training. The default for new runs is 5. */
  scoreEvery?: number;
}

export const FLASH_RECIPE_DEFAULTS: Required<FlashRecipe> = {
  steps: 1000, saveEvery: 250, rank: 32, alpha: 32, learningRate: 8e-5, weightDecay: 0,
  adapterType: 'lora', lokrDim: 32, lokrFactor: 8,
  warmup: 25, window: 512, depth: 2, seed: 1, holdout: 0, targets: 'hard', abcDropout: 0.5, scoreEvery: 5,
};

/** Score settings for saved recipes that predate ABC training. */
export const FLASH_LEGACY_ABC_SETTINGS = { abcDropout: 1, scoreEvery: 0 } as const;

/** Derived total steps are clamped after allowing for score steps. Balanced targets
 *  10 music passes, the recipe that passed by ear on two albums. */
export const FLASH_STEP_LIMITS = { min: 300, max: 3000 } as const;
export const FLASH_PRESET_IDS = ['hot-approved', 'fast', 'balanced', 'thorough'] as const;
export type FlashPresetId = typeof FLASH_PRESET_IDS[number];
export const FLASH_PRESET_PASSES = { fast: 5, balanced: 10, thorough: 15 } as const;
export const FLASH_HOT_APPROVED = { steps: 2000, saveEvery: 200, rank: 64, alpha: 64, adapterType: 'lora' } as const;
export const FLASH_PRESET_HEARD: Record<FlashPresetId, boolean> = { 'hot-approved': true, fast: false, balanced: true, thorough: false };

/** Steps for a number of passes over `tokens` prepared tokens, clamped to FLASH_STEP_LIMITS. */
export function flashStepsForPasses(tokens: number, window: number, passes: number, scoreEvery = 0): number {
  const perPass = Math.max(1, tokens / Math.max(1, window));
  const musicSteps = Math.round(passes * perPass);
  // The trainer schedules a score step at each multiple of scoreEvery.
  const steps = scoreEvery >= 2 ? Math.floor(musicSteps * scoreEvery / (scoreEvery - 1)) : musicSteps;
  return Math.min(FLASH_STEP_LIMITS.max, Math.max(FLASH_STEP_LIMITS.min, steps));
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
  /** Fixed seed of the first take at every rung, so rungs compare like with like. */
  seed: number;
  /** Dataset sample whose caption and lyrics the previews use; absent = the first sung track. */
  songId?: string;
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
  /** Transcribe missing lead sheets without preparing music tokens. */
  sheetOnly?: boolean;
}

export interface FlashTrainRequest {
  recipe: Partial<FlashRecipe>;
  trainDit?: boolean;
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
  /** Encoder registry id when every song has a latent from the same encoder. */
  latentEncoderId?: string;
  preparedAt: string;
  /** The dataset changed (revision or sample list) after this was prepared. */
  stale: boolean;
}

export type FlashRunState = 'running' | 'finished' | 'stopped' | 'failed';

export interface FlashRunSummary {
  run: string;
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
  dit?: { encoderId: string; state: 'pending' | 'running' | 'finished'; checkpoints: Array<{ step: number; ref: string; previewUrl?: string }> };
}

export interface FlashStatusResponse {
  /** False on Vulkan, HIP, CPU and unknown engines: Train is disabled with `blockedReason`. */
  trainable: boolean;
  blockedReason?: string;
  engineBackend: string;
  /** Registry file ids the prepare or train stage needs that are not installed. */
  missingModels: string[];
  latentEncoders: Array<{ id: string; name: string; installed: boolean }>;
  sheets: { total: number; scored: number; missing: number; model: string; missingModels: string[] };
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
  /** Dataset samples the previews can use (sung, with a caption). */
  previewSongs: Array<{ id: string; title: string }>;
}

/** What "Use this rung" offers to remove: YuE2's cleanup plan, with no caches (the corpus stays). */
export interface FlashCleanupPlan {
  run: string; step: number; keep: string;
  caches: FlashCleanupItem;
  /** Other rungs' adapters and their ~375 MB `state-step*.bin` files. */
  otherCheckpoints: FlashCleanupItem;
  otherRuns: FlashCleanupItem;
  /** This run's chosen state file: removing it ends the run's resumability. */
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
  /** Cleanup removed the audio. */
  pruned?: boolean;
}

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
  previews: FlashLadderPreview[];
  /** Blind letter per checkpoint step. */
  blindLabels: Record<string, string>;
  scores: FlashRungScore[];
  album: FlashAlbumScore | null;
  /** The run's training loss, thinned to at most 600 points, for the chart on a finished run. */
  loss: FlashLossPoint[];
  holdout: FlashLossPoint[];
  recipe: FlashRecipe;
}
