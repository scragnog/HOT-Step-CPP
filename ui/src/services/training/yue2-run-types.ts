// yue2-run-types.ts — YuE2 preprocessing, training, joint-run and AITK request
// and run-record shapes.
import type {
  Yue2CaptionMode,
  Yue2NarTarget,
  Yue2OptimOptions,
  Yue2PresetName,
  Yue2VaeVariant,
} from './yue2-types';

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
  plannerGate?: {
    every?: number;
    minEpochs?: number;
    patience?: number;
    epsilon?: number;
    evalSeed?: number;
    holdoutIds?: string[];
  };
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

interface Yue2AitkCheckpointRecord {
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
  score?: {
    verdict: string;
    reason: string;
    bars: number;
    vocalShare: number;
    sections: string[];
    /** Legibility flags on a plan the verdict passed (riff loops, few pitches, one chord, sections short of the lyric), worst first. */
    flags?: string[];
  };
  /** Planner re-plan attempts behind this take's accepted seed. */
  /** `clean` (2026-09-27): the rendered plan passed the judge AND carries no
   *  legibility flags. false = every attempt was flagged or broken, and the
   *  least-flagged one was rendered anyway. Absent on older records. */
  plan?: {
    seed: number;
    accepted: boolean;
    clean?: boolean;
    attempts: Array<{ seed: number; verdict: string; reason: string; flags?: string[] }>;
  };
  /** Composer re-plans behind this take. */
  composerReplans?: number;
  /** Shared-sheet ladders: 'own' = this rung's plan; 'shared' = the ladder's lead sheet from sheetStep. */
  sheet?: 'own' | 'shared';
  sheetStep?: number;
  /** 'fixed': the ladder's seed, the same on every rung; 'random': a fresh seed. */
  seedKind?: 'fixed' | 'random';
  /** The rung whose planner (AR) wrote this take, when not `step` (the decoder's rung). */
  arStep?: number;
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
interface Yue2RunCheckpoint {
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
