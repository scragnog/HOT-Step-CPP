// yue2-types.ts — YuE2 NAR (planner) targets, modes, status, VRAM model and the
// optimizer defaults shared with the AR half. Defaults and coefficients arrive
// from the server; nothing here carries its own copy of a measurement.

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

/** Coefficients behind a run's `peakMb`, fitted to two measured anchors
 *  (rank 128 -> 17.0 GB, rank 256 -> 19.6 GB, bf16 base included in both). */
interface Yue2VramModel {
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

interface Yue2Defaults extends Yue2OptimOptions {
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
