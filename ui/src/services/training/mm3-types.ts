// mm3-types.ts — MiniMax-Music3 training contract: presets, status, VRAM model,
// codes/LM/resume/preview requests and run records. Maintained by hand against
// the server's own types; nothing here carries a copy of a measurement.

// ─── MiniMax-Music3 training (mirrors server types.ts) ────────────────────

/** GET /api/training/datasets/:id/mm3 */
export type Mm3PresetName = 'fast' | 'balanced' | 'thorough';
export interface Mm3Preset {
  steps: number;
  lr: number;
  maxFrames: number;
  prefixFrames: number;
  prefixChunk: number;
}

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
  defaults: Mm3TrainLmRequest & {
    maxFrames: number;
    cropMode: string;
    previewEverySteps?: number;
    previewEveryMinutes?: number;
  };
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
    id: string;
    filename: string;
    durationS: number;
    lyricsChars: number;
    usableLyrics: boolean;
    held: boolean;
  }>;
}

/** One installed base. `quality` and `lossDelta` are MEASURED against f16 on an
 *  identical seed and crop — see MM3_BASE_FACTS in services/training/mm3Train.ts.
 *  `lossDelta` null means "not measured", not "no difference". */
interface Mm3BaseInfo {
  id: string;
  file: string;
  bytes: number;
  lossDelta: number | null;
  quality: 'reference' | 'excellent' | 'good' | 'fair' | 'poor';
  /** Measured excess over the fitted model — add it to any local estimate. */
  extraMb: number;
  peakMb: number;
}

interface Mm3Recommendation {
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
  hotPizza?: boolean; // PiSSA with the rank mask on the principal component (implies pissa)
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

interface Mm3RunCheckpoint {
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
interface Mm3RegularisationOptions {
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
interface Mm3PreviewOptions {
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
