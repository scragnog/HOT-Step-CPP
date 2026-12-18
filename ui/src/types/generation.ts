/** How the LM repetition penalty is turned into a per-code logit adjustment.
 *  'presence'  — legacy: one flat penalty per distinct code in the window.
 *  'frequency' — penalty^occurrences, so loops are hit far harder than one-offs.
 *  'dry'       — penalise only codes that would extend a verbatim recent cycle. */
export type LmRepMode = 'presence' | 'frequency' | 'dry';

/** StableStep refine backend and source-blend mode — named so the store's
 *  GLOBAL_PARAM_DEFAULTS entries can carry the setter's union without a
 *  narrowing cast at each call site. */
export type StableStepBackend = 'auto' | 'gguf';
type StableStepBlendMode = 'off' | 'crossover' | 'mix';

/** Parameters sent to the generation API */
/**
 * What the params store emits when it freezes a request: the live form values
 * plus the fields that do not apply to the current backend or sampler, written
 * as an explicit `undefined` so a queued request cannot inherit a later change.
 *
 * That is a different contract from the form's own `GenerationParams`, where an
 * absent key means "use the default": here `undefined` is information. So every
 * field may be present AND undefined, which `Partial<GenerationParams>` cannot
 * express once `exactOptionalPropertyTypes` is on.
 */
export type GenerationParamsSnapshot = {
  [K in keyof GenerationParams]?: GenerationParams[K] | undefined;
};

export interface GenerationParams {
  // Content
  caption: string;
  lyrics: string;
  instrumental: boolean;
  title?: string;
  artist?: string;
  subject?: string;

  // Metadata
  bpm: number;
  duration: number;
  keyScale: string;
  timeSignature: string;
  vocalLanguage: string;

  // LM settings
  skipLm: boolean;
  lmTemperature: number;
  lmCfgScale: number;
  lmTopK: number;
  lmTopP: number;
  lmNegativePrompt: string;
  /** LM repetition penalty (>1 enables) + lookback window in codes. */
  lmRepPenalty?: number;
  /** Code-phase min-p and opt-in CFG refinements (0/false = off). */
  lmMinP?: number;
  lmCfgMinP?: number;
  lmCfgLogprob?: boolean;
  lmCfgRescale?: number;
  lmRepWindow?: number;
  /** How the penalty is applied: 'presence' (legacy), 'frequency', or 'dry'. */
  lmRepMode?: LmRepMode;
  /** 'dry' only. */
  lmDryBase?: number;
  lmDryMinLen?: number;
  useCotCaption: boolean;
  skipLrc?: boolean; // Skip LRC (timed-lyrics) generation
  /** YuE2: a lead sheet the user previewed and approved. The engine skips its
   *  own plan stage and renders this score (needs cot melody/full). */
  yue2Abc?: string;

  // DiT settings
  inferenceSteps: number;
  guidanceScale: number;
  cfgIntervalStart?: number;
  cfgIntervalEnd?: number;
  retakeSeed?: number;
  retakeVariance?: number;
  cfgCutoffRatio?: number;
  lmCfgCutoffRatio?: number;
  cacheRatio?: number;
  shift: number;
  /** DiT self-attention window in tokens for the 16 windowed layers.
   *  Omitted/-1 = the model's own 128 (±10.2 s); 0 = full attention. */
  ditSlidingWindow?: number;
  inferMethod: string;
  scheduler: string;
  guidanceMode: string;

  // Seed (DiT / generation phase)
  seed: number | string; // decimal string above 2^53 (utils/seed.ts)
  randomSeed: boolean;

  // LM Seed — independent from the seed above. Controls the LM phase's
  // caption/lyrics/audio-code sampling. When lmSeedFollowsDit is true
  // (default), lmSeed is ignored and the LM seed is tied to the DiT seed —
  // the original engine behavior: locked seed -> both deterministic,
  // random -> both random. Set lmSeedFollowsDit to false to use lmSeed as
  // an independent fixed value instead.
  lmSeed?: number;
  lmSeedFollowsDit?: boolean;

  // Batch
  batchSize: number;

  // Model selection
  ditModel: string;
  lmModel: string;
  vaeModel: string;
  embeddingModel?: string;

  // Adapter
  loraPath: string;
  loraScale: number;
  /** Planner-LM adapter (runtime LoRA on the 5Hz LM): path/registry name + scale. */
  lmAdapter?: string;
  lmAdapterScale?: number;
  /** Multi-adapter stack: applied together, each with its own scale. When set
   *  (and non-empty) it supersedes the single loraPath/loraScale. */
  loraStack?: { path: string; scale: number }[];
  /** Stack scaling mode ('sum' | 'blend') and combined-strength budget — reused
   *  for per-section masking weight transforms. */
  adapterStackMode?: string;
  adapterStackBudget?: number;
  /** Per-section masking: alignment-timing fraction + (dormant) isolation flag. */
  adapterSectionAlignAt?: number;
  adapterSectionIsolation?: number;
  /** Runtime-mode delta quantization ('bf16' | 'q8_0' | 'q4_0' | aliased 'q4_k'). */
  adapterRuntimeQuant?: string;
  adapterRuntimeDora?: boolean;
  /** Merge-mode low-VRAM storage: re-encode merged weights to the base's native
   *  quant instead of F32 promotion. */
  adapterMergeLowVram?: boolean;
  /** Optional 3rd output: raw 20-step render on the bare DiT (adapter bypassed,
   *  LM adapter kept, no post-processing) for A/B-ing the DiT adapter. */
  noAdapterRender?: boolean;
  /** Basin re-base: source DiT model name + nudge strength (merge mode only). */
  rebaseSource?: string;
  rebaseBeta?: number;
  adapterGroupScales?: {
    self_attn: number;
    cross_attn: number;
    mlp: number;
    cond_embed: number;
    time_embed: number;
    proj_in: number;
  };
  adapterMode: string; // "merge", "runtime", or "runtime_lowrank"

  // Trigger word (applied server-side to caption). triggerWords carries every
  // loaded adapter's trigger; triggerWord is their joined form (back-compat).
  triggerWord?: string;
  triggerWords?: string[];
  triggerPlacement?: 'prepend' | 'append' | 'replace';
  // Per-adapter triggers with the position each one was TRAINED at, so a stack
  // can mix prepend and append. Preferred over the flat fields above, which are
  // kept for saved presets. docs/plans/2026-07-28-adapter-trigger-embedding.md
  triggerSpecs?: Array<{
    word: string;
    placement: 'prepend' | 'append' | 'replace';
    source?: 'embedded' | 'filename' | 'override' | 'none';
  }>;

  // Task type
  taskType: string;
  trackName?: string;

  // Cover/repaint
  sourceAudioUrl?: string;
  audioCoverStrength?: number;
  coverNoiseStrength?: number;
  coverNoiseMethod?: string;
  repaintingStart?: number;
  repaintingEnd?: number;
  sourceLatentUrl?: string; // HSLAT latent file URL (skips VAE encode)

  // Post-processing master toggle
  postProcessingEnabled?: boolean;

  // Post-processing — Spectral Lifter (native C++ in engine)
  spectralLifterEnabled?: boolean;
  slDenoiseStrength?: number; // 0.0–1.0, gate aggressiveness
  slNoiseFloor?: number; // 0.01–0.5, residual leakage
  slHfMix?: number;
  slTransientBoost?: number;
  slShimmerReduction?: number;
  masteringEnabled?: boolean;
  masteringReference?: string;
  timbreReference?: boolean | string; // true = reuse mastering ref, string = dedicated timbre audio path
  timbreReferenceStrength?: number; // ACE only; absent = 1

  // Pre-VST gain offset (dB adjustment to unmastered track before VST chain)
  gainOffsetDb?: number; // -10 to +10, 0 = no change

  // Solver sub-parameters (conditional on selected solver)
  storkSubsteps?: number;
  beatStability?: number;
  frequencyDamping?: number;
  temporalSmoothing?: number;

  // Guidance sub-parameters (conditional on guidance mode)
  apgMomentum?: number;
  apgNormThreshold?: number;

  // Latent post-processing (applied after DiT, before VAE decode)
  latentShift?: number; // 0.0 = no bias
  latentRescale?: number; // 1.0 = no scaling
  customTimesteps?: string; // CSV of descending floats, overrides scheduler

  // Post-VAE spectral denoiser
  denoiseStrength?: number; // 0.0 = off, 1.0 = max suppression
  denoiseSmoothing?: number; // 0.0 = sharp gate, 1.0 = very smooth
  denoiseMix?: number; // 0.0 = all dry, 1.0 = all denoised

  // LSS: Latent Spectral Suppressor (pre-VAE latent channel gate, MDMAchine)
  lssStrength?: number; // 0.0 = off; attenuation floor is 1-strength
  lssVarThresh?: number; // relative variance threshold (default 0.15)
  lssDcRemove?: boolean; // per-channel DC removal while LSS active

  // Duration buffer + auto-trim
  autoTrimEnabled?: boolean; // Enable silence-detection trimming
  durationBuffer?: number; // Extra seconds added to generation duration (default 15)
  autoTrimFadeMs?: number; // Fade-out length in ms (default 2000 for forced, 500 for gap-detected)

  // Vocal Naturalizer (5-stage DSP humanisation, applied to full mix)
  vocalNaturalizerEnabled?: boolean;
  naturalizeAmount?: number; // 0.0–1.0 master intensity
  natVibratoRate?: number; // 3.0–7.0 Hz
  natVibratoDepth?: number; // 0.0–1.0
  natFormantStrength?: number; // 0.0–1.0
  natMetallicReduction?: number; // 0.0–1.0
  natQuantizationMask?: number; // 0.0–1.0
  natTransitionSmooth?: number; // 0.0–1.0

  // PP-VAE re-encode (spectral cleanup via post-processing VAE)
  ppVaeReencode?: boolean;
  ppVaeBlend?: number; // 0.0 = fully PP-VAE, 1.0 = fully original

  // StableStep (SA3 SDEdit refine of the instrumental)
  mm3RefinerEnabled?: boolean;
  mm3RefinerSteps?: number;
  mm3RefinerWindowSeconds?: number;
  mm3RefinerOverlapSeconds?: number;
  mm3RefinerMix?: number;
  stableStepOn?: boolean;
  stableStepStrength?: number; // 0.10–0.60 init noise level (default 0.3)
  stableStepBackend?: StableStepBackend; // engine backend (default 'auto')
  stableStepAdapters?: Array<{ name: string; scale: number }>; // DoRA adapters (GGML backend only)
  sa3Adapters?: Array<{ name: string; scale: number }>; // DoRA adapters for primary SA3 generation
  stableStepPreserveDynamics?: boolean; // envelope-match refined audio to source dynamics
  stableStepVocalPpVae?: boolean; // re-encode the vocal stem through PP-VAE (default off — lossy)
  stableStepVocalTrimDb?: number; // taste trim on the recombined vocal, dB (default 0)
  stableStepBlendMode?: StableStepBlendMode; // source blending mode
  stableStepCrossoverHz?: number; // crossover center (crossover mode)
  stableStepCrossoverWidthHz?: number; // transition width (crossover mode)
  stableStepMix?: number; // 0 = pure AS1.5 .. 1 = pure SA3 (mix mode)
  stableStepSeed?: number; // fixed SA3 refine seed (override mode)
  stableStepSeedFollowsDit?: boolean; // true (default) = follow generation seed
  // SA3 sampler routing (engine: sa3-refine.h Sa3PluginParams). All optional —
  // absent means the original ping-pong/euler refine path.
  stableStepSteps?: number; // sampler steps (engine default 8)
  stableStepSolver?: string;
  stableStepScheduler?: string;
  stableStepGuidanceMode?: string;
  stableStepGuidanceScale?: number;
  stableStepPluginParams?: Record<string, string | number>;

  // DCW (Dynamic CFG Weighting)
  dcwEnabled?: boolean;
  dcwMode?: string; // 'single' | 'double'
  dcwScaler?: number;
  dcwHighScaler?: number;

  // Cover/style caption (used by Cover Studio)
  style?: string;

  // Source tracking — which UI mode originated the generation
  source?: string; // 'create' | 'lyric-studio' | 'cover-studio'

  // Lua plugin dynamic params
  pluginParams?: Record<string, string | number | boolean>;

  // Cover Art auto-generation
  coverArtEnabled?: boolean;
  coverArtSubject?: string; // Override the auto-generated image subject

  // Audio Quality Evaluator
  qualityEvalEnabled?: boolean;
  qualityEvalTarget?: 'unmastered' | 'mastered' | 'both';

  // Final Normalizer — LUFS, the last audio-modifying stage in the chain
  lufsEnabled?: boolean;
  lufsTarget?: number; // target integrated LUFS (e.g. -14)
  lufsCeilingDb?: number; // peak ceiling for its limiter, dBFS (default -1)

  // Postprocess plugin (replaces built-in VAE tiled decoder)
  postprocessPlugin?: string;

  // Whisper Lyrics Transcription
  whisperLyricsEnabled?: boolean;
  yue2AlignLyrics?: boolean;
  whisperModel?: string;
  whisperLanguage?: string;
  whisperBeamSize?: number;
  whisperIsolateVocals?: boolean;

  // Multi-backend: which engine backend this request targets ('ace', future:
  // 'minimax-m3', ...). See docs/plans/multi-backend-architecture.md §4.5.
  backend?: string;
}
