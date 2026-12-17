import { readKey } from './persist';
import {
  GLOBAL_PARAM_DEFAULTS,
  normalizeMm3RefinerSettings,
  normalizeModelSelection,
  primarySa3Selection,
  type ParamState,
  type Sa3AdapterSelection,
} from './model';
import { hydrateBackendScoped } from './scopes';
import { normalizeSeed, type Seed } from '@/utils/seed';
import type { LmRepMode } from '@/types';

/** Read every persisted parameter field from localStorage. */
export function readInitialParams(): ParamState {
  return {
    ditModel: readKey('hs-ditModel', GLOBAL_PARAM_DEFAULTS.ditModel),
    lmModel: readKey('hs-lmModel', GLOBAL_PARAM_DEFAULTS.lmModel),
    vaeModel: normalizeModelSelection(
      'vaeModel',
      readKey('hs-vaeModel', GLOBAL_PARAM_DEFAULTS.vaeModel),
    ),
    lmAdapter: readKey('hs-lmAdapter', GLOBAL_PARAM_DEFAULTS.lmAdapter),
    lmAdapterScale: readKey('hs-lmAdapterScale', GLOBAL_PARAM_DEFAULTS.lmAdapterScale),
    embeddingModel: readKey('hs-embeddingModel', GLOBAL_PARAM_DEFAULTS.embeddingModel),
    adapter: readKey('hs-adapter', GLOBAL_PARAM_DEFAULTS.adapter),
    adapterScale: readKey('hs-adapterScale', GLOBAL_PARAM_DEFAULTS.adapterScale),
    // Multi-adapter stack: a list of { path, scale } applied together, each with
    // its own scale. When non-empty it supersedes the single `adapter`. Group
    // scales, adapter mode and basin re-base apply globally to the whole stack.
    adapterStack: readKey('hs-adapterStack', GLOBAL_PARAM_DEFAULTS.adapterStack),
    // Stack scaling mode:
    //  'sum'   — each entry's `scale` is its absolute scale; the engine sums them
    //            (can deliberately over-drive: Σ scale may exceed 1).
    //  'blend' — each entry's `scale` is a relative weight; the effective scales
    //            are normalised to the budget so Σ effective = adapterStackBudget,
    //            keeping combined strength constant as adapters are added.
    adapterStackMode: readKey('hs-adapterStackMode', GLOBAL_PARAM_DEFAULTS.adapterStackMode),
    adapterStackBudget: readKey('hs-adapterStackBudget', GLOBAL_PARAM_DEFAULTS.adapterStackBudget),
    // Per-section masking (P2) tuning: alignment step fraction, and 0..1 regional
    // self-attention isolation (moderate default) to stop sections inheriting the
    // first section's voice.
    adapterSectionAlignAt: readKey(
      'hs-adapterSectionAlignAt',
      GLOBAL_PARAM_DEFAULTS.adapterSectionAlignAt,
    ),
    adapterSectionIsolation: readKey(
      'hs-adapterSectionIsolation',
      GLOBAL_PARAM_DEFAULTS.adapterSectionIsolation,
    ),
    adapterMode: readKey('hs-adapterMode', GLOBAL_PARAM_DEFAULTS.adapterMode),
    // Runtime adapter delta VRAM precision: 'bf16' (full), 'q8_0' (~½), 'q4_k' (~¼).
    // Lets many stacked adapters fit in VRAM; runtime mode only.
    adapterRuntimeQuant: readKey(
      'hs-adapterRuntimeQuant',
      GLOBAL_PARAM_DEFAULTS.adapterRuntimeQuant,
    ),
    adapterRuntimeDora: readKey('hs-adapterRuntimeDora', GLOBAL_PARAM_DEFAULTS.adapterRuntimeDora),
    // Merge (low VRAM): re-encode merged weights to the base's native quant instead
    // of F32 promotion (~¼ the merged-DiT VRAM on a Q8 base). Merge mode only.
    adapterMergeLowVram: readKey(
      'hs-adapterMergeLowVram',
      GLOBAL_PARAM_DEFAULTS.adapterMergeLowVram,
    ),
    adapterGroupScales: readKey('hs-adapterGroupScales', GLOBAL_PARAM_DEFAULTS.adapterGroupScales),
    // Basin re-base: nudge a cross-base adapter into the basin of the model it was
    // trained on. rebaseSource = DiT model name (the adapter's "home base").
    // Merge mode only. Remembered across sessions.
    rebaseSource: readKey('hs-rebaseSource', GLOBAL_PARAM_DEFAULTS.rebaseSource),
    rebaseBeta: readKey('hs-rebaseBeta', GLOBAL_PARAM_DEFAULTS.rebaseBeta),
    adapterFolder: readKey('hs-adapterFolder', GLOBAL_PARAM_DEFAULTS.adapterFolder),
    // '' = server default (hot-step-cpp/adapters/lm). Point at your archive to
    // pick planner adapters from there, like the DiT adapter folder.
    lmAdapterFolder: readKey('hs-lmAdapterFolder', GLOBAL_PARAM_DEFAULTS.lmAdapterFolder),
    advancedAdapters: readKey('hs-advancedAdapters', GLOBAL_PARAM_DEFAULTS.advancedAdapters),
    // Optional 3rd output: low-step render on the bare DiT (adapter bypassed,
    // LM adapter kept, no post-processing) for A/B-ing the DiT adapter by ear.
    noAdapterRender: readKey('hs-noAdapterRender', GLOBAL_PARAM_DEFAULTS.noAdapterRender),
    adaptersOpen: readKey('hs-adaptersOpen', GLOBAL_PARAM_DEFAULTS.adaptersOpen),
    inferenceSteps: readKey('hs-inferenceSteps', GLOBAL_PARAM_DEFAULTS.inferenceSteps),
    guidanceScale: readKey('hs-guidanceScale', GLOBAL_PARAM_DEFAULTS.guidanceScale),
    cfgIntervalStart: readKey('hs-cfgIntervalStart', GLOBAL_PARAM_DEFAULTS.cfgIntervalStart),
    cfgIntervalEnd: readKey('hs-cfgIntervalEnd', GLOBAL_PARAM_DEFAULTS.cfgIntervalEnd),
    retakeSeed: readKey('hs-retakeSeed', GLOBAL_PARAM_DEFAULTS.retakeSeed),
    retakeVariance: readKey('hs-retakeVariance', GLOBAL_PARAM_DEFAULTS.retakeVariance),
    cfgCutoffRatio: readKey('hs-cfgCutoffRatio', GLOBAL_PARAM_DEFAULTS.cfgCutoffRatio),
    lmCfgCutoffRatio: readKey('hs-lmCfgCutoffRatio', GLOBAL_PARAM_DEFAULTS.lmCfgCutoffRatio),
    cacheRatio: readKey('hs-cacheRatio', GLOBAL_PARAM_DEFAULTS.cacheRatio),
    shift: readKey('hs-shift', GLOBAL_PARAM_DEFAULTS.shift),
    // DiT self-attention reach override. PARKED — the UI control is removed and
    // this is pinned to -1 (= the model's own 128). Deliberately NOT read from
    // localStorage: anyone who moved the slider while it was exposed still has a
    // value stored, and reading it back would keep silently applying an override
    // with no UI left to show or undo it. See docs/plans/attention-drift/.
    ditSlidingWindow: -1,
    // Solver / scheduler / guidance -- PER BACKEND, so does the spread below
    // cover `inferMethod`, `scheduler`, `guidanceMode`, `pluginParams` and
    // `backendParams` in one line. Declared in BACKEND_SCOPED_FIELDS above;
    // re-read on every backend switch by the subscription at the bottom of this
    // file. Changing a solver in MiniMax-Music3 mode must not touch ACE-Step's.
    ...hydrateBackendScoped(),
    seed: normalizeSeed(readKey<Seed>('hs-seed', GLOBAL_PARAM_DEFAULTS.seed)),
    randomSeed: readKey('hs-randomSeed', GLOBAL_PARAM_DEFAULTS.randomSeed),
    // `backendParams` -- backend-declared knobs (capabilities().extensions),
    // keyed by the schema's `key`. One persisted bag rather than a named field
    // per knob: the whole point of the extension mechanism is that a backend can
    // add a control WITHOUT a matching edit here. Spread into the request payload
    // below. Hydrated by the ...hydrateBackendScoped() spread above (per backend).
    // LM Seed — independent of the DiT/generation seed above, unless tied
    // via lmSeedFollowsDit (default true = original tied behavior).
    lmSeed: readKey('hs-lmSeed', GLOBAL_PARAM_DEFAULTS.lmSeed),
    lmSeedFollowsDit: readKey('hs-lmSeedFollowsDit', GLOBAL_PARAM_DEFAULTS.lmSeedFollowsDit),
    batchSize: readKey('hs-batchSize', GLOBAL_PARAM_DEFAULTS.batchSize),
    storkSubsteps: readKey('hs-storkSubsteps', GLOBAL_PARAM_DEFAULTS.storkSubsteps),
    beatStability: readKey('hs-beatStability', GLOBAL_PARAM_DEFAULTS.beatStability),
    frequencyDamping: readKey('hs-frequencyDamping', GLOBAL_PARAM_DEFAULTS.frequencyDamping),
    temporalSmoothing: readKey('hs-temporalSmoothing', GLOBAL_PARAM_DEFAULTS.temporalSmoothing),
    apgMomentum: readKey('hs-apgMomentum', GLOBAL_PARAM_DEFAULTS.apgMomentum),
    apgNormThreshold: readKey('hs-apgNormThreshold', GLOBAL_PARAM_DEFAULTS.apgNormThreshold),
    dcwEnabled: readKey('hs-dcwEnabled', GLOBAL_PARAM_DEFAULTS.dcwEnabled),
    dcwMode: readKey('hs-dcwMode', GLOBAL_PARAM_DEFAULTS.dcwMode),
    dcwLowScaler: readKey(
      'hs-dcwLowScaler',
      readKey('hs-dcwScaler', GLOBAL_PARAM_DEFAULTS.dcwLowScaler),
    ),
    dcwHighScaler: readKey('hs-dcwHighScaler', GLOBAL_PARAM_DEFAULTS.dcwHighScaler),
    latentShift: readKey('hs-latentShift', GLOBAL_PARAM_DEFAULTS.latentShift),
    latentRescale: readKey('hs-latentRescale', GLOBAL_PARAM_DEFAULTS.latentRescale),
    customTimesteps: readKey('hs-customTimesteps', GLOBAL_PARAM_DEFAULTS.customTimesteps),
    denoiseStrength: readKey('hs-denoiseStrength', GLOBAL_PARAM_DEFAULTS.denoiseStrength),
    denoiseSmoothing: readKey('hs-denoiseSmoothing', GLOBAL_PARAM_DEFAULTS.denoiseSmoothing),
    denoiseMix: readKey('hs-denoiseMix', GLOBAL_PARAM_DEFAULTS.denoiseMix),
    lssStrength: readKey('hs-lssStrength', GLOBAL_PARAM_DEFAULTS.lssStrength),
    lssVarThresh: readKey('hs-lssVarThresh', GLOBAL_PARAM_DEFAULTS.lssVarThresh),
    lssDcRemove: readKey('hs-lssDcRemove', GLOBAL_PARAM_DEFAULTS.lssDcRemove),
    autoTrimEnabled: readKey('hs-autoTrimEnabled', GLOBAL_PARAM_DEFAULTS.autoTrimEnabled),
    durationBuffer: readKey('hs-durationBuffer', GLOBAL_PARAM_DEFAULTS.durationBuffer),
    autoTrimFadeMs: readKey('hs-autoTrimFadeMs', GLOBAL_PARAM_DEFAULTS.autoTrimFadeMs),
    skipLm: readKey('hs-skipLm', GLOBAL_PARAM_DEFAULTS.skipLm),
    skipLrc: readKey('hs-skipLrc', GLOBAL_PARAM_DEFAULTS.skipLrc),
    useCotCaption: readKey('hs-useCotCaption', GLOBAL_PARAM_DEFAULTS.useCotCaption),
    lmTemperature: readKey('hs-lmTemperature', GLOBAL_PARAM_DEFAULTS.lmTemperature),
    lmCfgScale: readKey('hs-lmCfgScale', GLOBAL_PARAM_DEFAULTS.lmCfgScale),
    lmTopK: readKey('hs-lmTopK', GLOBAL_PARAM_DEFAULTS.lmTopK),
    lmTopP: readKey('hs-lmTopP', GLOBAL_PARAM_DEFAULTS.lmTopP),
    lmRepPenalty: readKey('hs-lmRepPenalty', GLOBAL_PARAM_DEFAULTS.lmRepPenalty),
    lmMinP: readKey('hs-lmMinP', GLOBAL_PARAM_DEFAULTS.lmMinP),
    lmCfgMinP: readKey('hs-lmCfgMinP', GLOBAL_PARAM_DEFAULTS.lmCfgMinP),
    lmCfgLogprob: readKey('hs-lmCfgLogprob', GLOBAL_PARAM_DEFAULTS.lmCfgLogprob),
    lmCfgRescale: readKey('hs-lmCfgRescale', GLOBAL_PARAM_DEFAULTS.lmCfgRescale),
    lmRepWindow: readKey('hs-lmRepWindow', GLOBAL_PARAM_DEFAULTS.lmRepWindow),
    lmRepMode: readKey<LmRepMode>('hs-lmRepMode', GLOBAL_PARAM_DEFAULTS.lmRepMode),
    lmDryBase: readKey('hs-lmDryBase', GLOBAL_PARAM_DEFAULTS.lmDryBase),
    lmDryMinLen: readKey('hs-lmDryMinLen', GLOBAL_PARAM_DEFAULTS.lmDryMinLen),
    lmNegativePrompt: readKey('hs-lmNegativePrompt', GLOBAL_PARAM_DEFAULTS.lmNegativePrompt),
    lmCodesStrength: readKey('hs-lmCodesStrength', GLOBAL_PARAM_DEFAULTS.lmCodesStrength),
    // LM codes window mode: 'ratio' scales by fraction of the step budget
    // (lmCodesStrength), 'steps' pins an absolute step count (lmCodesSteps).
    // Both collapse to audio_cover_strength at request build — no engine field.
    lmCodesMode: readKey('hs-lmCodesMode', GLOBAL_PARAM_DEFAULTS.lmCodesMode),
    lmCodesSteps: readKey('hs-lmCodesSteps', GLOBAL_PARAM_DEFAULTS.lmCodesSteps),
    postProcessingEnabled: readKey(
      'hs-postProcessingEnabled',
      GLOBAL_PARAM_DEFAULTS.postProcessingEnabled,
    ),
    spectralLifterEnabled: readKey(
      'hs-spectralLifterEnabled',
      GLOBAL_PARAM_DEFAULTS.spectralLifterEnabled,
    ),
    slDenoiseStrength: readKey('hs-slDenoiseStrength', GLOBAL_PARAM_DEFAULTS.slDenoiseStrength),
    slNoiseFloor: readKey('hs-slNoiseFloor', GLOBAL_PARAM_DEFAULTS.slNoiseFloor),
    slHfMix: readKey('hs-slHfMix', GLOBAL_PARAM_DEFAULTS.slHfMix),
    slTransientBoost: readKey('hs-slTransientBoost', GLOBAL_PARAM_DEFAULTS.slTransientBoost),
    slShimmerReduction: readKey('hs-slShimmerReduction', GLOBAL_PARAM_DEFAULTS.slShimmerReduction),
    masteringEnabled: readKey('hs-masteringEnabled', GLOBAL_PARAM_DEFAULTS.masteringEnabled),
    masteringReference: readKey('hs-masteringReference', GLOBAL_PARAM_DEFAULTS.masteringReference),
    timbreReference: readKey('hs-timbreReference', GLOBAL_PARAM_DEFAULTS.timbreReference),
    timbreAudioPath: readKey('hs-timbreAudioPath', GLOBAL_PARAM_DEFAULTS.timbreAudioPath),
    timbreReferenceStrength: readKey(
      'hs-timbreReferenceStrength',
      GLOBAL_PARAM_DEFAULTS.timbreReferenceStrength,
    ),
    vocalNaturalizerEnabled: readKey(
      'hs-vocalNaturalizerEnabled',
      GLOBAL_PARAM_DEFAULTS.vocalNaturalizerEnabled,
    ),
    gainOffsetDb: readKey('hs-gainOffsetDb', GLOBAL_PARAM_DEFAULTS.gainOffsetDb),
    naturalizeAmount: readKey('hs-naturalizeAmount', GLOBAL_PARAM_DEFAULTS.naturalizeAmount),
    natVibratoRate: readKey('hs-natVibratoRate', GLOBAL_PARAM_DEFAULTS.natVibratoRate),
    natVibratoDepth: readKey('hs-natVibratoDepth', GLOBAL_PARAM_DEFAULTS.natVibratoDepth),
    natFormantStrength: readKey('hs-natFormantStrength', GLOBAL_PARAM_DEFAULTS.natFormantStrength),
    natMetallicReduction: readKey(
      'hs-natMetallicReduction',
      GLOBAL_PARAM_DEFAULTS.natMetallicReduction,
    ),
    natQuantizationMask: readKey(
      'hs-natQuantizationMask',
      GLOBAL_PARAM_DEFAULTS.natQuantizationMask,
    ),
    natTransitionSmooth: readKey(
      'hs-natTransitionSmooth',
      GLOBAL_PARAM_DEFAULTS.natTransitionSmooth,
    ),
    ppVaeReencode: readKey('hs-ppVaeReencode', GLOBAL_PARAM_DEFAULTS.ppVaeReencode),
    ppVaeBlend: readKey('hs-ppVaeBlend', GLOBAL_PARAM_DEFAULTS.ppVaeBlend),
    ...normalizeMm3RefinerSettings({
      mm3RefinerEnabled: readKey('hs-mm3RefinerEnabled', GLOBAL_PARAM_DEFAULTS.mm3RefinerEnabled),
      mm3RefinerSteps: readKey('hs-mm3RefinerSteps', GLOBAL_PARAM_DEFAULTS.mm3RefinerSteps),
      mm3RefinerWindowSeconds: readKey(
        'hs-mm3RefinerWindowSeconds',
        GLOBAL_PARAM_DEFAULTS.mm3RefinerWindowSeconds,
      ),
      mm3RefinerOverlapSeconds: readKey(
        'hs-mm3RefinerOverlapSeconds',
        GLOBAL_PARAM_DEFAULTS.mm3RefinerOverlapSeconds,
      ),
      mm3RefinerMix: readKey('hs-mm3RefinerMix', GLOBAL_PARAM_DEFAULTS.mm3RefinerMix),
    }),
    stableStepOn: readKey('hs-stableStepOn', GLOBAL_PARAM_DEFAULTS.stableStepOn),
    stableStepStrength: readKey('hs-stableStepStrength', GLOBAL_PARAM_DEFAULTS.stableStepStrength),
    // Engine backend for the SA3 refine: 'auto' or 'gguf', both using GGML.
    // Old saved values normalize to auto, matching the server.
    stableStepBackend: normalizeModelSelection(
      'stableStepBackend',
      readKey('hs-stableStepBackend', GLOBAL_PARAM_DEFAULTS.stableStepBackend),
    ),
    // StableStep DoRA adapters: [{name, scale, enabled}] — persisted selection
    stableStepAdapters: readKey('hs-stableStepAdapters', GLOBAL_PARAM_DEFAULTS.stableStepAdapters),
    sa3Adapters: primarySa3Selection(readKey<Sa3AdapterSelection[]>('hs-sa3Adapters', [])),
    // Preserve source dynamics: envelope-match refined audio to the source
    stableStepPreserveDynamics: readKey(
      'hs-stableStepPreserveDynamics',
      GLOBAL_PARAM_DEFAULTS.stableStepPreserveDynamics,
    ),
    // PP-VAE re-encode of the vocal stem — OFF by default: the round trip is
    // lossy above ~4 kHz (see stableStepVocalPpVae in postProcessing.ts)
    stableStepVocalPpVae: readKey(
      'hs-stableStepVocalPpVae',
      GLOBAL_PARAM_DEFAULTS.stableStepVocalPpVae,
    ),
    // Taste trim on the recombined vocal. 0 keeps the source mix's own
    // vocal-to-bed ratio, which the server re-establishes after the refine.
    stableStepVocalTrimDb: readKey(
      'hs-stableStepVocalTrimDb',
      GLOBAL_PARAM_DEFAULTS.stableStepVocalTrimDb,
    ),
    // Source blending: 'off' | 'crossover' (source lows + refined highs) | 'mix'
    stableStepBlendMode: readKey(
      'hs-stableStepBlendMode',
      GLOBAL_PARAM_DEFAULTS.stableStepBlendMode,
    ),
    stableStepCrossoverHz: readKey(
      'hs-stableStepCrossoverHz',
      GLOBAL_PARAM_DEFAULTS.stableStepCrossoverHz,
    ),
    stableStepCrossoverWidthHz: readKey(
      'hs-stableStepCrossoverWidthHz',
      GLOBAL_PARAM_DEFAULTS.stableStepCrossoverWidthHz,
    ),
    stableStepMix: readKey('hs-stableStepMix', GLOBAL_PARAM_DEFAULTS.stableStepMix),
    // SA3 refine seed: follows the generation seed by default (LM-seed pattern)
    stableStepSeed: readKey('hs-stableStepSeed', GLOBAL_PARAM_DEFAULTS.stableStepSeed),
    stableStepSeedFollowsDit: readKey(
      'hs-stableStepSeedFollowsDit',
      GLOBAL_PARAM_DEFAULTS.stableStepSeedFollowsDit,
    ),
    // SA3 sampler: steps + Lua solver/scheduler/guidance routing. Deliberately
    // SEPARATE fields from the generation-side inferMethod/scheduler/guidanceMode
    // — StableStep is a post-processing refine, and tying its sampler to the DiT's
    // would mean changing one silently changes the other.
    stableStepSteps: readKey('hs-stableStepSteps', GLOBAL_PARAM_DEFAULTS.stableStepSteps),
    stableStepSolver: readKey('hs-stableStepSolver', GLOBAL_PARAM_DEFAULTS.stableStepSolver),
    stableStepScheduler: readKey(
      'hs-stableStepScheduler',
      GLOBAL_PARAM_DEFAULTS.stableStepScheduler,
    ),
    stableStepGuidanceMode: readKey(
      'hs-stableStepGuidanceMode',
      GLOBAL_PARAM_DEFAULTS.stableStepGuidanceMode,
    ),
    stableStepGuidanceScale: readKey(
      'hs-stableStepGuidanceScale',
      GLOBAL_PARAM_DEFAULTS.stableStepGuidanceScale,
    ),
    coverArtEnabled: readKey('hs-coverArtEnabled', GLOBAL_PARAM_DEFAULTS.coverArtEnabled),
    coverArtSubject: readKey('hs-coverArtSubject', GLOBAL_PARAM_DEFAULTS.coverArtSubject),
    qualityEvalEnabled: readKey('hs-qualityEvalEnabled', GLOBAL_PARAM_DEFAULTS.qualityEvalEnabled),
    qualityEvalTarget: readKey('hs-qualityEvalTarget', GLOBAL_PARAM_DEFAULTS.qualityEvalTarget),

    // Dynamic Lua plugin params -- `pluginParams`, hydrated per backend by the
    // ...hydrateBackendScoped() spread above (BACKEND_SCOPED_FIELDS).

    // Whisper Lyrics Transcription
    whisperLyricsEnabled: readKey(
      'hs-whisperLyricsEnabled',
      GLOBAL_PARAM_DEFAULTS.whisperLyricsEnabled,
    ),
    whisperModel: readKey('hs-whisperModel', GLOBAL_PARAM_DEFAULTS.whisperModel),
    whisperLanguage: readKey('hs-whisperLang', GLOBAL_PARAM_DEFAULTS.whisperLanguage),
    whisperBeamSize: readKey('hs-whisperBeam', GLOBAL_PARAM_DEFAULTS.whisperBeamSize),
    whisperIsolateVocals: readKey('hs-whisperIsolate', GLOBAL_PARAM_DEFAULTS.whisperIsolateVocals),

    // YuE2 forced alignment (capabilities.features.forcedAlignment). Off by
    // default: it is a second model (1.26 GB) and a second forward over the
    // whole track, which nobody should pay for without asking.
    yue2AlignLyrics: readKey('hs-yue2AlignLyrics', GLOBAL_PARAM_DEFAULTS.yue2AlignLyrics),

    // Postprocess plugin (replaces built-in VAE tiled decoder)
    postprocessEnabled: readKey('hs-postprocessEnabled', GLOBAL_PARAM_DEFAULTS.postprocessEnabled),
    postprocessPlugin: readKey('hs-postprocessPlugin', GLOBAL_PARAM_DEFAULTS.postprocessPlugin),

    // Final Normalizer (LUFS) — runs last, after the VST chain and mastering
    lufsEnabled: readKey('hs-lufsEnabled', GLOBAL_PARAM_DEFAULTS.lufsEnabled),
    lufsPreset: readKey('hs-lufsPreset', GLOBAL_PARAM_DEFAULTS.lufsPreset),
    lufsTarget: readKey('hs-lufsTarget', GLOBAL_PARAM_DEFAULTS.lufsTarget),
    lufsCeilingDb: readKey('hs-lufsCeilingDb', GLOBAL_PARAM_DEFAULTS.lufsCeilingDb),
  };
}
