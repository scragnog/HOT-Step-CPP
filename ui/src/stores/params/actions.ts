import { apiClient } from '@/services/httpClient';
import { normalizeSeed, type Seed } from '@/utils/seed';
import { writeKey, scopedKey } from './persist';
import { normalizeMm3RefinerSettings, normalizeModelSelection, primarySa3Selection, type GlobalParamsActions, type GlobalParamsState, type Mm3RefinerSettings, type ParamState, type Sa3AdapterSelection } from './model';
import { toggleAdapterInStack as toggleStackEntry, withAdapterScale as setStackEntryScale, withAdapterWindow as setStackEntryWindow } from './adapters';

export function mirrorActiveModels(patch: Record<string, string>): void {
  try {
    void apiClient.put('/training/active-models', patch, { silent: true }).catch(() => {});
  } catch {
    /* never let a model change throw */
  }
}

type Setter = <K extends keyof ParamState>(key: K, storageKey: string) => (v: ParamState[K]) => void;

/** Every setter and write action of the global params store. */
export function createSetters(
  set: (partial: Partial<GlobalParamsState>) => void,
  get: () => GlobalParamsState,
  fieldSetter: Setter,
): Omit<GlobalParamsActions, 'getGlobalParams'> {
  return {
    setDitModel: (v: string) => {
      set({ ditModel: v });
      writeKey('hs-ditModel', v);
      mirrorActiveModels({ ditModel: v });
    },
    setLmModel: (v: string) => {
      set({ lmModel: v });
      writeKey('hs-lmModel', v);
      mirrorActiveModels({ lmModel: v });
    },
    setLmAdapter: fieldSetter('lmAdapter', 'hs-lmAdapter'),
    setLmAdapterScale: fieldSetter('lmAdapterScale', 'hs-lmAdapterScale'),
    setVaeModel: (v: string) => {
      const model = normalizeModelSelection('vaeModel', v);
      set({ vaeModel: model });
      writeKey('hs-vaeModel', model);
    },
    setEmbeddingModel: fieldSetter('embeddingModel', 'hs-embeddingModel'),
    setAdapter: fieldSetter('adapter', 'hs-adapter'),
    setAdapterScale: fieldSetter('adapterScale', 'hs-adapterScale'),
    setAdapterStack: fieldSetter('adapterStack', 'hs-adapterStack'),
    // The three stack rewrites live in ./params/adapters; each
    // action here is the store's half: the next array, then the persisted key.
    toggleAdapterInStack: (path: string, scale = 1.0) => {
      const next = toggleStackEntry(get().adapterStack || [], path, scale);
      set({ adapterStack: next });
      writeKey('hs-adapterStack', next);
    },
    setAdapterStackScale: (path: string, scale: number) => {
      const next = setStackEntryScale(get().adapterStack || [], path, scale);
      set({ adapterStack: next });
      writeKey('hs-adapterStack', next);
    },
    setAdapterStackWindow: (path: string, stepStart: number, stepEnd: number) => {
      const next = setStackEntryWindow(get().adapterStack || [], path, stepStart, stepEnd);
      set({ adapterStack: next });
      writeKey('hs-adapterStack', next);
    },
    setAdapterStackMode: fieldSetter('adapterStackMode', 'hs-adapterStackMode'),
    setAdapterStackBudget: fieldSetter('adapterStackBudget', 'hs-adapterStackBudget'),
    setAdapterSectionAlignAt: fieldSetter('adapterSectionAlignAt', 'hs-adapterSectionAlignAt'),
    setAdapterSectionIsolation: fieldSetter(
      'adapterSectionIsolation',
      'hs-adapterSectionIsolation',
    ),
    setAdapterMode: fieldSetter('adapterMode', 'hs-adapterMode'),
    setAdapterRuntimeQuant: fieldSetter('adapterRuntimeQuant', 'hs-adapterRuntimeQuant'),
    setAdapterRuntimeDora: fieldSetter('adapterRuntimeDora', 'hs-adapterRuntimeDora'),
    setAdapterMergeLowVram: fieldSetter('adapterMergeLowVram', 'hs-adapterMergeLowVram'),
    setAdapterGroupScales: fieldSetter('adapterGroupScales', 'hs-adapterGroupScales'),
    setRebaseSource: fieldSetter('rebaseSource', 'hs-rebaseSource'),
    setRebaseBeta: fieldSetter('rebaseBeta', 'hs-rebaseBeta'),
    setAdapterFolder: fieldSetter('adapterFolder', 'hs-adapterFolder'),
    setLmAdapterFolder: fieldSetter('lmAdapterFolder', 'hs-lmAdapterFolder'),
    setAdvancedAdapters: fieldSetter('advancedAdapters', 'hs-advancedAdapters'),
    setNoAdapterRender: fieldSetter('noAdapterRender', 'hs-noAdapterRender'),
    setAdaptersOpen: fieldSetter('adaptersOpen', 'hs-adaptersOpen'),
    setInferenceSteps: fieldSetter('inferenceSteps', 'hs-inferenceSteps'),
    setGuidanceScale: fieldSetter('guidanceScale', 'hs-guidanceScale'),
    setCfgIntervalStart: fieldSetter('cfgIntervalStart', 'hs-cfgIntervalStart'),
    setCfgIntervalEnd: fieldSetter('cfgIntervalEnd', 'hs-cfgIntervalEnd'),
    setRetakeSeed: fieldSetter('retakeSeed', 'hs-retakeSeed'),
    setRetakeVariance: fieldSetter('retakeVariance', 'hs-retakeVariance'),
    setCfgCutoffRatio: fieldSetter('cfgCutoffRatio', 'hs-cfgCutoffRatio'),
    setLmCfgCutoffRatio: fieldSetter('lmCfgCutoffRatio', 'hs-lmCfgCutoffRatio'),
    setCacheRatio: fieldSetter('cacheRatio', 'hs-cacheRatio'),
    setShift: fieldSetter('shift', 'hs-shift'),
    setDitSlidingWindow: fieldSetter('ditSlidingWindow', 'hs-ditSlidingWindow'),
    // scopedKey(): these three land in the ACTIVE backend's slot, not a shared one.
    setInferMethod: (v: string) => {
      set({ inferMethod: v });
      writeKey(scopedKey('hs-inferMethod'), v);
    },
    setScheduler: (v: string) => {
      set({ scheduler: v });
      writeKey(scopedKey('hs-scheduler'), v);
    },
    setGuidanceMode: (v: string) => {
      set({ guidanceMode: v });
      writeKey(scopedKey('hs-guidanceMode'), v);
    },
    setSeed: (v: Seed) => {
      const seed = normalizeSeed(v);
      set({ seed });
      writeKey('hs-seed', seed);
    },
    setBackendParam: (key: string, v: unknown) => {
      const next = { ...(get().backendParams || {}), [key]: v };
      set({ backendParams: next });
      writeKey(scopedKey('hs-backendParams'), next);
    },
    setRandomSeed: (v: boolean) => {
      set({ randomSeed: v });
      writeKey('hs-randomSeed', v);
      // When disabling random, snap seed away from -1 (the random sentinel)
      if (!v && get().seed === -1) {
        set({ seed: 42 });
        writeKey('hs-seed', 42);
      }
    },
    setLmSeed: fieldSetter('lmSeed', 'hs-lmSeed'),
    setLmSeedFollowsDit: fieldSetter('lmSeedFollowsDit', 'hs-lmSeedFollowsDit'),
    setBatchSize: fieldSetter('batchSize', 'hs-batchSize'),
    setStorkSubsteps: fieldSetter('storkSubsteps', 'hs-storkSubsteps'),
    setBeatStability: fieldSetter('beatStability', 'hs-beatStability'),
    setFrequencyDamping: fieldSetter('frequencyDamping', 'hs-frequencyDamping'),
    setTemporalSmoothing: fieldSetter('temporalSmoothing', 'hs-temporalSmoothing'),
    setApgMomentum: fieldSetter('apgMomentum', 'hs-apgMomentum'),
    setApgNormThreshold: fieldSetter('apgNormThreshold', 'hs-apgNormThreshold'),
    setDcwEnabled: fieldSetter('dcwEnabled', 'hs-dcwEnabled'),
    setDcwMode: fieldSetter('dcwMode', 'hs-dcwMode'),
    setDcwLowScaler: fieldSetter('dcwLowScaler', 'hs-dcwLowScaler'),
    setDcwHighScaler: fieldSetter('dcwHighScaler', 'hs-dcwHighScaler'),
    setLatentShift: fieldSetter('latentShift', 'hs-latentShift'),
    setLatentRescale: fieldSetter('latentRescale', 'hs-latentRescale'),
    setCustomTimesteps: fieldSetter('customTimesteps', 'hs-customTimesteps'),
    setDenoiseStrength: fieldSetter('denoiseStrength', 'hs-denoiseStrength'),
    setDenoiseSmoothing: fieldSetter('denoiseSmoothing', 'hs-denoiseSmoothing'),
    setDenoiseMix: fieldSetter('denoiseMix', 'hs-denoiseMix'),
    setLssStrength: fieldSetter('lssStrength', 'hs-lssStrength'),
    setLssVarThresh: fieldSetter('lssVarThresh', 'hs-lssVarThresh'),
    setLssDcRemove: fieldSetter('lssDcRemove', 'hs-lssDcRemove'),
    setAutoTrimEnabled: fieldSetter('autoTrimEnabled', 'hs-autoTrimEnabled'),
    setDurationBuffer: fieldSetter('durationBuffer', 'hs-durationBuffer'),
    setAutoTrimFadeMs: fieldSetter('autoTrimFadeMs', 'hs-autoTrimFadeMs'),
    setSkipLm: fieldSetter('skipLm', 'hs-skipLm'),
    setSkipLrc: fieldSetter('skipLrc', 'hs-skipLrc'),
    setUseCotCaption: fieldSetter('useCotCaption', 'hs-useCotCaption'),
    setLmTemperature: fieldSetter('lmTemperature', 'hs-lmTemperature'),
    setLmCfgScale: fieldSetter('lmCfgScale', 'hs-lmCfgScale'),
    setLmTopK: fieldSetter('lmTopK', 'hs-lmTopK'),
    setLmTopP: fieldSetter('lmTopP', 'hs-lmTopP'),
    setLmRepPenalty: fieldSetter('lmRepPenalty', 'hs-lmRepPenalty'),
    setLmMinP: fieldSetter('lmMinP', 'hs-lmMinP'),
    setLmCfgMinP: fieldSetter('lmCfgMinP', 'hs-lmCfgMinP'),
    setLmCfgLogprob: fieldSetter('lmCfgLogprob', 'hs-lmCfgLogprob'),
    setLmCfgRescale: fieldSetter('lmCfgRescale', 'hs-lmCfgRescale'),
    setLmRepMode: fieldSetter('lmRepMode', 'hs-lmRepMode'),
    setLmDryBase: fieldSetter('lmDryBase', 'hs-lmDryBase'),
    setLmDryMinLen: fieldSetter('lmDryMinLen', 'hs-lmDryMinLen'),
    setLmRepWindow: fieldSetter('lmRepWindow', 'hs-lmRepWindow'),
    setLmNegativePrompt: fieldSetter('lmNegativePrompt', 'hs-lmNegativePrompt'),
    setLmCodesStrength: fieldSetter('lmCodesStrength', 'hs-lmCodesStrength'),
    setLmCodesMode: fieldSetter('lmCodesMode', 'hs-lmCodesMode'),
    setLmCodesSteps: fieldSetter('lmCodesSteps', 'hs-lmCodesSteps'),
    setPostProcessingEnabled: fieldSetter('postProcessingEnabled', 'hs-postProcessingEnabled'),
    setSpectralLifterEnabled: fieldSetter('spectralLifterEnabled', 'hs-spectralLifterEnabled'),
    setSlDenoiseStrength: fieldSetter('slDenoiseStrength', 'hs-slDenoiseStrength'),
    setSlNoiseFloor: fieldSetter('slNoiseFloor', 'hs-slNoiseFloor'),
    setSlHfMix: fieldSetter('slHfMix', 'hs-slHfMix'),
    setSlTransientBoost: fieldSetter('slTransientBoost', 'hs-slTransientBoost'),
    setSlShimmerReduction: fieldSetter('slShimmerReduction', 'hs-slShimmerReduction'),
    setMasteringEnabled: fieldSetter('masteringEnabled', 'hs-masteringEnabled'),
    setMasteringReference: fieldSetter('masteringReference', 'hs-masteringReference'),
    setTimbreReference: fieldSetter('timbreReference', 'hs-timbreReference'),
    setTimbreAudioPath: fieldSetter('timbreAudioPath', 'hs-timbreAudioPath'),
    setTimbreReferenceStrength: fieldSetter(
      'timbreReferenceStrength',
      'hs-timbreReferenceStrength',
    ),
    setVocalNaturalizerEnabled: fieldSetter(
      'vocalNaturalizerEnabled',
      'hs-vocalNaturalizerEnabled',
    ),
    setGainOffsetDb: fieldSetter('gainOffsetDb', 'hs-gainOffsetDb'),
    setNaturalizeAmount: fieldSetter('naturalizeAmount', 'hs-naturalizeAmount'),
    setNatVibratoRate: fieldSetter('natVibratoRate', 'hs-natVibratoRate'),
    setNatVibratoDepth: fieldSetter('natVibratoDepth', 'hs-natVibratoDepth'),
    setNatFormantStrength: fieldSetter('natFormantStrength', 'hs-natFormantStrength'),
    setNatMetallicReduction: fieldSetter('natMetallicReduction', 'hs-natMetallicReduction'),
    setNatQuantizationMask: fieldSetter('natQuantizationMask', 'hs-natQuantizationMask'),
    setNatTransitionSmooth: fieldSetter('natTransitionSmooth', 'hs-natTransitionSmooth'),
    setPpVaeReencode: fieldSetter('ppVaeReencode', 'hs-ppVaeReencode'),
    setPpVaeBlend: fieldSetter('ppVaeBlend', 'hs-ppVaeBlend'),
    setMm3RefinerSettings: (patch: Partial<Mm3RefinerSettings>) => {
      const next = normalizeMm3RefinerSettings({ ...get(), ...patch });
      set(next);
      for (const [key, value] of Object.entries(next)) writeKey(`hs-${key}`, value);
    },
    setMm3RefinerEnabled: (v: boolean) => get().setMm3RefinerSettings({ mm3RefinerEnabled: v }),
    setMm3RefinerSteps: (v: number) => get().setMm3RefinerSettings({ mm3RefinerSteps: v }),
    setMm3RefinerWindowSeconds: (v: number) =>
      get().setMm3RefinerSettings({ mm3RefinerWindowSeconds: v }),
    setMm3RefinerOverlapSeconds: (v: number) =>
      get().setMm3RefinerSettings({ mm3RefinerOverlapSeconds: v }),
    setMm3RefinerMix: (v: number) => get().setMm3RefinerSettings({ mm3RefinerMix: v }),
    setStableStepOn: fieldSetter('stableStepOn', 'hs-stableStepOn'),
    setStableStepStrength: fieldSetter('stableStepStrength', 'hs-stableStepStrength'),
    setStableStepBackend: (v: 'auto' | 'gguf') => {
      const backend = normalizeModelSelection('stableStepBackend', v);
      set({ stableStepBackend: backend });
      writeKey('hs-stableStepBackend', backend);
    },
    setStableStepAdapters: fieldSetter('stableStepAdapters', 'hs-stableStepAdapters'),
    setSa3Adapters: (v: Sa3AdapterSelection[]) => {
      const sa3Adapters = primarySa3Selection(v);
      set({ sa3Adapters });
      writeKey('hs-sa3Adapters', sa3Adapters);
    },
    setStableStepPreserveDynamics: fieldSetter(
      'stableStepPreserveDynamics',
      'hs-stableStepPreserveDynamics',
    ),
    setStableStepVocalPpVae: fieldSetter('stableStepVocalPpVae', 'hs-stableStepVocalPpVae'),
    setStableStepVocalTrimDb: fieldSetter('stableStepVocalTrimDb', 'hs-stableStepVocalTrimDb'),
    setStableStepBlendMode: fieldSetter('stableStepBlendMode', 'hs-stableStepBlendMode'),
    setStableStepCrossoverHz: fieldSetter('stableStepCrossoverHz', 'hs-stableStepCrossoverHz'),
    setStableStepCrossoverWidthHz: fieldSetter(
      'stableStepCrossoverWidthHz',
      'hs-stableStepCrossoverWidthHz',
    ),
    setStableStepMix: fieldSetter('stableStepMix', 'hs-stableStepMix'),
    setStableStepSeed: fieldSetter('stableStepSeed', 'hs-stableStepSeed'),
    setStableStepSeedFollowsDit: fieldSetter(
      'stableStepSeedFollowsDit',
      'hs-stableStepSeedFollowsDit',
    ),
    setStableStepSteps: fieldSetter('stableStepSteps', 'hs-stableStepSteps'),
    setStableStepSolver: fieldSetter('stableStepSolver', 'hs-stableStepSolver'),
    setStableStepScheduler: fieldSetter('stableStepScheduler', 'hs-stableStepScheduler'),
    setStableStepGuidanceMode: fieldSetter('stableStepGuidanceMode', 'hs-stableStepGuidanceMode'),
    setStableStepGuidanceScale: fieldSetter(
      'stableStepGuidanceScale',
      'hs-stableStepGuidanceScale',
    ),
    setCoverArtEnabled: fieldSetter('coverArtEnabled', 'hs-coverArtEnabled'),
    setCoverArtSubject: fieldSetter('coverArtSubject', 'hs-coverArtSubject'),
    setQualityEvalEnabled: fieldSetter('qualityEvalEnabled', 'hs-qualityEvalEnabled'),
    setQualityEvalTarget: fieldSetter('qualityEvalTarget', 'hs-qualityEvalTarget'),
    setWhisperLyricsEnabled: fieldSetter('whisperLyricsEnabled', 'hs-whisperLyricsEnabled'),
    setWhisperModel: fieldSetter('whisperModel', 'hs-whisperModel'),
    setWhisperLanguage: fieldSetter('whisperLanguage', 'hs-whisperLang'),
    setWhisperBeamSize: fieldSetter('whisperBeamSize', 'hs-whisperBeam'),
    setWhisperIsolateVocals: fieldSetter('whisperIsolateVocals', 'hs-whisperIsolate'),
    setYue2AlignLyrics: fieldSetter('yue2AlignLyrics', 'hs-yue2AlignLyrics'),
    setPostprocessEnabled: fieldSetter('postprocessEnabled', 'hs-postprocessEnabled'),
    setPostprocessPlugin: fieldSetter('postprocessPlugin', 'hs-postprocessPlugin'),
    setLufsEnabled: fieldSetter('lufsEnabled', 'hs-lufsEnabled'),
    setLufsPreset: (v: string) => {
      set({ lufsPreset: v });
      writeKey('hs-lufsPreset', v);
      // Auto-set target from preset
      const presetTargets: Record<string, number> = {
        spotify: -14,
        apple: -16,
        ebu: -23,
        club: -8,
      };
      if (v !== 'custom' && presetTargets[v] !== undefined) {
        set({ lufsTarget: presetTargets[v] });
        writeKey('hs-lufsTarget', presetTargets[v]);
      }
    },
    setLufsTarget: fieldSetter('lufsTarget', 'hs-lufsTarget'),
    setLufsCeilingDb: fieldSetter('lufsCeilingDb', 'hs-lufsCeilingDb'),

    // Plugin param helpers
    setPluginParam: (key: string, value: string) => {
      const prev = get().pluginParams;
      const next = { ...prev, [key]: value };
      set({ pluginParams: next });
      writeKey(scopedKey('hs-pluginParams'), next);
    },
    resetPluginParams: (pluginName: string) => {
      const prev = get().pluginParams;
      const next: Record<string, string> = {};
      for (const [k, v] of Object.entries(prev)) {
        if (!k.startsWith(pluginName + ':')) next[k] = v as string;
      }
      set({ pluginParams: next });
      writeKey(scopedKey('hs-pluginParams'), next);
    },
  };
}
