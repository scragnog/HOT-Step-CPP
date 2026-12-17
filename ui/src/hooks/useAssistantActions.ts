import { logWarn } from '@/utils/log';
// useAssistantActions.ts — Hook for applying LLM-suggested settings changes
//
// Maps action field names to global params store setters, provides
// preview diffs and one-click apply functionality.

import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { writePersistedState } from '@/hooks/usePersistedState';
import { readJson } from '@/utils/storage/storageJson';
import type { AssistantAction } from '@/services/assistantApi';

/** A parameter value as the diff card renders it: primitives stay as they are,
 *  structured values are formatted to a string. */
export type ParamValue = string | number | boolean | null | undefined;

/** Every store setter has its own parameter type; `never` is the only argument
 *  type all of them accept, so the map can hold them without widening. */
type ParamSetter = (value: never) => void;

export interface ActionDiff {
  key: string;
  label: string;
  from: ParamValue;
  to: ParamValue;
}

/** Human-readable labels for parameter field names */
const LABEL_MAP: Record<string, string> = {
  // Models
  ditModel: 'DiT Model',
  lmModel: 'LM Model',
  vaeModel: 'VAE Model',
  // Adapter
  adapter: 'Adapter',
  adapterScale: 'Adapter Scale',
  adapterMode: 'Adapter Mode',
  // Generation
  inferMethod: 'Solver',
  inferenceSteps: 'Steps',
  guidanceScale: 'Guidance Scale',
  cfgCutoffRatio: 'CFG Cutoff Ratio',
  lmCfgCutoffRatio: 'LM CFG Cutoff Ratio',
  cacheRatio: 'Step Cache',
  shift: 'Shift',
  scheduler: 'Scheduler',
  guidanceMode: 'Guidance Mode',
  seed: 'Seed',
  randomSeed: 'Random Seed',
  batchSize: 'Batch Size',
  // Solver sub-params
  storkSubsteps: 'STORK Substeps',
  beatStability: 'Beat Stability',
  frequencyDamping: 'Frequency Damping',
  temporalSmoothing: 'Temporal Smoothing',
  // Guidance sub-params
  apgMomentum: 'APG Momentum',
  apgNormThreshold: 'APG Norm Threshold',
  // LM
  skipLm: 'Skip LM',
  useCotCaption: 'CoT Caption',
  lmTemperature: 'LM Temperature',
  lmCfgScale: 'LM CFG Scale',
  lmTopK: 'LM Top-K',
  lmTopP: 'LM Top-P',
  lmMinP: 'LM Min-P',
  lmCfgMinP: 'LM CFG Plausibility',
  lmCfgRescale: 'LM CFG Rescale',
  lmNegativePrompt: 'LM Negative Prompt',
  // Post-processing
  postProcessingEnabled: 'Post-Processing',
  spectralLifterEnabled: 'Spectral Lifter',
  slDenoiseStrength: 'SL Denoise',
  slNoiseFloor: 'SL Noise Floor',
  slHfMix: 'SL HF Mix',
  slTransientBoost: 'SL Transient Boost',
  slShimmerReduction: 'SL Shimmer Reduction',
  masteringEnabled: 'Mastering',
  masteringReference: 'Mastering Reference',
  // Denoiser
  denoiseStrength: 'Denoise Strength',
  denoiseSmoothing: 'Denoise Smoothing',
  denoiseMix: 'Denoise Mix',
  // PP-VAE
  ppVaeReencode: 'PP-VAE Re-encode',
  ppVaeBlend: 'PP-VAE Blend',
  // StableStep
  mm3RefinerEnabled: 'MM3 Latent Refiner',
  mm3RefinerSteps: 'MM3 Refiner Steps',
  mm3RefinerWindowSeconds: 'MM3 Refiner Window',
  mm3RefinerOverlapSeconds: 'MM3 Refiner Overlap',
  mm3RefinerMix: 'MM3 Refiner Mix',
  stableStepOn: 'StableStep',
  stableStepStrength: 'StableStep Refine Strength',
  // DCW
  dcwEnabled: 'DCW Enabled',
  dcwMode: 'DCW Mode',
  dcwLowScaler: 'DCW Low Scaler',
  dcwHighScaler: 'DCW High Scaler',
  // Latent
  latentShift: 'Latent Shift',
  latentRescale: 'Latent Rescale',
  customTimesteps: 'Custom Timesteps',
  // Duration
  autoTrimEnabled: 'Auto-Trim',
  durationBuffer: 'Duration Buffer',
  autoTrimFadeMs: 'Trim Fade',
  // Content fields (localStorage)
  caption: 'Style Description',
  lyrics: 'Lyrics',
  instrumental: 'Instrumental',
  bpm: 'BPM',
  duration: 'Duration (s)',
  keyScale: 'Key / Scale',
  timeSignature: 'Time Signature',
  vocalLanguage: 'Vocal Language',
};

export function useAssistantActions() {
  // Actions only: reading a snapshot avoids subscribing this hook to every
  // global parameter for the lifetime of the assistant panel.
  const gp = useGlobalParamsStore.getState();

  // Map field names → setter functions
  const setterMap: Record<string, ParamSetter> = {
    // Models
    ditModel: gp.setDitModel,
    lmModel: gp.setLmModel,
    vaeModel: gp.setVaeModel,
    // Adapter
    adapter: gp.setAdapter,
    adapterScale: gp.setAdapterScale,
    adapterMode: gp.setAdapterMode,
    adapterGroupScales: gp.setAdapterGroupScales,
    // Generation
    inferMethod: gp.setInferMethod,
    inferenceSteps: gp.setInferenceSteps,
    guidanceScale: gp.setGuidanceScale,
    cfgCutoffRatio: gp.setCfgCutoffRatio,
    lmCfgCutoffRatio: gp.setLmCfgCutoffRatio,
    cacheRatio: gp.setCacheRatio,
    shift: gp.setShift,
    scheduler: gp.setScheduler,
    guidanceMode: gp.setGuidanceMode,
    seed: gp.setSeed,
    randomSeed: gp.setRandomSeed,
    batchSize: gp.setBatchSize,
    // Solver sub-params
    storkSubsteps: gp.setStorkSubsteps,
    beatStability: gp.setBeatStability,
    frequencyDamping: gp.setFrequencyDamping,
    temporalSmoothing: gp.setTemporalSmoothing,
    // Guidance sub-params
    apgMomentum: gp.setApgMomentum,
    apgNormThreshold: gp.setApgNormThreshold,
    // LM
    skipLm: gp.setSkipLm,
    useCotCaption: gp.setUseCotCaption,
    lmTemperature: gp.setLmTemperature,
    lmCfgScale: gp.setLmCfgScale,
    lmTopK: gp.setLmTopK,
    lmTopP: gp.setLmTopP,
    lmMinP: gp.setLmMinP,
    lmCfgMinP: gp.setLmCfgMinP,
    lmCfgRescale: gp.setLmCfgRescale,
    lmNegativePrompt: gp.setLmNegativePrompt,
    // Post-processing
    postProcessingEnabled: gp.setPostProcessingEnabled,
    spectralLifterEnabled: gp.setSpectralLifterEnabled,
    slDenoiseStrength: gp.setSlDenoiseStrength,
    slNoiseFloor: gp.setSlNoiseFloor,
    slHfMix: gp.setSlHfMix,
    slTransientBoost: gp.setSlTransientBoost,
    slShimmerReduction: gp.setSlShimmerReduction,
    masteringEnabled: gp.setMasteringEnabled,
    masteringReference: gp.setMasteringReference,
    // Denoiser
    denoiseStrength: gp.setDenoiseStrength,
    denoiseSmoothing: gp.setDenoiseSmoothing,
    denoiseMix: gp.setDenoiseMix,
    // PP-VAE
    ppVaeReencode: gp.setPpVaeReencode,
    ppVaeBlend: gp.setPpVaeBlend,
    // StableStep
    mm3RefinerEnabled: gp.setMm3RefinerEnabled,
    mm3RefinerSteps: gp.setMm3RefinerSteps,
    mm3RefinerWindowSeconds: gp.setMm3RefinerWindowSeconds,
    mm3RefinerOverlapSeconds: gp.setMm3RefinerOverlapSeconds,
    mm3RefinerMix: gp.setMm3RefinerMix,
    stableStepOn: gp.setStableStepOn,
    stableStepStrength: gp.setStableStepStrength,
    // DCW
    dcwEnabled: gp.setDcwEnabled,
    dcwMode: gp.setDcwMode,
    dcwLowScaler: gp.setDcwLowScaler,
    dcwHighScaler: gp.setDcwHighScaler,
    // Latent
    latentShift: gp.setLatentShift,
    latentRescale: gp.setLatentRescale,
    customTimesteps: gp.setCustomTimesteps,
    // Duration
    autoTrimEnabled: gp.setAutoTrimEnabled,
    durationBuffer: gp.setDurationBuffer,
    autoTrimFadeMs: gp.setAutoTrimFadeMs,
    // Content fields (stored in localStorage, synced via StorageEvent)
    caption: (v: unknown) => writePersistedState('hs-caption', v),
    lyrics: (v: unknown) => writePersistedState('hs-lyrics', v),
    instrumental: (v: unknown) => writePersistedState('hs-instrumental', v),
    bpm: (v: unknown) => writePersistedState('hs-bpm', v),
    duration: (v: unknown) => writePersistedState('hs-duration', v),
    keyScale: (v: unknown) => writePersistedState('hs-keyScale', v),
    timeSignature: (v: unknown) => writePersistedState('hs-timeSignature', v),
    vocalLanguage: (v: unknown) => writePersistedState('hs-vocalLanguage', v),
  };

  /** Apply a list of actions to the global params */
  function applyActions(actions: AssistantAction[]): number {
    let applied = 0;
    for (const action of actions) {
      const setter = setterMap[action.set];
      if (setter) {
        (setter as (value: unknown) => void)(action.value);
        applied++;
      } else {
        logWarn('useAssistantActions', `Unknown action field: ${action.set}`);
      }
    }
    return applied;
  }

  /** Preview actions as a diff array (before applying) */
  function previewActions(actions: AssistantAction[]): ActionDiff[] {
    const engineParams = gp.getGlobalParams();
    // Also read content fields from localStorage for preview diffs
    const current: Record<string, unknown> = {
      ...engineParams,
      caption: readJson('hs-caption', ''),
      lyrics: readJson('hs-lyrics', ''),
      instrumental: readJson('hs-instrumental', false),
      bpm: readJson('hs-bpm', 0),
      duration: readJson('hs-duration', -1),
      keyScale: readJson('hs-keyScale', ''),
      timeSignature: readJson('hs-timeSignature', ''),
      vocalLanguage: readJson('hs-vocalLanguage', 'en'),
    };
    return actions
      .filter((a) => a.set in setterMap)
      .map((a) => {
        const fromVal = current[a.set];
        // For lyrics, truncate the preview to keep the diff card readable
        const fmt = (v: unknown): ParamValue => {
          if (typeof v === 'string') return v.length > 80 ? `${v.slice(0, 77)}...` : v;
          if (typeof v === 'number' || typeof v === 'boolean' || v === null || v === undefined)
            return v;
          return JSON.stringify(v);
        };
        return {
          key: a.set,
          label: LABEL_MAP[a.set] || a.set,
          from: fmt(fromVal),
          to: fmt(a.value),
        };
      });
  }

  return { applyActions, previewActions };
}
