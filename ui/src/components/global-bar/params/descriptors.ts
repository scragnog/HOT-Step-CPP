// descriptors.ts — one typed descriptor per numeric global generation param.
//
// Every dropdown in `global-bar/` restated the same five facts about a knob —
// its label, its explanation, its bounds, its step and the value the reset icon
// restores — next to the store field it read. The facts drift apart that way:
// two controls for one field can disagree about the range, and a rename in the
// store leaves a help text behind. This table owns them once, keyed by the store
// field, and `ParamSlider` renders a row from it.
//

import { GLOBAL_PARAM_DEFAULTS, type NumericGlobalParamKey } from '@/stores/globalParamsStore';

/** The global params whose value is a plain number (not a seed or a string bag).
 *  The store owns this set: its `seed` is a decimal string, while the request
 *  contract's default is the number -1. */
export type NumericParamKey = NumericGlobalParamKey;

export interface NumericParamDescriptor {
  /** The store field this control reads and writes. */
  key: NumericParamKey;
  /** What the knob is called in the bar. */
  label: string;
  /** The hover-card explanation, shown off the "?" beside the label. Omitted
   *  where the knob's name is the whole story and the bar never offered a hint. */
  info?: string;
  /** One-liner above the explanation: default, range, units. */
  infoMeta?: string;
  min: number;
  max: number;
  step: number;
  /** What the reset icon restores. Not always the request default: a few
   *  stages are off by default, and their controls reset to the value that
   *  turns the stage *on* (denoiser, LSS) because the switch is what turns it
   *  off. */
  defaultValue: number;
  /** Store units per displayed unit, when the control shows a converted value
   *  (the fade-out is stored in ms and shown in seconds). */
  scale?: number;
  /** Render the typed number box beside the range (default true). */
  showInput?: boolean;
}

/** The numeric knobs the global bar renders, by the store field they drive. */
export const GEN_PARAMS = {
  inferenceSteps: {
    key: 'inferenceSteps',
    label: 'Inference Steps',
    min: 1,
    max: 300,
    step: 1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.inferenceSteps,
    infoMeta: 'default 12 · range 1-300',
    info: 'How many denoising steps the DiT takes to turn noise into audio. More steps take longer to render; past roughly 40 on ACE-Step, extra steps stop improving quality.',
  },
  guidanceScale: {
    key: 'guidanceScale',
    label: 'Guidance Scale',
    min: 0,
    max: 20,
    step: 0.1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.guidanceScale,
    infoMeta: 'default 9.0 · range 0-20',
    info: 'Classifier-free guidance strength: how hard the DiT is pushed toward matching the caption and lyrics. Higher follows the prompt more closely but can sound over-processed; lower drifts further from the prompt but sounds more natural.',
  },
  cfgCutoffRatio: {
    key: 'cfgCutoffRatio',
    label: 'CFG Cutoff',
    min: 0,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.cfgCutoffRatio,
    infoMeta: '0–1 · default 1',
    info: 'Ratio of DiT steps using full guidance. Lower = faster but may reduce prompt adherence. 0.5 ≈ 20% speedup.',
  },
  lmCfgCutoffRatio: {
    key: 'lmCfgCutoffRatio',
    label: 'LM CFG Cutoff',
    min: 0.3,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmCfgCutoffRatio,
    infoMeta: '0.3–1 · default 1',
    info: 'Fraction of LM audio code tokens using guidance. Lower = faster but may reduce prompt adherence. 0.7 = ~15% LM speedup.',
  },
  cacheRatio: {
    key: 'cacheRatio',
    label: 'Step Cache',
    min: 0,
    max: 0.7,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.cacheRatio,
    infoMeta: '0–0.7 · default 0',
    info: 'Skip redundant forward passes by reusing velocity. Higher = faster but may reduce quality. Try 0.3–0.5.',
  },
  cfgIntervalStart: {
    key: 'cfgIntervalStart',
    label: 'CFG interval start',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: 0,
    infoMeta: 'default 0 · range 0-1',
    info: 'Lowest diffusion timestep where guidance applies. Sampling runs from 1 (noise) down to 0 (clean). Raise this to stop guidance before the final detail steps. Requires guidance above 1; an inverted interval disables guidance.',
  },
  cfgIntervalEnd: {
    key: 'cfgIntervalEnd',
    label: 'CFG interval end',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: 1,
    infoMeta: 'default 1 · range 0-1',
    info: 'Highest diffusion timestep where guidance applies. Lower this to leave the early noisy steps unguided. The existing CFG cutoff still limits which steps can use guidance.',
  },
  retakeVariance: {
    key: 'retakeVariance',
    label: 'Retake variance',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: 0,
    infoMeta: 'default 0 · range 0-1',
    info: 'Mixes fresh seeded noise into the starting noise. Zero keeps the original take; one uses the retake seed alone. Intermediate values make variations while preserving noise variance. Keep the prompt, codes and main seed fixed to compare takes.',
  },
  apgMomentum: {
    key: 'apgMomentum',
    label: 'Momentum',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.apgMomentum,
    infoMeta: 'default 0.75 · range 0-1',
    info: "Smooths the guidance signal across sampling steps by blending in the previous step's guidance. Higher values carry over more from prior steps, damping step-to-step jitter.",
  },
  apgNormThreshold: {
    key: 'apgNormThreshold',
    label: 'Norm Threshold',
    min: 0,
    max: 10,
    step: 0.1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.apgNormThreshold,
    infoMeta: 'default 2.5 · range 0-10',
    info: "Caps the guidance vector's magnitude per channel. Lower values clip more aggressively, holding guidance back; higher values let larger guidance vectors through unclipped.",
  },
  timbreReferenceStrength: {
    key: 'timbreReferenceStrength',
    label: 'Reference Strength',
    min: 0,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.timbreReferenceStrength,
    infoMeta: 'default 1 · range 0-1',
    info: 'How much the timbre reference pulls the render. 1 is the full pull, 0 is the same as no reference, and values between blend the two. ACE-Step only.',
  },
  dcwLowScaler: {
    key: 'dcwLowScaler',
    label: 'Low-Freq Scaler',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.dcwLowScaler,
    infoMeta: 'default 0.2 · range 0-1',
    info: 'How strongly the correction is applied to the low-frequency band. Higher applies more correction; 0 turns that band off.',
  },
  dcwHighScaler: {
    key: 'dcwHighScaler',
    label: 'High-Freq Scaler',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.dcwHighScaler,
    infoMeta: 'default 0.2 · range 0-1',
    info: 'How strongly the correction is applied to the high-frequency band. Higher applies more correction; 0 turns that band off.',
  },
  durationBuffer: {
    key: 'durationBuffer',
    label: 'Duration Buffer (seconds)',
    min: 5,
    max: 30,
    step: 1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.durationBuffer,
    infoMeta: 'default 15 · range 5-30',
    info: 'Extra seconds rendered beyond the requested duration, giving the trim search room to find a natural ending before the requested length is forced.',
  },
  autoTrimFadeMs: {
    key: 'autoTrimFadeMs',
    label: 'Fade-Out (seconds)',
    min: 0.5,
    max: 5,
    step: 0.1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.autoTrimFadeMs / 1000,
    scale: 1000,
    infoMeta: 'default 2 · range 0.5-5',
    info: 'How long the fade-out runs when no natural ending is found and the track is cut at the requested length.',
  },
  latentShift: {
    key: 'latentShift',
    label: 'Latent Shift',
    min: -2,
    max: 2,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.latentShift,
    infoMeta: 'default 0 · range -2-2',
    info: "Added to every value in the DiT's output latents before the VAE decodes them.",
  },
  latentRescale: {
    key: 'latentRescale',
    label: 'Latent Rescale',
    min: 0.1,
    max: 3,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.latentRescale,
    infoMeta: 'default 1 · range 0.1-3',
    info: 'Multiplies every latent value before the shift above is added.',
  },
  denoiseStrength: {
    key: 'denoiseStrength',
    label: 'Strength',
    min: 0.01,
    max: 1,
    step: 0.01,
    // The stage is off at 0 in the request; the switch is what turns it off, so
    // its own reset restores the strength that turns the stage on.
    defaultValue: 0.5,
    infoMeta: 'default 0.5 · range 0.01-1',
    info: 'How aggressively the spectral gate suppresses VAE fuzz. Higher removes more noise but can dull detail.',
  },
  denoiseSmoothing: {
    key: 'denoiseSmoothing',
    label: 'Smoothing',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.denoiseSmoothing,
    infoMeta: 'default 0.7 · range 0-1',
    info: "How sharp or smooth the gate's cutoff is. 0 is a sharp gate; 1 is very smooth.",
  },
  denoiseMix: {
    key: 'denoiseMix',
    label: 'Mix',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.denoiseMix,
    infoMeta: 'default 0.25 · range 0-1',
    info: 'Blends the denoised signal back with the original. 0 is fully dry (original); 1 is fully denoised.',
  },
  lssStrength: {
    key: 'lssStrength',
    label: 'Strength',
    min: 0.01,
    max: 1,
    step: 0.01,
    // Off at 0 in the request; the switch is what turns the stage off.
    defaultValue: 0.65,
    infoMeta: 'default 0.65 · range 0.01-1',
    info: 'How hard quiet latent channels are attenuated. The attenuation floor is 1 minus this value, so 1.0 pulls the quietest channels to silence.',
  },
  lssVarThresh: {
    key: 'lssVarThresh',
    label: 'Var Threshold',
    min: 0.01,
    max: 0.5,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lssVarThresh,
    infoMeta: 'default 0.15 · range 0.01-0.5',
    info: 'Channels whose variance falls below this, relative to the loudest channel, are treated as quiet and attenuated.',
  },
  batchSize: {
    key: 'batchSize',
    label: 'Batch Size',
    min: 1,
    max: 9,
    step: 1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.batchSize,
    infoMeta: 'default 1 · range 1-9',
    info: 'How many takes to render from one request. The LM plans once and every take reuses that plan with its own random DiT seed, the same as with the LM off or for cover and repaint tasks. The DiT renders the takes one after another as separate songs.',
    showInput: false,
  },
} as const satisfies Record<string, NumericParamDescriptor>;

/**
 * The adapter panel's global numeric knobs.
 *
 * These are the ones the adapter stack scales against a single value; a per-row
 * strength or a per-row timestep window is not a global field and stays in the
 * row that owns it. Until this table existed each of these restated its bounds
 * and reset value beside the store field it read.
 */
export const ADAPTER_PARAMS = {
  adapterScale: {
    key: 'adapterScale',
    label: 'Adapter Scale',
    min: 0,
    max: 4,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.adapterScale,
  },
  adapterStackBudget: {
    key: 'adapterStackBudget',
    label: 'Combined Strength (Σ)',
    min: 0,
    max: 4,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.adapterStackBudget,
  },
  adapterSectionAlignAt: {
    key: 'adapterSectionAlignAt',
    label: 'Alignment Timing',
    min: 0.2,
    max: 0.85,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.adapterSectionAlignAt,
  },
  lmAdapterScale: {
    key: 'lmAdapterScale',
    label: 'Planner Strength',
    min: 0,
    max: 2,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmAdapterScale,
  },
  rebaseBeta: {
    key: 'rebaseBeta',
    label: 'Re-base Strength (β)',
    min: 0,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.rebaseBeta,
    infoMeta: '0–1',
    info:
      "Nudges the loaded base toward the adapter's home base so a heavy cross-base " +
      'adapter stays coherent at full strength. At 1 you get home-base behaviour; ' +
      "lower keeps more of the loaded base's character.",
  },
} as const satisfies Record<string, NumericParamDescriptor>;

/** The table as a list, for tests and for a future keyed picker. */
export const GEN_PARAM_LIST: readonly NumericParamDescriptor[] = Object.values(GEN_PARAMS);

