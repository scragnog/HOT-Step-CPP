// lmDescriptors.ts — the LM / Thinking panel's numeric knobs, one descriptor each.
//
// Same contract as `GEN_PARAMS` in descriptors.ts: the label, the hover-card
// explanation, the bounds, the step and the value the reset icon restores live
// here once, and `ParamSlider` renders the row. `LmThinkingDropdown` restated
// all of them beside the store field until this table existed.
//
// It is its own module rather than another entry in descriptors.ts because both
// tables together cross the 400-line budget, and a table that a second panel
// owns is what the budget wants split.

import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import type { NumericParamDescriptor } from './descriptors';

/**
 * `lmCodesSteps` is deliberately absent: its maximum is the live
 * `inferenceSteps`, not a constant, so that one row keeps its own Slider.
 */
export const LM_PARAMS = {
  lmTemperature: {
    key: 'lmTemperature',
    label: 'Temperature',
    min: 0,
    max: 2,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmTemperature,
    infoMeta: 'default 0.8 · range 0-2',
    info: "How varied the LM's audio-code choices are. Higher makes each generation more different from the last; lower makes it more predictable and closer to the LM's single most likely output.",
  },
  lmCfgScale: {
    key: 'lmCfgScale',
    label: 'CFG Scale',
    min: 0,
    max: 10,
    step: 0.1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmCfgScale,
    infoMeta: 'default 2.2 · range 0-10',
    info: "Guidance strength for the LM itself, separate from the DiT's own CFG. Higher pushes generation harder toward the caption at the cost of variety; lower lets the LM wander further from what you asked for.",
  },
  lmTopK: {
    key: 'lmTopK',
    label: 'Top-K',
    min: 0,
    max: 200,
    step: 1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmTopK,
    infoMeta: 'default 0 (off) · range 0-200',
    info: 'Limits audio-code sampling to the K most likely tokens at each step. Lower narrows the LM to safer, more predictable choices; 0 turns the limit off and lets the full distribution through.',
  },
  lmTopP: {
    key: 'lmTopP',
    label: 'Top-P',
    min: 0,
    max: 1,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmTopP,
    infoMeta: 'default 0.92 · range 0-1',
    info: 'Nucleus sampling threshold: only tokens whose combined probability reaches this fraction are considered. Lower keeps only the most confident choices; higher (toward 1) lets rarer tokens through.',
  },
  lmMinP: {
    key: 'lmMinP',
    label: 'Min-P',
    min: 0,
    max: 0.5,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmMinP,
    infoMeta: 'default 0 (off) · range 0-0.5',
    info: "After Top-P, drops every audio code whose probability is under this fraction of the most likely code's. Cuts the unlikely tail that causes stray artefacts while leaving close choices open, unlike a lower Top-K. 0 turns it off.",
  },
  lmCfgMinP: {
    key: 'lmCfgMinP',
    label: 'CFG Plausibility',
    min: 0,
    max: 0.5,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmCfgMinP,
    infoMeta: 'default 0 (off) · range 0-0.5',
    info: 'Applies CFG only to codes the conditioned pass itself gives at least this fraction of its top probability; the rest keep their unguided value. Stops guidance from promoting codes the model thinks are implausible. 0 turns it off.',
  },
  lmCfgRescale: {
    key: 'lmCfgRescale',
    label: 'CFG Rescale',
    min: 0,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmCfgRescale,
    infoMeta: 'default 0 (off) · range 0-1',
    info: "Pulls the guided distribution's spread back toward the conditioned pass's, so a high CFG Scale changes which codes win without sharpening or flattening the whole distribution. 0 turns it off.",
  },
  lmRepPenalty: {
    key: 'lmRepPenalty',
    label: 'Repetition Penalty',
    min: 1.0,
    max: 1.5,
    step: 0.01,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmRepPenalty,
    infoMeta: 'default 1.1 · range 1.0-1.5',
    info: 'Penalises audio codes the LM used recently, to break stuck loops. Raising it discourages repetition harder, which can also flatten intentional musical restatement; 1.0 turns the penalty off.',
  },
  lmRepWindow: {
    key: 'lmRepWindow',
    label: 'Rep. Window (codes)',
    min: 8,
    max: 256,
    step: 8,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmRepWindow,
    infoMeta: 'default 64 codes (12.8s) · range 8-256',
    info: 'How far back the repetition penalty looks, in audio codes (5 per second). Raising it makes the penalty catch loops over a longer span; lowering it only watches recent codes, so slower loops slip through.',
  },
  lmDryBase: {
    key: 'lmDryBase',
    label: 'DRY Base',
    min: 1.05,
    max: 4,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmDryBase,
    infoMeta: 'default 1.75 · range 1.05-4',
    info: 'How fast the DRY penalty grows with the length of a verbatim repeat. Higher shuts down a repeating loop faster once it starts; lower lets a repeat run longer before the penalty bites.',
  },
  lmDryMinLen: {
    key: 'lmDryMinLen',
    label: 'DRY Min Match',
    min: 2,
    max: 32,
    step: 1,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmDryMinLen,
    infoMeta: 'default 3 codes (0.6s) · range 2-32',
    info: 'The shortest verbatim repeat DRY mode acts on, in audio codes (5 per second). Raise it if sustained textures or held notes get penalised as if they were loops; lower it to catch shorter repeats.',
  },
  lmCodesStrength: {
    key: 'lmCodesStrength',
    label: 'Strength',
    min: 0,
    max: 1,
    step: 0.05,
    defaultValue: GLOBAL_PARAM_DEFAULTS.lmCodesStrength,
    infoMeta: 'default 1.0 · range 0-1',
    info: "Fraction of the DiT step budget the LM's audio codes condition. Higher gives the codes more influence over generation; lower shrinks their reach, leaving more steps unconditioned by them.",
  },
} as const satisfies Record<string, NumericParamDescriptor>;

/** The LM table as a list, for tests and for a future keyed picker. */
export const LM_PARAM_LIST: readonly NumericParamDescriptor[] = Object.values(LM_PARAMS);
