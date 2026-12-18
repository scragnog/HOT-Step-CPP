// Drift pressure model: types, parameter tables, presets and helpers.

import { clamp01 } from '@/utils/format/clamp';

export type SeedMode = 'lock' | 'walk' | 'jump';

export interface DriftPressure {
  targets: Record<string, number>;
  targetCaption: string[];
  captionPool: string[];
  pull: number;
  rate: number;
  jitter: number;
  locks: Record<string, boolean>;
  seedMode: SeedMode;
  pluginDrift?: boolean;
  customTagSets?: Record<string, string[]>;
}

export interface ParamSpec {
  key: string;
  min: number;
  max: number;
  step: number;
  int?: boolean;
}

export const ACE_PARAM_SPECS: ParamSpec[] = [
  { key: 'guidanceScale', min: 1, max: 15, step: 0.1 },
  { key: 'lssStrength', min: 0, max: 1, step: 0.05 },
  { key: 'inferenceSteps', min: 10, max: 100, step: 1, int: true },
  { key: 'bpm', min: 60, max: 220, step: 1, int: true },
  { key: 'duration', min: 15, max: 120, step: 1, int: true },
];

export const YUE2_PARAM_SPECS: ParamSpec[] = [
  { key: 'yue2CfgScale', min: 1, max: 25, step: 0.1 },
  { key: 'yue2OdeSteps', min: 8, max: 64, step: 1, int: true },
  { key: 'yue2NarCacheRatio', min: 0, max: 0.9, step: 0.05 },
];

// Mirrors server/src/services/storm/drift.ts SA3_PARAM_SPECS
export const SA3_PARAM_SPECS: ParamSpec[] = [
  { key: 'guidanceScale', min: 1, max: 15, step: 0.1 },
  { key: 'sa3Steps', min: 4, max: 64, step: 1, int: true },
  { key: 'duration', min: 5, max: 600, step: 1, int: true },
];

// Display labels for param keys
export const PARAM_LABELS: Record<string, string> = {
  guidanceScale: 'Guidance',
  lssStrength: 'LSS Strength',
  inferenceSteps: 'Steps',
  bpm: 'BPM',
  duration: 'Duration',
  yue2CfgScale: 'CFG Scale',
  yue2OdeSteps: 'ODE Steps',
  yue2NarCacheRatio: 'NAR Cache',
  sa3Steps: 'SA3 Steps',
};

export const PARAM_INFO: Record<string, string> = {
  guidanceScale:
    'Target prompt guidance for future slots. Higher values follow the caption more strongly.',
  lssStrength: 'Target latent self-similarity strength for future slots.',
  inferenceSteps: 'Target diffusion step count. More steps take longer to render.',
  bpm: 'Target tempo in beats per minute for future slots.',
  duration: 'Target slot length in seconds. Longer slots take longer to render.',
  yue2CfgScale:
    'Target YuE2 guidance scale for future slots. Higher values follow the caption more strongly.',
  yue2OdeSteps: 'Target YuE2 NAR solver step count. More steps take longer to render.',
  yue2NarCacheRatio: 'Target YuE2 NAR cache ratio. Higher values reuse more cached computation.',
  sa3Steps: 'Target Stable Audio 3 diffusion step count. More steps take longer to render.',
};

// ---------------------------------------------------------------------------
// Mood presets (mirrors server/src/services/storm/drift.ts)
// ---------------------------------------------------------------------------

export const MOOD_PRESETS: Record<string, string[]> = {
  dark: ['dark', 'melancholic', 'atmospheric', 'minor key', 'slow'],
  bright: ['bright', 'uplifting', 'major key', 'energetic', 'upbeat'],
  chill: ['chill', 'relaxed', 'ambient', 'smooth', 'lo-fi'],
  intense: ['intense', 'powerful', 'driving', 'aggressive', 'fast'],
  dreamy: ['dreamy', 'ethereal', 'floating', 'reverb', 'lush'],
};

// ---------------------------------------------------------------------------
// Default pressure
// ---------------------------------------------------------------------------

export function defaultPressure(): DriftPressure {
  return {
    targets: {},
    targetCaption: [],
    captionPool: [],
    pull: 0.5,
    rate: 0.3,
    jitter: 0.1,
    locks: {},
    seedMode: 'walk',
    pluginDrift: false,
    customTagSets: {},
  };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function denormalize(spec: ParamSpec, u: number): number {
  const raw = spec.min + u * (spec.max - spec.min);
  if (spec.int) return Math.round(raw);
  return Math.round(raw / spec.step) * spec.step;
}

export function fmtVal(spec: ParamSpec, u: number): string {
  const v = denormalize(spec, clamp01(u));
  return spec.int ? String(v) : v.toFixed(2);
}
