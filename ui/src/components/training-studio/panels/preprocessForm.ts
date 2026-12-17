import type {
  PreprocessCompat,
  PreprocessDtype,
  PreprocessNormalize,
} from '@/services/trainingApi';

/** Everything the panel needs to POST, with every default already resolved. */
export interface PreprocessFormState {
  ditModel: string;
  vaeModel: string;
  textEncoder: string;
  maxDuration: number;
  normalize: PreprocessNormalize;
  targetDb: number;
  dtype: PreprocessDtype;
  compat: PreprocessCompat;
  maxCaptionTokens: number;
  maxLyricTokens: number;
  vaeChunk: number;
  vaeOverlap: number;
  overwrite: boolean;
  stopEngine: boolean;
}

export const PREPROCESS_DEFAULTS: PreprocessFormState = {
  ditModel: '',
  vaeModel: '',
  textEncoder: '',
  maxDuration: 600,
  // Off (2026-11-04): every backend's training data is encoded at the
  // track's own level, as MM3's always has been.
  normalize: 'none',
  targetDb: -1.0,
  dtype: 'f32',
  compat: 'hotstep',
  // Raised from Side-Step's 256/512 (2026-07-30) — every caption in every
  // dataset was being truncated. See the train-preprocess route for the
  // reasoning and docs/plans/2026-07-30-conditioning-token-caps.md for the
  // measurements and how to roll back.
  maxCaptionTokens: 512,
  maxLyricTokens: 2048,
  vaeChunk: 384,
  vaeOverlap: 48,
  overwrite: false,
  stopEngine: true,
};

/** BF16 bases are the only valid training targets — quantized ones are not. */
export const BF16_RE = /bf16/i;
