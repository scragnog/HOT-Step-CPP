import type { Dispatch, SetStateAction } from 'react';
import type { Mm3PresetAdapter } from '@/services/lireekApi';

export interface PresetForm {
  adapter_path: string;
  self_attn: number;
  cross_attn: number;
  mlp: number;
  cond_embed: number;
  reference_track_path: string;
  lm_adapter_path: string;
  /** MM3 LM adapter, relative to the mm3-lm-adapters root ('' = base model). */
  mm3_adapter_path: string;
  /** YuE2's two halves, absolute paths ('' = that half runs unmerged). */
  yue2_ar_adapter_path: string;
  yue2_nar_adapter_path: string;
}

export type PresetFormSetter = Dispatch<SetStateAction<PresetForm>>;
export type BrowserTarget = 'adapter' | 'lmAdapter' | 'reference' | 'yue2Folder';

export const DEFAULT_FORM: PresetForm = {
  adapter_path: '',
  self_attn: 1.0,
  cross_attn: 1.0,
  mlp: 1.0,
  cond_embed: 1.0,
  reference_track_path: '',
  lm_adapter_path: '',
  mm3_adapter_path: '',
  yue2_ar_adapter_path: '',
  yue2_nar_adapter_path: '',
};

/** "run-stamp · ckpt-300" — the part of an MM3 adapter reference a human recognises. */
export const mm3Label = (a: Mm3PresetAdapter): string =>
  `${a.run}${a.ckpt ? ' · ' + a.ckpt : ''}${a.trainedSteps && !a.ckpt ? ` · ${a.trainedSteps} steps` : ''}`;

/** The weights file is always adapter_model.safetensors, so a pasted or
 *  browsed file path normalises to its folder — the only part that matters. */
export const stripWeightsFile = (p: string): string =>
  p.replace(/[\\/]adapter_model\.safetensors$/i, '');
