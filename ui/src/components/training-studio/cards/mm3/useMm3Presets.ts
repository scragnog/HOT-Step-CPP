// useMm3Presets.ts — the MM3 card's two preset systems: the named recipes the
// server ships (fast/balanced/thorough), and the user's own saved settings.
//
// Split out of `Mm3TrainCard.tsx`. Both are DERIVED from the fields, never
// stored: the shipped row highlights whichever recipe the four governing fields
// currently equal and shows Custom otherwise, and a user preset is "on" when
// every setting it stores matches the form. Editing a field therefore leaves
// both rows honest without a second piece of state that could disagree with it.
//
// The card keeps the form and its `setEdits`; this hook only reads them.

import type { PersistedForm } from '@/hooks/usePersistedForm';
import type { Mm3PresetName, Mm3Status } from '@/services/training/mm3-types';
import { MM3_PRESET_ORDER } from '@/components/training-studio/lib/mm3RecipeOrder';
import {
  useNamedPresets,
  type NamedPreset,
} from '@/components/training-studio/lib/trainingPresetStore';
import { PRESET_EXCLUDED, PRESETS_KEY, same, settingsOf, type FormState } from './mm3FormState';

export interface Mm3PresetsOptions {
  form: FormState | null;
  base: FormState | null;
  /** The recipes the server ships; absent on an older server. */
  presets: Mm3Status['presets'];
  setEdits: PersistedForm<FormState>['setEdits'];
}

export function useMm3Presets({ form, base, presets, setEdits }: Mm3PresetsOptions) {
  const presetState = useNamedPresets<FormState>({
    storageKey: PRESETS_KEY,
    fileKind: 'hot-step-mm3-preset',
    excluded: PRESET_EXCLUDED,
    snapshot: () => (form ? settingsOf(form) : {}) as Partial<FormState>,
  });

  /** A saved preset is "on" when every setting it stores matches the form. */
  const isUserPresetActive = (preset: NamedPreset<FormState>) =>
    !!form &&
    Object.entries(preset.settings).every(([k, v]) => same(v, form[k as keyof FormState]));

  /** Only what differs from the defaults becomes an edit; per-run values stay as they were. */
  const loadPreset = (preset: NamedPreset<FormState>) => {
    if (!base) return;
    setEdits((prev) => {
      const next: Record<string, unknown> = {};
      for (const k of PRESET_EXCLUDED)
        if (k in prev) next[k] = prev[k as keyof FormState];
      for (const [k, v] of Object.entries(preset.settings)) {
        if (!PRESET_EXCLUDED.has(k) && !same(v, base[k as keyof FormState]))
          next[k] = v;
      }
      return next as Partial<FormState>;
    });
  };

  const changedSettings =
    form && base
      ?         Object.entries(settingsOf(form)).filter(
          ([k, v]) => !same(v, base[k as keyof FormState]),
        )
      : [];

  const activePreset: Mm3PresetName | 'custom' = (() => {
    if (!presets || !form) return 'custom';
    const hit = MM3_PRESET_ORDER.find((p) => {
      const q = presets[p];
      return (
        q &&
        form.steps === q.steps &&
        form.lr === q.lr &&
        form.maxFrames === q.maxFrames &&
        form.prefixFrames === q.prefixFrames
      );
    });
    return hit ?? 'custom';
  })();

  const applyPreset = (p: Mm3PresetName) => {
    const q = presets?.[p];
    if (!q) return;
    setEdits((e) => ({
      ...e,
      steps: q.steps,
      lr: q.lr,
      maxFrames: q.maxFrames,
      prefixFrames: q.prefixFrames,
      stopMode: 'steps',
    }));
  };

  return { presetState, isUserPresetActive, loadPreset, changedSettings, activePreset, applyPreset };
}
