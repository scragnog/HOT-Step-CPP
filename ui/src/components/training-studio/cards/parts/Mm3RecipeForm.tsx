// Mm3RecipeForm.tsx — the Mm3 card's recipe row.
//
// Split out of `Mm3TrainCard.tsx`: the three recipe cards, the saved-preset
// row and the changed-settings chips. The card still owns the recipe maths
// (`applyPreset`, `loadPreset`, the active-preset comparison) and the form, so
// this part only renders what the card derived — editing a field still shows
// as "custom", because the card does the comparison.

import { useTranslation } from 'react-i18next';

import type { Mm3Preset, Mm3PresetName } from '@/services/training/mm3-types';
import type { NamedPreset, NamedPresets } from '@/components/training-studio/lib/trainingPresetStore';
import {
  ChangedSettingsRow,
  UserPresetRow,
} from '@/components/training-studio/lib/trainingUserPresets';
import { MM3_PRESET_ORDER } from '@/components/training-studio/lib/mm3RecipeOrder';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { TrainingPresetChoice } from '@/components/training-studio/panels/TrainingPreviewPanel';

/** The field the recipe cards read to size a step count. */
type RecipeFields = { gradAccum: number };

export type Mm3RecipeFormProps<S extends RecipeFields> = {
  form: S;
  presets: Record<Mm3PresetName, Mm3Preset>;
  activePreset: Mm3PresetName | 'custom';
  presetState: NamedPresets<S>;
  isUserPresetActive: (preset: NamedPreset<S>) => boolean;
  onLoadPreset: (preset: NamedPreset<S>) => void;
  onApplyPreset: (preset: Mm3PresetName) => void;
  locked: boolean;
  /** The settings that differ from the server defaults, as `[key, value]`. */
  changed: Array<[string, unknown]>;
  onResetSetting: (key: string) => void;
  onResetAllSettings: () => void;
};

export function Mm3RecipeForm<S extends RecipeFields>({
  form,
  presets,
  activePreset,
  presetState,
  isUserPresetActive,
  onLoadPreset,
  onApplyPreset,
  locked,
  changed,
  onResetSetting,
  onResetAllSettings,
}: Mm3RecipeFormProps<S>) {
  const { t } = useTranslation();
  return (
    <div className="mb-3">
      <div className="flex items-center gap-2 mb-2">
        <ParamLabel
          label={t('trainingStudio.mm3.preset', 'Recipe')}
          className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
          info={t(
            'trainingStudio.mm3.presetInfo',
            'Fast, Balanced and Thorough tied in a blind listen; they trade minutes, not audible quality. Each card shows its steps and its time relative to Balanced (steps times crop length). Editing steps, learning rate, crop or history shows custom.',
          )}
        />
        {activePreset === 'custom' && !presetState.presets.some(isUserPresetActive) && (
          <span className="text-[11px] text-zinc-500">
            {t('trainingStudio.mm3.preset.custom', 'custom')}
          </span>
        )}
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
        {MM3_PRESET_ORDER.filter((p) => presets[p]).map((p) => {
          const q = presets[p];
          const bal = presets.balanced;
          const ratio = bal
            ? Number(((q.steps * q.maxFrames) / (bal.steps * bal.maxFrames)).toFixed(1))
            : 1;
          return (
            <TrainingPresetChoice
              key={p}
              selected={activePreset === p}
              disabled={locked}
              onClick={() => onApplyPreset(p)}
            >
              <span className="text-base font-bold">
                {t(`trainingStudio.mm3.preset.${p}`, p)}
              </span>
              <span className="text-xs text-zinc-500">
                {q.steps} × {form.gradAccum}{' '}
                {t(
                  'trainingStudio.mm3.presetSongs',
                  form.gradAccum === 1 ? 'song' : 'songs',
                )}{' '}
                ·{' '}
                {ratio === 1
                  ? t('trainingStudio.yue2.method.presetBaseline', '1× time (baseline)')
                  : t(
                      'trainingStudio.yue2.method.presetRelative',
                      '{{ratio}} the time',
                      { ratio: `${ratio}×` },
                    )}
              </span>
            </TrainingPresetChoice>
          );
        })}
      </div>
      {activePreset !== 'custom' && (
        <p className="text-[11px] text-zinc-500 mt-2">
          {t(`trainingStudio.mm3.preset.${activePreset}Info`, '')}
        </p>
      )}
      <UserPresetRow
        state={presetState}
        isActive={isUserPresetActive}
        onLoad={onLoadPreset}
        busy={locked}
        info={t(
          'trainingStudio.mm3.presetHint',
          'A preset captures the training settings (steps, learning rate, crop, rank, optimizer, adapter method, previews), never the dataset, trigger word or preview song. Click a name to load it; the save icon overwrites it with the current settings, the download icon exports it to share. Presets are kept in this browser.',
        )}
      />
      <ChangedSettingsRow
        changed={changed}
        onReset={onResetSetting}
        onResetAll={onResetAllSettings}
        disabled={locked}
      />
    </div>
  );
}
