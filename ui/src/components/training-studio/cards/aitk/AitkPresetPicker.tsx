// AitkPresetPicker.tsx — the recipe preset choices, saved presets, recipe
// notes, calibration estimate and changed-settings row of the joint card.

import type { Dispatch, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import { YUE2_JOINT_FIXED_RECIPE } from '../../../../../../server/src/contracts/trainingRecipes';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { TrainingPresetChoice } from '@/components/training-studio/panels/TrainingPreviewPanel';
import {
  ChangedSettingsRow,
  UserPresetRow,
} from '@/components/training-studio/lib/trainingUserPresets';
import type { NamedPreset, NamedPresets } from '@/components/training-studio/lib/trainingPresetStore';
import { DEFAULT_FORM } from '../yue2AitkModel';
import { PRESETS, activePreset, presetTime, presetValues } from '../yue2AitkPresets';

export function AitkPresetPicker({
  form,
  setForm,
  onLyricTimingChange,
  active,
  starting,
  preparing,
  yue2RunAllActive,
  busy,
  presets,
  presetLoading,
  presetState,
  userPresetActive,
  loadPreset,
  showCalibration,
  batchDraft,
  calibrationEstimate,
  calibrationFetching,
  changedSettings,
  resetSetting,
  resetAllSettings,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  onLyricTimingChange: (value: boolean) => void;
  active: boolean;
  starting: boolean;
  preparing: boolean;
  yue2RunAllActive: boolean;
  busy: boolean;
  presets: NamedPreset<Yue2JointTrainRequest>[];
  presetLoading: boolean;
  presetState: NamedPresets<Yue2JointTrainRequest>;
  userPresetActive: (preset: NamedPreset<Yue2JointTrainRequest>) => boolean;
  loadPreset: (preset: NamedPreset<Yue2JointTrainRequest>) => void | Promise<void>;
  showCalibration: boolean;
  batchDraft: string[] | null;
  calibrationEstimate: { steps: number; saveEvery: number } | null;
  calibrationFetching: boolean;
  changedSettings: Array<[string, unknown]>;
  resetSetting: (key: string) => void;
  resetAllSettings: () => void;
}) {
  const { t } = useTranslation();
  return (
      <div className="mt-4">
        <div className="flex items-center gap-2 mb-2">
          <ParamLabel
            label={t('trainingStudio.yue2.method.preset', 'Preset')}
            className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
            info={t(
              'trainingStudio.yue2.method.presetInfo',
              'Fast, Balanced and Thorough are the same recipe; they differ in how many updates run, how many songs each update averages, and how often a checkpoint is saved (each saves ten). All three train the decoder on 60 s crops. Legacy is the previous recipe: one song per update, stopping once the planner has moved a set distance from the base model, so it can finish sooner, but its adapters scored lower by ear than the three new presets. Each preset shows its time relative to Balanced. For scale, Balanced takes about an hour on a 15-track album on an RTX 5090; a slower GPU or a longer album takes proportionally longer.',
            )}
          />
          {form.method !== 'fixed-recipe' &&
            !activePreset(form) &&
            !presets.some(userPresetActive) && (
              <span className="text-[11px] text-zinc-500">
                {t('trainingStudio.yue2.method.presetCustom', 'custom')}
              </span>
            )}
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          <TrainingPresetChoice
            selected={form.method === 'fixed-recipe'}
            disabled={busy || presetLoading}
            onClick={() => {
              onLyricTimingChange(false);
              setForm((previous) => ({
                ...previous,
                // One table, shared with the server: what the card shows is what
                // applyFixedRecipe runs.
                ...YUE2_JOINT_FIXED_RECIPE,
                // The base is the user's pick, not part of the recipe: re-picking
                // HOT-Approved keeps it (bf16 only when none was chosen).
                base: previous.base || 'bf16',
                checkpoint: '',
                saveEveryIsDefault: true,
                calibrated: false,
              }));
            }}
          >
            <span className="text-base font-bold">
              {t('trainingStudio.yue2.method.preset_fixed-recipe', 'HOT-Approved')}
            </span>
            <span className="text-xs text-zinc-500">
              1500 × 1 {t('trainingStudio.yue2.method.presetFixedSong', 'song')}
            </span>
          </TrainingPresetChoice>
          {PRESETS.map((p) => (
            <TrainingPresetChoice
              key={p.key}
              selected={activePreset(form) === p.key}
              disabled={active || starting || preparing || yue2RunAllActive}
              onClick={() =>
                setForm((previous) => ({
                  ...previous,
                  ...(previous.method === 'fixed-recipe' ? DEFAULT_FORM : {}),
                  ...presetValues(p),
                }))
              }
            >
              <span className="text-base font-bold">
                {t(`trainingStudio.yue2.method.preset_${p.key}`, p.label)}
              </span>
              <span className="text-xs text-zinc-500">
                {p.key === 'legacy'
                  ? t('trainingStudio.yue2.method.presetLegacySteps', 'up to {{steps}} × 1 song', {
                      steps: p.steps,
                    })
                  : `${p.steps} × ${p.gradAccum} songs`}{' '}
                ·{' '}
                {p.key === 'balanced'
                  ? t('trainingStudio.yue2.method.presetBaseline', '1× time (baseline)')
                  : t('trainingStudio.yue2.method.presetRelative', '{{ratio}} the time', {
                      ratio: presetTime(p),
                    })}
              </span>
            </TrainingPresetChoice>
          ))}
        </div>
        {form.method === 'fixed-recipe' && (
          <p className="mt-2 text-[11px] text-zinc-500">
            {t(
              'trainingStudio.yue2.method.fixedRecipeNote',
              'Fixed recipe: 1500 steps, seed 42 and a checkpoint every 200 steps. These fields are locked. The server also fixes the adapter, optimizer, loss, crop and timing settings. The base defaults to bf16 and can be changed below.',
            )}
          </p>
        )}
        {form.method === 'fixed-recipe' && (form.base || 'bf16') !== 'bf16' && (
          <p className="mt-1 text-[11px] text-amber-700 dark:text-amber-300">
            {t(
              'trainingStudio.yue2.method.fixedRecipeBaseNote',
              'Not ear-tested on this base: HOT-Approved was tuned and scored on bf16. A quantized base uses less VRAM.',
            )}
          </p>
        )}
        {activePreset(form) === 'legacy' && (
          <p className="mt-2 text-[11px] text-amber-700 dark:text-amber-300">
            {t(
              'trainingStudio.yue2.method.presetLegacyNote',
              'Legacy runs the previous recipe (Prodigy, one song per update, stops at planner KL 1.0, LoKr 256). It may train faster, but quality will not be as good as the new presets: they fixed the endings, structure and late-run degradation this recipe has. Lyric timing is off and the audio cache is not re-cut for it, so it is close to the old recipe rather than exact.',
            )}
          </p>
        )}
        <UserPresetRow
          state={presetState}
          isActive={userPresetActive}
          onLoad={(preset) => void loadPreset(preset)}
          busy={busy}
          loading={presetLoading}
          info={t(
            'trainingStudio.yue2.method.presetHint',
            'A preset captures the training settings (steps, save cadence, seed, device, optimizer, rank/alpha and stop target), never the dataset, checkpoint or output paths. Click a name to load it; the save icon overwrites it with the current settings, the download icon exports it to share.',
          )}
        />
        {showCalibration && (
          <p className="mt-2 text-[11px] text-zinc-500">
            {batchDraft?.length
              ? t(
                  'trainingStudio.yue2.method.calibratedBatch',
                  'Updates are calculated for each dataset in the batch.',
                )
              : calibrationEstimate
                ? t(
                    'trainingStudio.yue2.method.calibratedEstimate',
                    'Estimated after calibration: {{steps}} updates, checkpoint every {{interval}}.',
                    { steps: calibrationEstimate.steps, interval: calibrationEstimate.saveEvery },
                  )
                : calibrationFetching
                  ? t(
                      'trainingStudio.yue2.method.calibratedMeasuring',
                      'Reading dataset audio duration...',
                    )
                  : t(
                      'trainingStudio.yue2.method.calibratedUnavailable',
                      'Enter valid settings and check that the dataset has readable audio to see the calibrated update count.',
                    )}
          </p>
        )}
        <ChangedSettingsRow
          changed={changedSettings}
          onReset={resetSetting}
          onResetAll={resetAllSettings}
          disabled={active || preparing || starting || yue2RunAllActive}
        />
      </div>
  );
}
