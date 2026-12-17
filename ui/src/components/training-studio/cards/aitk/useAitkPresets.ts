// useAitkPresets.ts — saved preset state, preset loading and active-preset
// matching for the joint training card.

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import { useLatest } from '@/hooks/useLatest';
import { preferencesApi } from '@/services/preferencesApi';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { errorMessage } from '@/utils/format/errorMessage';
import {
  readYue2JointPresets,
  YUE2_JOINT_PRESETS_KEY,
} from '@/components/training-studio/lib/yue2JointPresets';
import {
  useNamedPresets,
  type NamedPreset,
} from '@/components/training-studio/lib/trainingPresetStore';
import { createPresetLoadGate } from '../yue2AitkModel';
import {
  PRESET_EXCLUDED_KEYS,
  snapshotPresetSettings,
  usesDefaultInterval,
} from '../yue2AitkPresets';

export function useAitkPresets({
  form,
  storedForm,
  lyricTiming,
  setForm,
  onLyricTimingChange,
}: {
  form: Yue2JointTrainRequest;
  storedForm: Yue2JointTrainRequest;
  lyricTiming: boolean;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  onLyricTimingChange: (value: boolean) => void;
}) {
  const { t } = useTranslation();
  const latestForm = useLatest(form);
  const latestLyricTiming = useLatest(lyricTiming);
  const presetLoadRequest = useRef(0);
  // Saved presets keep their names and settings; only the leftover tuned-era
  // learning rate (see the 2026-09-28 reset) is dropped from them, once.
  const presetState = useNamedPresets<Yue2JointTrainRequest>({
    storageKey: YUE2_JOINT_PRESETS_KEY,
    fileKind: 'hot-step-yue2-joint-preset',
    snapshot: () => snapshotPresetSettings(form, lyricTiming),
    excluded: PRESET_EXCLUDED_KEYS as ReadonlySet<string>,
    initial: readYue2JointPresets,
  });
  const { presets, setError: setPresetError } = presetState;
  const [presetLoading, setPresetLoading] = useState(false);
  const presetLoadGate = useRef(createPresetLoadGate());
  const pendingPresetApplication = useRef<{
    form: Yue2JointTrainRequest;
    lyricTiming: boolean;
  } | null>(null);
  useEffect(() => {
    const pending = pendingPresetApplication.current;
    // Match the applied state object; the fixed-recipe display is a normalized copy.
    if (pending && storedForm === pending.form && lyricTiming === pending.lyricTiming) {
      pendingPresetApplication.current = null;
      presetLoadGate.current.release();
      setPresetLoading(false);
    }
  }, [storedForm, lyricTiming]);
  const loadPreset = async (preset: NamedPreset<Yue2JointTrainRequest>) => {
    if (!presetLoadGate.current.begin()) return;
    const request = ++presetLoadRequest.current;
    setPresetLoading(true);
    setPresetError('');
    let applying = false;
    try {
      const { result } = await preferencesApi.presets.resolveYue2Joint(preset, form, lyricTiming);
      if (request !== presetLoadRequest.current) return;
      if (latestForm.current !== form || latestLyricTiming.current !== lyricTiming) {
        throw new Error(
          t(
            'trainingStudio.yue2.method.presetFormChanged',
            'The form changed while the preset was loading. Choose the preset again.',
          ),
        );
      }
      const loadedForm = {
        ...result.effectiveForm,
        saveEveryIsDefault:
          preset.settings.saveEvery === undefined
            ? usesDefaultInterval(form)
            : usesDefaultInterval(preset.settings),
      };
      pendingPresetApplication.current = { form: loadedForm, lyricTiming: result.lyricTiming };
      applying = true;
      setForm(loadedForm);
      onLyricTimingChange(result.lyricTiming);
    } catch (err) {
      if (request !== presetLoadRequest.current) return;
      setPresetError(
        t('trainingStudio.yue2.method.presetLoadFailed', 'Could not load preset: {{error}}', {
          error: errorMessage(err),
        }),
      );
    } finally {
      if (!applying && request === presetLoadRequest.current) {
        presetLoadGate.current.release();
        setPresetLoading(false);
      }
    }
  };
  // A saved preset is "on" when every setting it stores matches the form.
  const current = snapshotPresetSettings(form, lyricTiming) as Record<string, unknown>;
  const userPresetActive = (preset: NamedPreset<Yue2JointTrainRequest>) =>
    Object.entries(preset.settings).every(
      ([key, value]) => JSON.stringify(value) === JSON.stringify(current[key]),
    );
  return {
    presetState,
    presets,
    setPresetError,
    presetLoading,
    presetLoadGate,
    loadPreset,
    userPresetActive,
  };
}
