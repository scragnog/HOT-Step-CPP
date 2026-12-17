// useAitkForm.ts — the joint training form state, its persistence and the
// per-scope restore of the saved form.

import { useEffect, useMemo, useState } from 'react';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { writeStored } from '@/components/training-studio/lib/trainingPresetStore';
import { DEFAULT_FORM, FIXED_RECIPE_SCHEDULE, baselineFor } from '../yue2AitkModel';
import { FORM_KEY, readStoredForm } from '../yue2AitkFormStorage';
import { PRESET_EXCLUDED_KEYS, snapshotPresetSettings } from '../yue2AitkPresets';

export function useAitkForm({
  datasetId,
  trainingWorker,
  lyricTiming,
  onLyricTimingChange,
}: {
  datasetId: string;
  trainingWorker: string | null;
  lyricTiming: boolean;
  onLyricTimingChange: (value: boolean) => void;
}) {
  const [storedForm, setForm] = useState<Yue2JointTrainRequest>(() => readStoredForm(datasetId));
  // Saved forms, imported presets and resume records can contain old overrides.
  // Display, persist and submit the same schedule the server will run.
  const form = useMemo(
    () =>
      storedForm.method === 'fixed-recipe'
        ? { ...storedForm, ...FIXED_RECIPE_SCHEDULE }
        : storedForm,
    [storedForm],
  );
  useEffect(() => {
    if (typeof window !== 'undefined') {
      writeStored(`${FORM_KEY}${datasetId}`, form);
    }
  }, [datasetId, form]);
  // Switching dataset (or worker) restores that scope's saved form before the
  // history query runs. Render-time, keyed on the scope.
  const cardScope = `${datasetId}|${trainingWorker ?? ''}`;
  const [cardScopeSeen, setCardScopeSeen] = useState<string | null>(null);
  if (cardScopeSeen !== cardScope) {
    setCardScopeSeen(cardScope);
    setForm(readStoredForm(datasetId));
  }
  const set = <K extends keyof Yue2JointTrainRequest>(key: K, value: Yue2JointTrainRequest[K]) =>
    setForm((previous) => ({ ...previous, [key]: value }));
  // Settings that differ from the recipe defaults, per-run paths excluded
  // (#200). Each one can be reset on its own, or all at once.
  const changedSettings = Object.entries(snapshotPresetSettings(form, lyricTiming)).filter(
    ([key, value]) =>
      key !== 'saveEveryIsDefault' &&
      (JSON.stringify(value) !== JSON.stringify(baselineFor(form)[key]) ||
        (key === 'saveEvery' && form.saveEveryIsDefault === false)),
  );
  const resetSetting = (key: string) => {
    if (key === 'lyricTiming') {
      onLyricTimingChange(false);
      return;
    }
    setForm((previous) => ({
      ...previous,
      [key]: baselineFor(previous)[key],
      ...(key === 'saveEvery' ? { saveEveryIsDefault: true } : {}),
    }));
  };
  const resetAllSettings = () => {
    setForm((previous) => {
      const excluded = Object.fromEntries([...PRESET_EXCLUDED_KEYS].map(key => [key, previous[key]]));
      return { ...DEFAULT_FORM, saveEveryIsDefault: true, ...excluded } as Yue2JointTrainRequest;
    });
    if (lyricTiming) onLyricTimingChange(false);
  };
  return {
    storedForm,
    form,
    setForm,
    set,
    changedSettings,
    resetSetting,
    resetAllSettings,
  };
}
