import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { readStringOrNull } from '@/utils/storage/storageJson';
import { readStored, writeStored, type NamedPreset } from './trainingPresetStore';

export const YUE2_JOINT_PRESETS_KEY = 'hs-yue2-joint-presets';

/** The saved joint presets, with the one tuned-era migration applied.
 *
 *  The 2026-09-28 reset dropped the learning rate the user had tuned by hand
 *  (2e-4 / 1e-4), because the fixed recipe now supplies it. A preset that
 *  carried either value loses the key once; a value the user set themselves
 *  after the reset is kept, which is what the flag records. */
export function readYue2JointPresets(): NamedPreset<Yue2JointTrainRequest>[] {
  const list = readStored<NamedPreset<Yue2JointTrainRequest>[]>(YUE2_JOINT_PRESETS_KEY, []);
  if (typeof window === 'undefined') return list;
  const flag = `${YUE2_JOINT_PRESETS_KEY}:lr-reset-2026-09-28`;
  if (readStringOrNull(flag)) return list;
  const cleaned = list.map((preset) => {
    if (preset.settings.lr !== 2e-4 && preset.settings.lr !== 1e-4) return preset;
    const { lr: _lr, ...settings } = preset.settings;
    return { ...preset, settings };
  });
  writeStored(YUE2_JOINT_PRESETS_KEY, cleaned);
  writeStored(flag, 1);
  return cleaned;
}
