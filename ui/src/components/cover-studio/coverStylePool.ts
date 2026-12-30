import type { StylePreset } from '../create/stylePresetData';

export function coverStyleInputs<T extends { caption: string }>(input: T, pool: readonly StylePreset[]): T[] {
  return pool.map(preset => ({ ...structuredClone(input), caption: preset.value }));
}
