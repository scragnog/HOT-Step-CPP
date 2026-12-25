import type { GenerationParams } from '@/types';
import type { CreateIntent } from '../../../../server/src/contracts/resolution';
import type { StylePreset } from './stylePresetData';

// Resolve saved IDs against today's list so edits take effect and deleted
// presets cannot contribute a job, even if their IDs are still stored.
export function selectedStyles(presets: readonly StylePreset[], ids: readonly string[]) {
  const selected = new Set(ids);
  return presets.filter(p => selected.has(p.id));
}

export function randomStyle(pool: readonly StylePreset[], random = Math.random): StylePreset | undefined {
  return pool[Math.floor(random() * pool.length)];
}

export function queueStylePool(
  pool: readonly StylePreset[],
  content: Partial<GenerationParams>,
  submit: (params: Partial<GenerationParams>, intent: CreateIntent) => void,
) {
  // Use the same resolved lyrics for every row. A plain Create intent keeps
  // the server from expanding or decorating the preset a second time.
  for (const preset of pool) {
    const params = { ...content, caption: preset.value };
    submit(params, { kind: 'create', params });
  }
}
