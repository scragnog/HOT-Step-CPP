// stylePresetStore.ts — the user's saved style presets, and their one React binding.
//
// The collection lives here rather than in `stylePresetManager.tsx` for two
// reasons: a component file may export only components (React fast refresh), and
// the Tiers shell reads the same list through `useStylePresets`, so the hook
// needs a home that is not a component. The built-in table stays in
// `stylePresetData.ts`, which skin-api re-exports beside this hook.

import { useEffect, useSyncExternalStore } from 'react';
import { PresetCollection } from '@/services/presetCollection';
import type { AiContinuePresetBody } from '@/services/preferencesApi';

const collection = new PresetCollection<AiContinuePresetBody>({
  family: 'create-style',
  migratedFlag: 'create-style:no-legacy',
  legacyItems: async () => [],
});

export function useStylePresets() {
  const snapshot = useSyncExternalStore(collection.subscribe, collection.getSnapshot);
  useEffect(() => {
    void collection.load();
  }, []);
  return snapshot;
}

export { collection as stylePresetCollection };
