// providerSelectorModel.ts - the provider snapshot cache and persisted model
// selections. Split out of ProviderSelector.tsx so that file exports components
// only (react-refresh/only-export-components).

import { queryClient } from '@/queries/client';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import { writeJson } from '@/utils/storage/storageJson';
import { readJson } from '@/utils/storage/storageJson';

// ── Provider type (local, matches API response) ─────
export interface LlmProviderInfo {
  id: string;
  name: string;
  available: boolean;
  models: string[];
  default_model: string;
}

// ── Global provider cache ─────────────────────────────────────────────────
/** The provider snapshot every selector observes. */
export const providersOptions = () =>
  snapshotOptions<LlmProviderInfo[]>('lireek', '/lireek/providers');

/** Read through the same cache entry the selectors observe. A forced refresh
 *  asks the server but still writes the answer back, so callers and observers
 *  can never disagree about which list is current. */
export async function getCachedProviders(forceRefresh = false): Promise<LlmProviderInfo[]> {
  const options = providersOptions();
  const data = await queryClient.query(forceRefresh ? { ...options, staleTime: 0 } : options);
  return data.filter((p) => p.available);
}

// ── localStorage persistence for model selections ─────────────────────────
const STORAGE_KEY = 'lireek-model-selections';

export interface ModelSelections {
  profiling: { provider: string; model: string };
  generation: { provider: string; model: string };
  refinement: { provider: string; model: string };
  coverCaption: { provider: string; model: string };
}

export function loadSelections(): ModelSelections {
  const defaults: ModelSelections = {
    profiling: { provider: '', model: '' },
    generation: { provider: '', model: '' },
    refinement: { provider: '', model: '' },
    coverCaption: { provider: '', model: '' },
  };
  // Merge defensively — the stored value may be '{}' or a partial shape.
  const parsed = readJson<Partial<ModelSelections>>(STORAGE_KEY, {});
  return {
    profiling: { ...defaults.profiling, ...parsed.profiling },
    generation: { ...defaults.generation, ...parsed.generation },
    refinement: { ...defaults.refinement, ...parsed.refinement },
    coverCaption: { ...defaults.coverCaption, ...parsed.coverCaption },
  };
}

/** Pure: returns a new ModelSelections with only `role` changed — the other
 *  roles are untouched. Used by TripleProviderSelector's updateRole, and
 *  tested directly so a future edit can't make one role's pick bleed into
 *  another or drop a sibling role. */
export function updateModelSelection(
  current: ModelSelections,
  role: keyof ModelSelections,
  provider: string,
  model: string,
): ModelSelections {
  return { ...current, [role]: { provider, model } };
}

export function saveSelections(sel: ModelSelections) {
  writeJson(STORAGE_KEY, sel);
}
