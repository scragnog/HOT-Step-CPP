// persist.ts — the per-key localStorage adapter and per-backend key scoping.
//
// Ledger 22.2. Moved out of globalParamsStore so the key rules have one home:
// the initial hydrate, the backend switch and the preset/profile writer all
// read this table.
//
// A handful of fields are NOT global: they are remembered per generation
// backend. MiniMax-Music3 runs the SAME Lua solver/scheduler/guidance plugins
// as ACE-Step but through a completely different denoiser, so a pick that is
// right for one is usually wrong for the other -- and until this existed both
// backends read and wrote one `hs-inferMethod`, so changing the solver in MM3
// mode silently rewrote the ACE-Step setting (and vice versa).
//
// Key rule: 'ace' keeps the BARE `hs-*` key, every other backend gets
// `hs-*@<backendId>`. That means zero migration for existing installs -- the
// ACE settings people already have stay exactly where they are.
//
// First visit to a non-'ace' backend SEEDS (and persists) from the bare key,
// so switching forks the settings in force rather than snapping to defaults.
// After that one write the two are fully independent.

import { GENERATION_DEFAULTS as GLOBAL_PARAM_DEFAULTS } from '../../../../server/src/contracts/generationControls';
import { readJson, readStringOrNull, writeJson } from '@/utils/storage/storageJson';
import { useBackendStore } from '../backendStore';

export function readKey<T>(key: string, fallback: T): T {
  return readJson(key, fallback);
}

export function writeKey<T>(key: string, value: T): void {
  try {
    writeJson(key, value);
  } catch {
    /* full */
  }
}

export const BACKEND_SCOPED_FIELDS = [
  { field: 'inferMethod', key: 'hs-inferMethod', fallback: GLOBAL_PARAM_DEFAULTS.inferMethod },
  { field: 'scheduler', key: 'hs-scheduler', fallback: GLOBAL_PARAM_DEFAULTS.scheduler },
  { field: 'guidanceMode', key: 'hs-guidanceMode', fallback: GLOBAL_PARAM_DEFAULTS.guidanceMode },
  // The picks' declared params travel with the picks: "stork2:substeps" may
  // want a different value on each backend's sampler.
  { field: 'pluginParams', key: 'hs-pluginParams', fallback: GLOBAL_PARAM_DEFAULTS.pluginParams },
  // Backend-declared extension knobs. Per backend by definition -- two
  // backends may each declare a knob called `steps` and mean different things.
  {
    field: 'backendParams',
    key: 'hs-backendParams',
    fallback: GLOBAL_PARAM_DEFAULTS.backendParams,
  },
] as const;

export type BackendScopedField = (typeof BACKEND_SCOPED_FIELDS)[number]['field'];

const BACKEND_SCOPED_KEYS: readonly string[] = BACKEND_SCOPED_FIELDS.map((f) => f.key);

/** Live active backend id. 'ace' for every install with no second backend. */
export function activeBackendId(): string {
  return useBackendStore.getState().activeBackendId || 'ace';
}

/**
 * localStorage key for `base` under `backendId`. Unscoped keys pass through
 * unchanged, so this is safe to call on any hs-* key.
 *
 * Exported because the preset/profile writer (utils/training/paramProfiles.ts)
 * persists store fields by key without going through the setters -- applying a
 * preset while MM3 is active must land in MM3's slot, not ACE's.
 */
export function scopedKey(base: string, backendId: string = activeBackendId()): string {
  if (!BACKEND_SCOPED_KEYS.includes(base)) return base;
  return backendId === 'ace' ? base : `${base}@${backendId}`;
}

export function readScoped<T>(
  base: string,
  fallback: T,
  backendId: string = activeBackendId(),
): T {
  const key = scopedKey(base, backendId);
  if (key !== base && readStringOrNull(key) === null) {
    // First visit to this backend: fork from whatever is in force rather
    // than resetting the user to defaults, and persist it so a later
    // change on the OTHER backend can't drift this one.
    const seeded = readKey(base, fallback);
    writeKey(key, seeded);
    return seeded;
  }
  return readKey(key, fallback);
}
