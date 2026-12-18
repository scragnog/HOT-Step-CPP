// params/scopes.ts — the per-backend field scope.
//
// The `hs-*@<backend>` rule itself is written down in `persist.ts`; this module
// applies it: the initial hydrate and each backend switch read every scoped
// field, and the two cross-backend helpers write or read another backend's slot
// while a different one is active (a training ladder sets MM3's adapter from any
// mode; a preview renders with the YuE2 planner's sampler settings).
//
// The two helpers that touch live state are built over a read callback rather
// than importing the store, because the store imports this module — the same
// host pattern `audioQueue/failedRenders.ts` uses.

import type { ParamState } from './model';
import {
  activeBackendId,
  BACKEND_SCOPED_FIELDS,
  readScoped,
  scopedKey,
  writeKey,
  type BackendScopedField,
} from './persist';

/** Every per-backend field, read for `backendId`. Used for the initial store
 *  hydrate and again on each backend switch. */
export function hydrateBackendScoped(
  backendId: string = activeBackendId(),
): Pick<ParamState, BackendScopedField> {
  const out: Record<string, unknown> = {};
  for (const f of BACKEND_SCOPED_FIELDS) out[f.field] = readScoped(f.key, f.fallback, backendId);
  // The table above is the whole field list, so the object has exactly these keys.
  return out as Pick<ParamState, BackendScopedField>;
}

/** The slice of the store these two helpers need, read at call time. */
export type ScopesHost = {
  readonly backendParams?: Record<string, unknown>;
  readonly setBackendParam: (key: string, v: unknown) => void;
};

/** setBackendParam for `backendId`'s bag, whichever backend is active: a
 *  training ladder's "Use this checkpoint" sets MM3's adapter from any mode. */
function setBackendParamFor(
  read: () => ScopesHost,
  backendId: string,
  key: string,
  v: unknown,
): void {
  if (activeBackendId() === backendId) {
    read().setBackendParam(key, v);
    return;
  }
  writeKey(scopedKey('hs-backendParams', backendId), {
    ...readScoped<Record<string, unknown>>('hs-backendParams', {}, backendId),
    [key]: v,
  });
}

/** The YuE2 LM tab's planner/composer sampler settings and CFG, whichever
 *  backend is active: training previews render with them. */
function yue2SamplerSnapshot(read: () => ScopesHost): Record<string, number | string> {
  const bp =
    (activeBackendId() === 'yue2'
      ? read().backendParams
      : readScoped<Record<string, unknown>>('hs-backendParams', {}, 'yue2')) ?? {};
  const out: Record<string, number | string> = {};
  for (const [k, v] of Object.entries(bp)) {
    if (
      /^yue2(Plan|Sem|End)[A-Za-z]+$|^yue2CfgScale$/.test(k) &&
      (typeof v === 'number' || typeof v === 'string') &&
      v !== ''
    )
      out[k] = v;
  }
  return out;
}

export function createScopes(read: () => ScopesHost): {
  setBackendParamFor: (backendId: string, key: string, v: unknown) => void;
  yue2SamplerSnapshot: () => Record<string, number | string>;
} {
  return {
    setBackendParamFor: (backendId, key, v) => setBackendParamFor(read, backendId, key, v),
    yue2SamplerSnapshot: () => yue2SamplerSnapshot(read),
  };
}
