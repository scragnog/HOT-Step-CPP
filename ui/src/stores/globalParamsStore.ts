// globalParamsStore.ts -- Zustand store for the global generation params
//
// Migrated from React Context + usePersistedState to Zustand with
// per-field localStorage keys.  Consumers use selectors:
//   const val = useGlobalParamsStore(s => s.fieldName);
//
// Uses the SAME hs-* localStorage keys -- zero migration needed.

import { create } from 'zustand';
import { useShallow } from 'zustand/react/shallow';
import { useBackendStore } from './backendStore';
import { writeKey, activeBackendId } from './params/persist';
import { createScopes, hydrateBackendScoped } from './params/scopes';
import { GLOBAL_PARAM_DEFAULTS, type ParamState, type GlobalParamsState } from './params/model';
import { readInitialParams } from './params/initialState';
import { createSetters, mirrorActiveModels } from './params/actions';
import { buildGlobalParams } from './params/derived';

export { GLOBAL_PARAM_DEFAULTS, normalizeMm3RefinerSettings, normalizeModelSelection } from './params/model';
export type {
  AdapterGroupScales,
  GlobalParamKey,
  GlobalParamsState,
  NumericGlobalParamKey,
  Sa3AdapterSelection,
} from './params/model';
export { scopedKey } from './params/persist';

export const useGlobalParamsStore = create<GlobalParamsState>()((set, get) => {
  const fieldSetter =
    <K extends keyof ParamState>(key: K, storageKey: string) =>
    (v: ParamState[K]) => {
      set({ [key]: v } as Partial<GlobalParamsState>);
      writeKey(storageKey, v);
    };

  return {
    ...readInitialParams(),
    ...createSetters(set, get, fieldSetter),
    getGlobalParams: (overrides?: Record<string, unknown>) => buildGlobalParams(get, overrides),
  };
});

// -- Narrow subscriptions --
//
// A bare `useGlobalParamsStore()` re-renders the caller on EVERY one of the
// 200+ params (seed, steps, each post-processing stage...). Controls that touch
// a fixed set of fields use this instead: it subscribes to those keys only, and
// useShallow keeps the returned object stable between renders so `gp` can still
// be used in dependency arrays.
//
// `keys` must be a module-level constant.
export function useGlobalParamsSlice<K extends keyof GlobalParamsState>(
  keys: readonly K[],
): Pick<GlobalParamsState, K> {
  return useGlobalParamsStore(
    useShallow((s: GlobalParamsState) => {
      const out = {} as Pick<GlobalParamsState, K>;
      for (const k of keys) out[k] = s[k];
      return out;
    }),
  );
}

// -- Reset affordances --
//
// Every control repeated the same three-line dance to offer a reset:
//
//   onReset={gp.useCotCaption !== GLOBAL_PARAM_DEFAULTS.useCotCaption
//     ? () => gp.setUseCotCaption(GLOBAL_PARAM_DEFAULTS.useCotCaption) : undefined}
//
// `paramReset(key)` is that whole expression. It returns undefined when the
// field already holds its default, so <ParamLabel>'s reset affordance stays
// hidden exactly as before.
//
// The read is deliberately not a subscription: every call site already
// subscribes to the field it resets (that is how it knows the value is
// non-default), which is also what keeps the value fresh at render time.
const PARAM_DEFAULTS: Partial<ParamState> = GLOBAL_PARAM_DEFAULTS;

function setterName<K extends keyof ParamState>(key: K): `set${Capitalize<K & string>}` {
  return `set${key.charAt(0).toUpperCase()}${key.slice(1)}` as `set${Capitalize<K & string>}`;
}

export function paramReset<K extends keyof ParamState>(key: K): (() => void) | undefined {
  const state = useGlobalParamsStore.getState();
  const fallback = PARAM_DEFAULTS[key];
  if (state[key] === fallback) return undefined;
  // The setter map is generated from the same field list (ParamSetters), so the
  // name lookup is exact; the cast only re-attaches the generic parameter.
  const set = state[setterName(key) as keyof GlobalParamsState];
  // The bags (`pluginParams`, `backendParams`) are written through their key
  // helpers, not a whole-bag setter, so they have no generated reset either.
  if (typeof set !== 'function') return undefined;
  return () => (set as (v: ParamState[K]) => void)(fallback as ParamState[K]);
}

/**
 * Write one parameter through its generated setter, named by the FIELD rather
 * than the action. `paramSet('batchSize', 2)` is `setBatchSize(2)` without the
 * call site having to know the setter's name — which is what lets a descriptor
 * table own the field and a generic control own the write (items 6 and 72).
 */
export function paramSet<K extends keyof ParamState>(key: K, value: ParamState[K]): void {
  const set = useGlobalParamsStore.getState()[setterName(key) as keyof GlobalParamsState] as
    ((v: ParamState[K]) => void) | undefined;
  if (set) set(value);
}

// -- Backend switch -> re-read the per-backend fields --
//
// One subscription rather than a call inside backendStore.switchBackend: this
// file already imports backendStore, and the reverse import would be a cycle.
// It also catches the OTHER way the active id moves -- fetchBackends() at boot
// resolving to whatever the server persisted, which the initial hydrate above
// could only guess at.
//
// Nothing is written here: hydrateBackendScoped() reads (and, on a backend's
// first visit, seeds) localStorage, so the settings the user leaves behind on
// the backend they are switching AWAY from were already persisted by its
// setters.
let lastScopedBackendId = activeBackendId();
useBackendStore.subscribe((st) => {
  const id = st.activeBackendId || 'ace';
  if (id === lastScopedBackendId) return;
  lastScopedBackendId = id;
  useGlobalParamsStore.setState(hydrateBackendScoped(id));
});

// -- Cross-backend helpers --
// Built after the store, because both read its live state. Same names and
// signatures as the hand-written pair they replaced.
const scopes = createScopes(() => useGlobalParamsStore.getState());
/** setBackendParam for `backendId`'s bag, whichever backend is active: a
 *  training ladder's "Use this checkpoint" sets MM3's adapter from any mode. */
export const setBackendParamFor = scopes.setBackendParamFor;
/** The YuE2 LM tab's planner/composer sampler settings and CFG, whichever
 *  backend is active: training previews render with them. */
export const yue2SamplerSnapshot = scopes.yue2SamplerSnapshot;

// One-shot boot sync. An existing install already has a DiT chosen in
// localStorage that the server has never been told about, and a user who never
// touches the dropdown again would otherwise never mirror it — leaving the
// Training Studio on its old "first BF16 in the catalogue" fallback.
mirrorActiveModels({
  ditModel: useGlobalParamsStore.getState().ditModel || '',
  lmModel: useGlobalParamsStore.getState().lmModel || '',
  vaeModel: useGlobalParamsStore.getState().vaeModel || '',
});

