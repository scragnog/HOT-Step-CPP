import { logWarn } from '@/utils/log';
// backendStore.ts — Zustand store for the multi-backend registry
//
// Backends are the registered generation engines behind /api/backends — ACE-Step
// 1.5 today, future engines (e.g. MiniMax-Music3) later. See
// docs/plans/multi-backend-architecture.md §4.5. Almost every install only ever
// has ONE backend registered ('ace'); BackendToggle stays hidden until a second
// one exists, so this store is inert (one entry, no UI) for the common case.
//
// Fetch-on-demand, not polled: callers refetch capabilities explicitly (on
// mount / on backend switch) rather than the store running an interval loop.

import { create } from 'zustand';
import { queryClient } from '@/queries/client';
import {
  backendsOptions,
  backendModelsOptions,
  capabilitiesOptions,
  usableCapabilities,
} from '@/queries/global-models/options';
import { queryManager } from '@/queries/invalidation';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { BACKEND_MODELS_RESOURCE, SHARED, scopeOf } from '@/queries/keys';
import { apiClient } from '@/services/httpClient';
import { projectQuery } from '@/queries/global-models/projection';
import type { Query } from '@tanstack/react-query';
import { errorMessage } from '@/utils/format/errorMessage';
import { readStringOrNull, writeString } from '@/utils/storage/storageJson';

// ── Active-backend mirror ──
//
// The server owns the active backend (persisted in its `settings` table), but
// it is one fetch away and the store is constructed synchronously at import.
// globalParamsStore hydrates its PER-BACKEND fields (solver / scheduler /
// guidance, plugin + extension params) from this id at that same moment, so
// booting on 'ace' and correcting a tick later would flash ACE's sampler
// settings — and, worse, a knob moved inside that window would be written to
// ACE's slot while MiniMax-Music3 was the active backend.
//
// So mirror the last known id locally and start from it. fetchBackends()
// overwrites it with the server's answer immediately; the two only ever
// disagree if the DB was changed by another client.
const ACTIVE_KEY = 'hs-activeBackend';

function readActiveMirror(): string {
  return readStringOrNull(ACTIVE_KEY) || 'ace';
}

function writeActiveMirror(id: string): void {
  writeString(ACTIVE_KEY, id);
}

import type { BackendCapabilities, BackendInfo, BackendModelCatalogue } from './backend/types';
export type {
  BackendCapabilities,
  BackendCoreCapabilities,
  BackendExtensionGroup,
  BackendExtensionParam,
  BackendFeatureCapabilities,
  BackendInfo,
  BackendModelCatalogue,
} from './backend/types';

interface BackendState {
  backends: BackendInfo[];
  activeBackendId: string;
  /** Per-backend capability manifest, keyed by backend id. */
  capabilities: Record<string, BackendCapabilities>;
  /** Per-backend model catalogue, keyed by backend id. */
  models: Record<string, BackendModelCatalogue>;
  loading: boolean;
  error: string | null;

  fetchBackends: () => Promise<void>;
  fetchCapabilities: (id?: string) => Promise<void>;
  fetchModels: (id?: string) => Promise<void>;
  /** Post a bucket->value selection. Returns true on success. Refetches the
   *  catalogue so `defaults` reflects what the engine actually resolved. */
  selectModels: (selection: Record<string, string>, id?: string) => Promise<boolean>;
  switchBackend: (id: string) => Promise<void>;
}

// One entry per selectModels call still in flight, in call order. Each call
// removes only its own entry: two saves may carry the same value for a key, so
// value equality cannot say whose it is.
const _pending = new Map<string, Array<Record<string, string>>>();

/** Selections posted by selectModels whose refetch has not landed yet, later
 *  calls winning, so a reader of `defaults` can lay them over the stale
 *  values. Empty otherwise. */
export function pendingSelection(backendId: string): Readonly<Record<string, string>> {
  return Object.assign({}, ...(_pending.get(backendId) ?? []));
}

export const useBackendStore = create<BackendState>((set, get) => ({
  backends: [],
  // Last known active id (mirrored to localStorage, see above) so the
  // per-backend UI state hydrates correctly on the very first render.
  // Falls back to 'ace' — the server's default and every pre-multi-backend
  // install; overwritten by fetchBackends() once the registry responds.
  activeBackendId: readActiveMirror(),
  capabilities: {},
  models: {},
  loading: false,
  error: null,

  fetchBackends: async () => {
    set({ loading: true, error: null });
    try {
      const data = await queryClient.query(backendsOptions());
      const activeId = data.activeId || 'ace';
      writeActiveMirror(activeId);
      set({
        backends: Array.isArray(data.backends) ? data.backends : [],
        activeBackendId: activeId,
        loading: false,
      });
    } catch (err) {
      // Advisory — a failed fetch must not break generation. Every consumer
      // (getGlobalParams, BackendToggle) treats an empty/single-entry list as
      // "no multi-backend UI", which is exactly the pre-feature behaviour.
      logWarn('backendStore', 'fetch failed:', errorMessage(err));
      set({ loading: false, error: errorMessage(err) });
    }
  },

  fetchCapabilities: async (id) => {
    const backendId = id || get().activeBackendId;
    if (!backendId) return;
    try {
      await queryClient.query(capabilitiesOptions(backendId));
    } catch (err) {
      logWarn('backendStore', `capabilities fetch failed for "${backendId}":`, errorMessage(err));
    }
  },

  fetchModels: async (id) => {
    const backendId = id || get().activeBackendId;
    if (!backendId) return;
    try {
      await queryClient.query(backendModelsOptions(backendId));
    } catch (err) {
      // Advisory, like fetchCapabilities: an empty catalogue renders as
      // "no models found", which is the honest degrade.
      logWarn('backendStore', `models fetch failed for "${backendId}":`, errorMessage(err));
    }
  },

  selectModels: async (selection, id) => {
    const backendId = id || get().activeBackendId;
    if (!backendId) return false;
    // Until the refetch lands, `defaults` still holds the previous pick; a job
    // queued in that window must see this selection (pendingSelection).
    const mine = { ...selection };
    _pending.set(backendId, [...(_pending.get(backendId) ?? []), mine]);
    try {
      await queryClient.cancelQueries({ queryKey: backendModelsOptions(backendId).queryKey });
      // Re-read rather than trusting the request: the engine may fall back to
      // a different quant if the requested file vanished. Silent: every caller
      // renders its own inline note on !ok (the adapter-dropdown legs, the
      // backend-models dropdown, PresetSettingsModal) or swallows deliberately
      // (yue2CaptionSource), so their line is the sole notifier.
      await writeAndInvalidate(
        queryClient,
        () =>
          apiClient.post('/backends/models', { backend: backendId, selection }, { silent: true }),
        keysPlan(backendModelsOptions(backendId).queryKey),
      );
      await get().fetchModels(backendId);
      return true;
    } catch {
      // No global toast — the write is silent and every caller owns its own
      // inline note (or swallows deliberately).
      return false;
    } finally {
      const rest = (_pending.get(backendId) ?? []).filter((p) => p !== mine);
      if (rest.length) _pending.set(backendId, rest);
      else _pending.delete(backendId);
    }
  },

  switchBackend: async (id) => {
    set({ error: null });
    try {
      await queryClient.cancelQueries({ queryKey: backendsOptions().queryKey });
      // The plan depends on the write's RESULT (the server resolves the
      // requested id to the active backend), so capture it in a holder: the
      // fn runs first, and the plan reads what the write saw. Refetch on
      // success — the new active backend's manifest may not be cached yet (or
      // may be stale from a previous session). The manager still owns the
      // invalidateQueries call.
      let activeId = id;
      const data = await writeAndInvalidate(
        queryClient,
        async () => {
          const res = await apiClient.post<{ activeId: string }>('/backends/active', { id });
          activeId = res.activeId;
          return res;
        },
        (client) =>
          queryManager.invalidate(
            client,
            backendsOptions().queryKey,
            capabilitiesOptions(activeId).queryKey,
            backendModelsOptions(activeId).queryKey,
          ),
      );
      queryClient.setQueryData(
        backendsOptions().queryKey,
        (old) =>
          old && {
            ...old,
            activeId: data.activeId,
            backends: old.backends.map((b) => ({ ...b, active: b.id === data.activeId })),
          },
      );
      writeActiveMirror(data.activeId);
      set({
        activeBackendId: data.activeId,
        backends: get().backends.map((b) => ({ ...b, active: b.id === data.activeId })),
      });
      await get().fetchCapabilities(data.activeId);
      await get().fetchModels(data.activeId);
    } catch {
      // Transport failure already toasted by the global handler.
    }
  },
}));

// Legacy selectors remain projections of canonical, backend-scoped cache data.
// This listener never fetches and is removed before HMR replaces the module.
function applyBackendProjection(query: Query) {
  const { queryKey, state } = query;
  if (scopeOf(queryKey)?.api !== apiClient.baseUrl || state.data === undefined) return;
  const backend = scopeOf(queryKey)?.backend;
  if (queryKey[1] === SHARED.capabilities && backend) {
    const data = state.data as BackendCapabilities;
    const previous = useBackendStore.getState().capabilities;
    const usable = usableCapabilities(previous[backend], data);
    if (usable === previous[backend]) return;
    useBackendStore.setState({ capabilities: { ...previous, [backend]: usable } });
  }
  if (queryKey[1] === BACKEND_MODELS_RESOURCE && backend) {
    useBackendStore.setState((s) => ({
      models: { ...s.models, [backend]: state.data as BackendModelCatalogue },
    }));
  }
}
queryClient.getQueryCache().getAll().forEach(applyBackendProjection);
const detachQueryProjection = queryClient.getQueryCache().subscribe((event) => {
  if (event.type === 'updated' && event.action.type === 'success')
    applyBackendProjection(event.query);
  if (event.type === 'removed' && scopeOf(event.query.queryKey)?.api === apiClient.baseUrl) {
    const backend = scopeOf(event.query.queryKey)?.backend;
    if (!backend) return;
    const field =
      event.query.queryKey[1] === SHARED.capabilities
        ? 'capabilities'
        : event.query.queryKey[1] === BACKEND_MODELS_RESOURCE
          ? 'models'
          : null;
    if (field) {
      const next = { ...useBackendStore.getState()[field] };
      delete next[backend];
      useBackendStore.setState({ [field]: next });
    }
  }
});
const detachBackends = projectQuery<{ backends: BackendInfo[]; activeId: string }>(
  queryClient,
  backendsOptions().queryKey,
  (data) => {
    const activeId = data.activeId || 'ace';
    writeActiveMirror(activeId);
    useBackendStore.setState({ backends: data.backends, activeBackendId: activeId });
  },
);
if (import.meta.hot)
  import.meta.hot.dispose(() => {
    detachQueryProjection();
    detachBackends();
  });
