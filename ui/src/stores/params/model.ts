// params/model.ts — the field model behind `globalParamsStore`.
//
// Split out of `../globalParamsStore.ts`. This is the shape of
// the parameters, not the store that holds them: the field types derived from the
// shared server contract, the two key unions the descriptor API is typed on, and
// the normalisers that keep a stored value usable. The store imports these and
// re-exports the public names, so no importer moved.

import { GENERATION_DEFAULTS as GLOBAL_PARAM_DEFAULTS } from '../../../../server/src/contracts/generationControls';
import type { GenerationParams, GenerationParamsSnapshot, StableStepBackend } from '../../types';
import type { Seed } from '@/utils/seed';

export interface AdapterGroupScales {
  self_attn: number;
  cross_attn: number;
  mlp: number;
  cond_embed: number;
  time_embed: number;
  proj_in: number;
}

// attn / mlp: SA3 per-group strength multipliers (default 1); StableStep ignores them.
export type Sa3AdapterSelection = {
  name: string;
  scale: number;
  enabled: boolean;
  attn?: number;
  mlp?: number;
};

/**
 * The store's parameter fields. Derived from the shared GENERATION_DEFAULTS so
 * a field's type is the same one the request builder and the server contract
 * use, rather than whatever a consumer happens to read. Two deliberate
 * departures: the seeds carry uint64 values as decimal strings (utils/seed.ts),
 * and `ditSlidingWindow` is pinned in the store because the UI control that
 * used it is parked -- see the field's comment in the store.
 */
export type ParamState = Omit<typeof GLOBAL_PARAM_DEFAULTS, 'seed'> & {
  seed: Seed;
  ditSlidingWindow: number;
  /** SA3's own adapter picker — separate from StableStep's selection. */
  sa3Adapters: Sa3AdapterSelection[];
};

/** A parameter field (not one of the store's actions). */
export type GlobalParamKey = keyof ParamState;

/** The parameter fields whose value is a plain number. */
export type NumericGlobalParamKey = {
  [K in keyof ParamState]: ParamState[K] extends number ? K : never;
}[keyof ParamState];

/** Every `<field>` gets its `set<Field>` action, typed from that same field.
 *  `pluginParams`/`backendParams` are bags written through setPluginParam /
 *  setBackendParam, not whole-bag setters. */
type ParamSetters = {
  [
    K in keyof Omit<ParamState, 'pluginParams' | 'backendParams'> as `set${Capitalize<string & K>}`
  ]: (v: ParamState[K]) => void;
};

/** Full store shape: parameters, their setters, and the few non-field actions. */
export type GlobalParamsState = ParamState &
  ParamSetters & {
    toggleAdapterInStack: (path: string, scale?: number) => void;
    setAdapterStackScale: (path: string, scale: number) => void;
    setAdapterStackWindow: (path: string, stepStart: number, stepEnd: number) => void;
    setBackendParam: (key: string, v: unknown) => void;
    setPluginParam: (key: string, value: string) => void;
    resetPluginParams: (pluginName: string) => void;
    setMm3RefinerSettings: (patch: Partial<Mm3RefinerSettings>) => void;
    getGlobalParams: (overrides?: Record<string, unknown>) => GenerationParamsSnapshot;
  };

/** The store's actions without its parameter fields. */
export type GlobalParamsActions = Omit<GlobalParamsState, keyof ParamState>;

export function primarySa3Selection(selection: Sa3AdapterSelection[]) {
  // Older installs could enable several. Keep the first selected adapter.
  const selected = Array.isArray(selection) && selection.find((a) => a?.enabled && a.name);
  return selected ? [selected] : [];
}

export function enabledSa3Adapters(selection: Sa3AdapterSelection[]) {
  return selection
    .filter((a) => a.enabled && a.scale !== 0)
    .map(({ name, scale, attn, mlp }) => ({
      name,
      scale,
      ...(attn !== undefined && attn !== 1 ? { attn } : {}),
      ...(mlp !== undefined && mlp !== 1 ? { mlp } : {}),
    }));
}

export type Mm3RefinerSettings = Pick<
  GenerationParams,
  | 'mm3RefinerEnabled'
  | 'mm3RefinerSteps'
  | 'mm3RefinerWindowSeconds'
  | 'mm3RefinerOverlapSeconds'
  | 'mm3RefinerMix'
>;

/** Use the same bounds for committed settings, profiles and request assembly. */
export function normalizeMm3RefinerSettings(
  raw: Mm3RefinerSettings,
): Required<Mm3RefinerSettings> {
  const number = (v: number | undefined, fallback: number) =>
    typeof v === 'number' && Number.isFinite(v) ? v : fallback;
  const window = Math.max(
    0,
    number(raw.mm3RefinerWindowSeconds, GLOBAL_PARAM_DEFAULTS.mm3RefinerWindowSeconds),
  );
  const overlap = Math.max(
    0,
    number(raw.mm3RefinerOverlapSeconds, GLOBAL_PARAM_DEFAULTS.mm3RefinerOverlapSeconds),
  );
  return {
    mm3RefinerEnabled: raw.mm3RefinerEnabled === true,
    mm3RefinerSteps: Math.max(
      1,
      Math.min(64, Math.round(number(raw.mm3RefinerSteps, GLOBAL_PARAM_DEFAULTS.mm3RefinerSteps))),
    ),
    mm3RefinerWindowSeconds: window,
    mm3RefinerOverlapSeconds: window > 0 && overlap >= window ? Math.max(0, window - 0.1) : overlap,
    mm3RefinerMix: Math.max(
      0,
      Math.min(1, number(raw.mm3RefinerMix, GLOBAL_PARAM_DEFAULTS.mm3RefinerMix)),
    ),
  };
}

export { GLOBAL_PARAM_DEFAULTS };

export function normalizeModelSelection(field: 'vaeModel', value: unknown): string;
export function normalizeModelSelection(
  field: 'stableStepBackend',
  value: unknown,
): StableStepBackend;
export function normalizeModelSelection(
  field: 'vaeModel' | 'stableStepBackend',
  value: unknown,
): string {
  if (field === 'vaeModel') {
    return typeof value === 'string' && !/\.onnx$/i.test(value)
      ? value
      : GLOBAL_PARAM_DEFAULTS.vaeModel;
  }
  return value === 'gguf' ? 'gguf' : GLOBAL_PARAM_DEFAULTS.stableStepBackend;
}
