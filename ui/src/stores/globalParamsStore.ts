// globalParamsStore.ts -- Zustand store replacing GlobalParamsContext
//
// Migrated from React Context + usePersistedState to Zustand with
// per-field localStorage keys.  Consumers use selectors:
//   const val = useGlobalParamsStore(s => s.fieldName);
//
// Uses the SAME hs-* localStorage keys -- zero migration needed.

import { create } from 'zustand';
import { GENERATION_DEFAULTS as GLOBAL_PARAM_DEFAULTS } from '../../../server/src/contracts/generationControls';
import type { GenerationParams, LmRepMode, StableStepBackend } from '../types';
import { DEFAULT_SETTINGS, type AppSettings } from '../app/appSettings';
import { useBackendStore } from './backendStore';
import { normalizeSeed, type Seed } from '@/utils/seed';
import { writeJson } from '@/utils/storage/storageJson';

const STRING_SEED_BACKENDS = new Set(['heartmula', 'yue2']);
import { apiClient } from '@/services/httpClient';

// -- Types --

export interface AdapterGroupScales {
  self_attn: number;
  cross_attn: number;
  mlp: number;
  cond_embed: number;
  time_embed: number;
  proj_in: number;
}

// attn / mlp: SA3 per-group strength multipliers (default 1); StableStep ignores them.
export type Sa3AdapterSelection = { name: string; scale: number; enabled: boolean; attn?: number; mlp?: number };

function primarySa3Selection(selection: Sa3AdapterSelection[]) {
  // Older installs could enable several. Keep the first selected adapter.
  const selected = Array.isArray(selection) && selection.find(a => a?.enabled && a.name);
  return selected ? [selected] : [];
}

function enabledSa3Adapters(selection: Sa3AdapterSelection[]) {
  return selection.filter(a => a.enabled && a.scale !== 0).map(({ name, scale, attn, mlp }) => ({
    name, scale,
    ...(attn !== undefined && attn !== 1 ? { attn } : {}),
    ...(mlp !== undefined && mlp !== 1 ? { mlp } : {}),
  }));
}

// -- Per-key localStorage adapter --

function readKey<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(key);
    return v !== null ? JSON.parse(v) : fallback;
  } catch { return fallback; }
}

function writeKey<T>(key: string, value: T): void {
  try { writeJson(key, value); } catch { /* full */ }
}

type Mm3RefinerSettings = Pick<GenerationParams, 'mm3RefinerEnabled' | 'mm3RefinerSteps'
  | 'mm3RefinerWindowSeconds' | 'mm3RefinerOverlapSeconds' | 'mm3RefinerMix'>;

/** Use the same bounds for committed settings, profiles and request assembly. */
export function normalizeMm3RefinerSettings(raw: Mm3RefinerSettings): Required<Mm3RefinerSettings> {
  const number = (v: number | undefined, fallback: number) =>
    typeof v === 'number' && Number.isFinite(v) ? v : fallback;
  const window = Math.max(0, number(raw.mm3RefinerWindowSeconds, GLOBAL_PARAM_DEFAULTS.mm3RefinerWindowSeconds));
  const overlap = Math.max(0, number(raw.mm3RefinerOverlapSeconds, GLOBAL_PARAM_DEFAULTS.mm3RefinerOverlapSeconds));
  return {
    mm3RefinerEnabled: raw.mm3RefinerEnabled === true,
    mm3RefinerSteps: Math.max(1, Math.min(64, Math.round(number(raw.mm3RefinerSteps, GLOBAL_PARAM_DEFAULTS.mm3RefinerSteps)))),
    mm3RefinerWindowSeconds: window,
    mm3RefinerOverlapSeconds: window > 0 && overlap >= window ? Math.max(0, window - 0.1) : overlap,
    mm3RefinerMix: Math.max(0, Math.min(1, number(raw.mm3RefinerMix, GLOBAL_PARAM_DEFAULTS.mm3RefinerMix))),
  };
}

// Re-export for existing control reset affordances.
export { GLOBAL_PARAM_DEFAULTS };

export function normalizeModelSelection(field: 'vaeModel', value: unknown): string;
export function normalizeModelSelection(field: 'stableStepBackend', value: unknown): StableStepBackend;
export function normalizeModelSelection(field: 'vaeModel' | 'stableStepBackend', value: unknown): string {
  if (field === 'vaeModel') {
    return typeof value === 'string' && !/\.onnx$/i.test(value) ? value : GLOBAL_PARAM_DEFAULTS.vaeModel;
  }
  return value === 'gguf' ? 'gguf' : GLOBAL_PARAM_DEFAULTS.stableStepBackend;
}

// -- Per-backend settings scope --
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
//
// Adding a field here is all it takes -- the initial hydrate, the backend
// switch and the preset/profile writer all read this table.
const BACKEND_SCOPED_FIELDS: { field: string; key: string; fallback: unknown }[] = [
  { field: 'inferMethod',   key: 'hs-inferMethod',   fallback: GLOBAL_PARAM_DEFAULTS.inferMethod },
  { field: 'scheduler',     key: 'hs-scheduler',     fallback: GLOBAL_PARAM_DEFAULTS.scheduler },
  { field: 'guidanceMode',  key: 'hs-guidanceMode',  fallback: GLOBAL_PARAM_DEFAULTS.guidanceMode },
  // The picks' declared params travel with the picks: "stork2:substeps" may
  // want a different value on each backend's sampler.
  { field: 'pluginParams',  key: 'hs-pluginParams',  fallback: GLOBAL_PARAM_DEFAULTS.pluginParams },
  // Backend-declared extension knobs. Per backend by definition -- two
  // backends may each declare a knob called `steps` and mean different things.
  { field: 'backendParams', key: 'hs-backendParams', fallback: GLOBAL_PARAM_DEFAULTS.backendParams },
];

const BACKEND_SCOPED_KEYS: readonly string[] = BACKEND_SCOPED_FIELDS.map(f => f.key);

/** Live active backend id. 'ace' for every install with no second backend. */
function activeBackendId(): string {
  return useBackendStore.getState().activeBackendId || 'ace';
}

/**
 * localStorage key for `base` under `backendId`. Unscoped keys pass through
 * unchanged, so this is safe to call on any hs-* key.
 *
 * Exported because the preset/profile writer (utils/training/paramProfiles.ts) persists
 * store fields by key without going through the setters -- applying a preset
 * while MM3 is active must land in MM3's slot, not ACE's.
 */
export function scopedKey(base: string, backendId: string = activeBackendId()): string {
  if (!BACKEND_SCOPED_KEYS.includes(base)) return base;
  return backendId === 'ace' ? base : `${base}@${backendId}`;
}

/** setBackendParam for `backendId`'s bag, whichever backend is active: a
 *  training ladder's "Use this checkpoint" sets MM3's adapter from any mode. */
export function setBackendParamFor(backendId: string, key: string, v: unknown): void {
  setBackendParamsFor(backendId, { [key]: v });
}

export function setBackendParamsFor(backendId: string, values: Record<string, unknown>): void {
  const active = activeBackendId() === backendId;
  const current = active ? useGlobalParamsStore.getState().backendParams
    : readScoped<Record<string, unknown>>('hs-backendParams', {}, backendId);
  const next = { ...current, ...values };
  if (active) useGlobalParamsStore.setState({ backendParams: next });
  writeKey(scopedKey('hs-backendParams', backendId), next);
}

/** A supplied score and replay noise seed belong to the same Create draft. */
export function setYue2ScoreInputs(abc?: string, noiseSeed?: Seed): void {
  const backendId = 'yue2';
  const active = activeBackendId() === backendId;
  const current = active ? useGlobalParamsStore.getState().backendParams
    : readKey<Record<string, unknown>>(scopedKey('hs-backendParams', backendId), readKey('hs-backendParams', {}));
  if (!abc && noiseSeed === undefined
      && current?.yue2Abc === undefined && current?.yue2NoiseSeed === undefined) return;
  const next = { ...current, yue2Abc: abc, yue2NoiseSeed: noiseSeed };
  writeKey(scopedKey('hs-backendParams', backendId), next);
  if (active) useGlobalParamsStore.setState({ backendParams: next });
}

/** YuE2 mode's settings for Flash's Renderer: YuE2 (the server keeps what the
 *  renderer reads; the composer's knobs do nothing there). */
export function yue2RendererSnapshot(): Record<string, unknown> {
  const bp = readScoped<Record<string, unknown>>('hs-backendParams', {}, 'yue2') ?? {};
  return Object.fromEntries(Object.entries(bp).filter(([k, v]) => k.startsWith('yue2') && k !== 'yue2FlashCodes'
    && (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean')));
}

/** The fields a YuE2 job carries for Renderer: Flash, with Flash mode's DiT settings. The studio adds
 *  them to its own job; they never enter backendParams, which every studio sends (#526). */
export function flashRendererParams(): Record<string, unknown> {
  const bp = readScoped<Record<string, unknown>>('hs-backendParams', {}, 'flash') ?? {};
  return { yue2Renderer: 'flash', yue2Flash: Object.fromEntries(['flashSampler', 'flashSteps', 'flashGuidance']
    .filter(key => bp[key] !== undefined).map(key => [key, bp[key]])) };
}

/** The YuE2 LM tab's planner/composer sampler settings and CFG, whichever
 *  backend is active: training previews render with them. */
export function yue2SamplerSnapshot(): Record<string, number | string> {
  const bp = (activeBackendId() === 'yue2'
    ? useGlobalParamsStore.getState().backendParams
    : readScoped<Record<string, unknown>>('hs-backendParams', {}, 'yue2')) ?? {};
  const out: Record<string, number | string> = {};
  for (const [k, v] of Object.entries(bp)) {
    if (/^yue2(Plan|Sem|End)[A-Za-z]+$|^yue2CfgScale$/.test(k) && (typeof v === 'number' || typeof v === 'string') && v !== '') out[k] = v;
  }
  return out;
}

function readScoped<T>(base: string, fallback: T, backendId: string = activeBackendId()): T {
  const key = scopedKey(base, backendId);
  if (key !== base) {
    try {
      if (localStorage.getItem(key) === null) {
        // First visit to this backend: fork from whatever is in force rather
        // than resetting the user to defaults, and persist it so a later
        // change on the OTHER backend can't drift this one.
        const seeded = readKey(base, fallback);
        writeKey(key, seeded);
        return seeded;
      }
    } catch { /* storage blocked -- fall through to the plain read */ }
  }
  return readKey(key, fallback);
}

/** Every per-backend field, read for `backendId`. Used for the initial store
 *  hydrate and again on each backend switch. */
function hydrateBackendScoped(backendId: string = activeBackendId()): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const f of BACKEND_SCOPED_FIELDS) out[f.field] = readScoped(f.key, f.fallback, backendId);
  // Older builds saved a draft's Flash song ID alongside the engine settings.
  const params = out.backendParams as Record<string, unknown> | undefined;
  if (params && Object.hasOwn(params, 'yue2FlashCodes')) {
    delete params.yue2FlashCodes;
    writeKey(scopedKey('hs-backendParams', backendId), params);
  }
  return out;
}

// -- Store --

// eslint-disable-next-line @typescript-eslint/no-explicit-any
/**
 * Mirror the Models-tab selection to the server.
 *
 * This state lives in localStorage, which the server cannot see — and the
 * Training Studio needs it: a BULK run has no UI in the loop, and the engine
 * that knows its own loaded DiT is deliberately stopped while training runs. A
 * stale mirror is what made an overnight run train 18 datasets against the
 * stock base instead of the selected fine-tune (2026-07-31).
 *
 * Fire-and-forget on purpose: this must never block or fail a model change.
 */
function mirrorActiveModels(patch: Record<string, string>): void {
  try {
    // silent: this is a best-effort mirror with no UI of its own — failures are
    // retried on the next change and at boot, so the global toast would only
    // be noise.
    void apiClient.put('/training/active-models', patch, { silent: true })
      .catch(() => { /* offline / server down — retried on the next change and at boot */ });
  } catch { /* never let a model change throw */ }
}

export const useGlobalParamsStore = create<any>()((set, get) => ({
  // -- State (initialised from localStorage) --
  ditModel: readKey("hs-ditModel", GLOBAL_PARAM_DEFAULTS.ditModel),
  lmModel: readKey("hs-lmModel", GLOBAL_PARAM_DEFAULTS.lmModel),
  vaeModel: normalizeModelSelection('vaeModel', readKey("hs-vaeModel", GLOBAL_PARAM_DEFAULTS.vaeModel)),
  lmAdapter: readKey("hs-lmAdapter", GLOBAL_PARAM_DEFAULTS.lmAdapter),
  lmAdapterScale: readKey("hs-lmAdapterScale", GLOBAL_PARAM_DEFAULTS.lmAdapterScale),
  embeddingModel: readKey("hs-embeddingModel", GLOBAL_PARAM_DEFAULTS.embeddingModel),
  adapter: readKey("hs-adapter", GLOBAL_PARAM_DEFAULTS.adapter),
  adapterScale: readKey("hs-adapterScale", GLOBAL_PARAM_DEFAULTS.adapterScale),
  // Multi-adapter stack: a list of { path, scale } applied together, each with
  // its own scale. When non-empty it supersedes the single `adapter`. Group
  // scales, adapter mode and basin re-base apply globally to the whole stack.
  adapterStack: readKey("hs-adapterStack", GLOBAL_PARAM_DEFAULTS.adapterStack),
  // Stack scaling mode:
  //  'sum'   — each entry's `scale` is its absolute scale; the engine sums them
  //            (can deliberately over-drive: Σ scale may exceed 1).
  //  'blend' — each entry's `scale` is a relative weight; the effective scales
  //            are normalised to the budget so Σ effective = adapterStackBudget,
  //            keeping combined strength constant as adapters are added.
  adapterStackMode: readKey("hs-adapterStackMode", GLOBAL_PARAM_DEFAULTS.adapterStackMode),
  adapterStackBudget: readKey("hs-adapterStackBudget", GLOBAL_PARAM_DEFAULTS.adapterStackBudget),
  // Per-section masking (P2) tuning: alignment step fraction, and 0..1 regional
  // self-attention isolation (moderate default) to stop sections inheriting the
  // first section's voice.
  adapterSectionAlignAt: readKey("hs-adapterSectionAlignAt", GLOBAL_PARAM_DEFAULTS.adapterSectionAlignAt),
  adapterSectionIsolation: readKey("hs-adapterSectionIsolation", GLOBAL_PARAM_DEFAULTS.adapterSectionIsolation),
  adapterMode: readKey("hs-adapterMode", GLOBAL_PARAM_DEFAULTS.adapterMode),
  // Runtime adapter delta VRAM precision: 'bf16' (full), 'q8_0' (~½), 'q4_k' (~¼).
  // Lets many stacked adapters fit in VRAM; runtime mode only.
  adapterRuntimeQuant: readKey("hs-adapterRuntimeQuant", GLOBAL_PARAM_DEFAULTS.adapterRuntimeQuant),
  adapterRuntimeDora: readKey("hs-adapterRuntimeDora", GLOBAL_PARAM_DEFAULTS.adapterRuntimeDora),
  // Merge (low VRAM): re-encode merged weights to the base's native quant instead
  // of F32 promotion (~¼ the merged-DiT VRAM on a Q8 base). Merge mode only.
  adapterMergeLowVram: readKey("hs-adapterMergeLowVram", GLOBAL_PARAM_DEFAULTS.adapterMergeLowVram),
  adapterGroupScales: readKey("hs-adapterGroupScales", GLOBAL_PARAM_DEFAULTS.adapterGroupScales),
  // Basin re-base: nudge a cross-base adapter into the basin of the model it was
  // trained on. rebaseSource = DiT model name (the adapter's "home base").
  // Merge mode only. Remembered across sessions.
  rebaseSource: readKey("hs-rebaseSource", GLOBAL_PARAM_DEFAULTS.rebaseSource),
  rebaseBeta: readKey("hs-rebaseBeta", GLOBAL_PARAM_DEFAULTS.rebaseBeta),
  adapterFolder: readKey("hs-adapterFolder", GLOBAL_PARAM_DEFAULTS.adapterFolder),
  // '' = server default (hot-step-cpp/adapters/lm). Point at your archive to
  // pick planner adapters from there, like the DiT adapter folder.
  lmAdapterFolder: readKey("hs-lmAdapterFolder", GLOBAL_PARAM_DEFAULTS.lmAdapterFolder),
  advancedAdapters: readKey("hs-advancedAdapters", GLOBAL_PARAM_DEFAULTS.advancedAdapters),
  // Optional 3rd output: low-step render on the bare DiT (adapter bypassed,
  // LM adapter kept, no post-processing) for A/B-ing the DiT adapter by ear.
  noAdapterRender: readKey("hs-noAdapterRender", GLOBAL_PARAM_DEFAULTS.noAdapterRender),
  adaptersOpen: readKey("hs-adaptersOpen", GLOBAL_PARAM_DEFAULTS.adaptersOpen),
  inferenceSteps: readKey("hs-inferenceSteps", GLOBAL_PARAM_DEFAULTS.inferenceSteps),
  guidanceScale: readKey("hs-guidanceScale", GLOBAL_PARAM_DEFAULTS.guidanceScale),
  cfgIntervalStart: readKey("hs-cfgIntervalStart", GLOBAL_PARAM_DEFAULTS.cfgIntervalStart),
  cfgIntervalEnd: readKey("hs-cfgIntervalEnd", GLOBAL_PARAM_DEFAULTS.cfgIntervalEnd),
  retakeSeed: readKey("hs-retakeSeed", GLOBAL_PARAM_DEFAULTS.retakeSeed),
  retakeVariance: readKey("hs-retakeVariance", GLOBAL_PARAM_DEFAULTS.retakeVariance),
  cfgCutoffRatio: readKey("hs-cfgCutoffRatio", GLOBAL_PARAM_DEFAULTS.cfgCutoffRatio),
  lmCfgCutoffRatio: readKey("hs-lmCfgCutoffRatio", GLOBAL_PARAM_DEFAULTS.lmCfgCutoffRatio),
  cacheRatio: readKey("hs-cacheRatio", GLOBAL_PARAM_DEFAULTS.cacheRatio),
  shift: readKey("hs-shift", GLOBAL_PARAM_DEFAULTS.shift),
  // DiT self-attention reach override. PARKED — the UI control is removed and
  // this is pinned to -1 (= the model's own 128). Deliberately NOT read from
  // localStorage: anyone who moved the slider while it was exposed still has a
  // value stored, and reading it back would keep silently applying an override
  // with no UI left to show or undo it. See docs/plans/attention-drift/.
  ditSlidingWindow: -1,
  // Solver / scheduler / guidance -- PER BACKEND, so does the spread below
  // cover `inferMethod`, `scheduler`, `guidanceMode`, `pluginParams` and
  // `backendParams` in one line. Declared in BACKEND_SCOPED_FIELDS above;
  // re-read on every backend switch by the subscription at the bottom of this
  // file. Changing a solver in MiniMax-Music3 mode must not touch ACE-Step's.
  ...hydrateBackendScoped(),
  flashCodesActive: false,
  seed: normalizeSeed(readKey<Seed>("hs-seed", GLOBAL_PARAM_DEFAULTS.seed)),
  randomSeed: readKey("hs-randomSeed", GLOBAL_PARAM_DEFAULTS.randomSeed),
  // `backendParams` -- backend-declared knobs (capabilities().extensions),
  // keyed by the schema's `key`. One persisted bag rather than a named field
  // per knob: the whole point of the extension mechanism is that a backend can
  // add a control WITHOUT a matching edit here. Spread into the request payload
  // below. Hydrated by the ...hydrateBackendScoped() spread above (per backend).
  // LM Seed — independent of the DiT/generation seed above, unless tied
  // via lmSeedFollowsDit (default true = original tied behavior).
  lmSeed: readKey("hs-lmSeed", GLOBAL_PARAM_DEFAULTS.lmSeed),
  lmSeedFollowsDit: readKey("hs-lmSeedFollowsDit", GLOBAL_PARAM_DEFAULTS.lmSeedFollowsDit),
  batchSize: readKey("hs-batchSize", GLOBAL_PARAM_DEFAULTS.batchSize),
  storkSubsteps: readKey("hs-storkSubsteps", GLOBAL_PARAM_DEFAULTS.storkSubsteps),
  beatStability: readKey("hs-beatStability", GLOBAL_PARAM_DEFAULTS.beatStability),
  frequencyDamping: readKey("hs-frequencyDamping", GLOBAL_PARAM_DEFAULTS.frequencyDamping),
  temporalSmoothing: readKey("hs-temporalSmoothing", GLOBAL_PARAM_DEFAULTS.temporalSmoothing),
  apgMomentum: readKey("hs-apgMomentum", GLOBAL_PARAM_DEFAULTS.apgMomentum),
  apgNormThreshold: readKey("hs-apgNormThreshold", GLOBAL_PARAM_DEFAULTS.apgNormThreshold),
  dcwEnabled: readKey("hs-dcwEnabled", GLOBAL_PARAM_DEFAULTS.dcwEnabled),
  dcwMode: readKey("hs-dcwMode", GLOBAL_PARAM_DEFAULTS.dcwMode),
  dcwLowScaler: readKey("hs-dcwLowScaler", readKey("hs-dcwScaler", GLOBAL_PARAM_DEFAULTS.dcwLowScaler)),
  dcwHighScaler: readKey("hs-dcwHighScaler", GLOBAL_PARAM_DEFAULTS.dcwHighScaler),
  latentShift: readKey("hs-latentShift", GLOBAL_PARAM_DEFAULTS.latentShift),
  latentRescale: readKey("hs-latentRescale", GLOBAL_PARAM_DEFAULTS.latentRescale),
  customTimesteps: readKey("hs-customTimesteps", GLOBAL_PARAM_DEFAULTS.customTimesteps),
  denoiseStrength: readKey("hs-denoiseStrength", GLOBAL_PARAM_DEFAULTS.denoiseStrength),
  denoiseSmoothing: readKey("hs-denoiseSmoothing", GLOBAL_PARAM_DEFAULTS.denoiseSmoothing),
  denoiseMix: readKey("hs-denoiseMix", GLOBAL_PARAM_DEFAULTS.denoiseMix),
  lssStrength: readKey("hs-lssStrength", GLOBAL_PARAM_DEFAULTS.lssStrength),
  lssVarThresh: readKey("hs-lssVarThresh", GLOBAL_PARAM_DEFAULTS.lssVarThresh),
  lssDcRemove: readKey("hs-lssDcRemove", GLOBAL_PARAM_DEFAULTS.lssDcRemove),
  autoTrimEnabled: readKey("hs-autoTrimEnabled", GLOBAL_PARAM_DEFAULTS.autoTrimEnabled),
  durationBuffer: readKey("hs-durationBuffer", GLOBAL_PARAM_DEFAULTS.durationBuffer),
  autoTrimFadeMs: readKey("hs-autoTrimFadeMs", GLOBAL_PARAM_DEFAULTS.autoTrimFadeMs),
  skipLm: readKey("hs-skipLm", GLOBAL_PARAM_DEFAULTS.skipLm),
  skipLrc: readKey("hs-skipLrc", GLOBAL_PARAM_DEFAULTS.skipLrc),
  useCotCaption: readKey("hs-useCotCaption", GLOBAL_PARAM_DEFAULTS.useCotCaption),
  lmTemperature: readKey("hs-lmTemperature", GLOBAL_PARAM_DEFAULTS.lmTemperature),
  lmCfgScale: readKey("hs-lmCfgScale", GLOBAL_PARAM_DEFAULTS.lmCfgScale),
  lmTopK: readKey("hs-lmTopK", GLOBAL_PARAM_DEFAULTS.lmTopK),
  lmTopP: readKey("hs-lmTopP", GLOBAL_PARAM_DEFAULTS.lmTopP),
  lmRepPenalty: readKey("hs-lmRepPenalty", GLOBAL_PARAM_DEFAULTS.lmRepPenalty),
  lmMinP: readKey("hs-lmMinP", GLOBAL_PARAM_DEFAULTS.lmMinP),
  lmCfgMinP: readKey("hs-lmCfgMinP", GLOBAL_PARAM_DEFAULTS.lmCfgMinP),
  lmCfgLogprob: readKey("hs-lmCfgLogprob", GLOBAL_PARAM_DEFAULTS.lmCfgLogprob),
  lmCfgRescale: readKey("hs-lmCfgRescale", GLOBAL_PARAM_DEFAULTS.lmCfgRescale),
  lmRepWindow: readKey("hs-lmRepWindow", GLOBAL_PARAM_DEFAULTS.lmRepWindow),
  lmRepMode: readKey<LmRepMode>("hs-lmRepMode", GLOBAL_PARAM_DEFAULTS.lmRepMode),
  lmDryBase: readKey("hs-lmDryBase", GLOBAL_PARAM_DEFAULTS.lmDryBase),
  lmDryMinLen: readKey("hs-lmDryMinLen", GLOBAL_PARAM_DEFAULTS.lmDryMinLen),
  lmNegativePrompt: readKey("hs-lmNegativePrompt", GLOBAL_PARAM_DEFAULTS.lmNegativePrompt),
  lmCodesStrength: readKey("hs-lmCodesStrength", GLOBAL_PARAM_DEFAULTS.lmCodesStrength),
  // LM codes window mode: 'ratio' scales by fraction of the step budget
  // (lmCodesStrength), 'steps' pins an absolute step count (lmCodesSteps).
  // Both collapse to audio_cover_strength at request build — no engine field.
  lmCodesMode: readKey("hs-lmCodesMode", GLOBAL_PARAM_DEFAULTS.lmCodesMode),
  lmCodesSteps: readKey("hs-lmCodesSteps", GLOBAL_PARAM_DEFAULTS.lmCodesSteps),
  postProcessingEnabled: readKey("hs-postProcessingEnabled", GLOBAL_PARAM_DEFAULTS.postProcessingEnabled),
  hissyEnabled: readKey("hs-hissyEnabled", GLOBAL_PARAM_DEFAULTS.hissyEnabled),
  hissyStrength: readKey("hs-hissyStrength", GLOBAL_PARAM_DEFAULTS.hissyStrength),
  spectralLifterEnabled: readKey("hs-spectralLifterEnabled", GLOBAL_PARAM_DEFAULTS.spectralLifterEnabled),
  slDenoiseStrength: readKey("hs-slDenoiseStrength", GLOBAL_PARAM_DEFAULTS.slDenoiseStrength),
  slNoiseFloor: readKey("hs-slNoiseFloor", GLOBAL_PARAM_DEFAULTS.slNoiseFloor),
  slHfMix: readKey("hs-slHfMix", GLOBAL_PARAM_DEFAULTS.slHfMix),
  slTransientBoost: readKey("hs-slTransientBoost", GLOBAL_PARAM_DEFAULTS.slTransientBoost),
  slShimmerReduction: readKey("hs-slShimmerReduction", GLOBAL_PARAM_DEFAULTS.slShimmerReduction),
  masteringEnabled: readKey("hs-masteringEnabled", GLOBAL_PARAM_DEFAULTS.masteringEnabled),
  masteringReference: readKey("hs-masteringReference", GLOBAL_PARAM_DEFAULTS.masteringReference),
  timbreReference: readKey("hs-timbreReference", GLOBAL_PARAM_DEFAULTS.timbreReference),
  timbreAudioPath: readKey("hs-timbreAudioPath", GLOBAL_PARAM_DEFAULTS.timbreAudioPath),
  timbreReferenceStrength: readKey("hs-timbreReferenceStrength", GLOBAL_PARAM_DEFAULTS.timbreReferenceStrength),
  vocalNaturalizerEnabled: readKey("hs-vocalNaturalizerEnabled", GLOBAL_PARAM_DEFAULTS.vocalNaturalizerEnabled),
  gainOffsetDb: readKey("hs-gainOffsetDb", GLOBAL_PARAM_DEFAULTS.gainOffsetDb),
  naturalizeAmount: readKey("hs-naturalizeAmount", GLOBAL_PARAM_DEFAULTS.naturalizeAmount),
  natVibratoRate: readKey("hs-natVibratoRate", GLOBAL_PARAM_DEFAULTS.natVibratoRate),
  natVibratoDepth: readKey("hs-natVibratoDepth", GLOBAL_PARAM_DEFAULTS.natVibratoDepth),
  natFormantStrength: readKey("hs-natFormantStrength", GLOBAL_PARAM_DEFAULTS.natFormantStrength),
  natMetallicReduction: readKey("hs-natMetallicReduction", GLOBAL_PARAM_DEFAULTS.natMetallicReduction),
  natQuantizationMask: readKey("hs-natQuantizationMask", GLOBAL_PARAM_DEFAULTS.natQuantizationMask),
  natTransitionSmooth: readKey("hs-natTransitionSmooth", GLOBAL_PARAM_DEFAULTS.natTransitionSmooth),
  ppVaeReencode: readKey("hs-ppVaeReencode", GLOBAL_PARAM_DEFAULTS.ppVaeReencode),
  ppVaeBlend: readKey("hs-ppVaeBlend", GLOBAL_PARAM_DEFAULTS.ppVaeBlend),
  ...normalizeMm3RefinerSettings({
    mm3RefinerEnabled: readKey('hs-mm3RefinerEnabled', GLOBAL_PARAM_DEFAULTS.mm3RefinerEnabled),
    mm3RefinerSteps: readKey('hs-mm3RefinerSteps', GLOBAL_PARAM_DEFAULTS.mm3RefinerSteps),
    mm3RefinerWindowSeconds: readKey('hs-mm3RefinerWindowSeconds', GLOBAL_PARAM_DEFAULTS.mm3RefinerWindowSeconds),
    mm3RefinerOverlapSeconds: readKey('hs-mm3RefinerOverlapSeconds', GLOBAL_PARAM_DEFAULTS.mm3RefinerOverlapSeconds),
    mm3RefinerMix: readKey('hs-mm3RefinerMix', GLOBAL_PARAM_DEFAULTS.mm3RefinerMix),
  }),
  stableStepOn: readKey("hs-stableStepOn", GLOBAL_PARAM_DEFAULTS.stableStepOn),
  stableStepStrength: readKey("hs-stableStepStrength", GLOBAL_PARAM_DEFAULTS.stableStepStrength),
  // Engine backend for the SA3 refine: 'auto' or 'gguf', both using GGML.
  // Old saved values normalize to auto, matching the server.
  stableStepBackend: normalizeModelSelection('stableStepBackend', readKey("hs-stableStepBackend", GLOBAL_PARAM_DEFAULTS.stableStepBackend)),
  // StableStep DoRA adapters: [{name, scale, enabled}] — persisted selection
  stableStepAdapters: readKey("hs-stableStepAdapters", GLOBAL_PARAM_DEFAULTS.stableStepAdapters),
  sa3Adapters: primarySa3Selection(readKey<Sa3AdapterSelection[]>("hs-sa3Adapters", [])),
  // Preserve source dynamics: envelope-match refined audio to the source
  stableStepPreserveDynamics: readKey("hs-stableStepPreserveDynamics", GLOBAL_PARAM_DEFAULTS.stableStepPreserveDynamics),
  // PP-VAE re-encode of the vocal stem — OFF by default: the round trip is
  // lossy above ~4 kHz (see stableStepVocalPpVae in postProcessing.ts)
  stableStepVocalPpVae: readKey("hs-stableStepVocalPpVae", GLOBAL_PARAM_DEFAULTS.stableStepVocalPpVae),
  // Taste trim on the recombined vocal. 0 keeps the source mix's own
  // vocal-to-bed ratio, which the server re-establishes after the refine.
  stableStepVocalTrimDb: readKey("hs-stableStepVocalTrimDb", GLOBAL_PARAM_DEFAULTS.stableStepVocalTrimDb),
  // Source blending: 'off' | 'crossover' (source lows + refined highs) | 'mix'
  stableStepBlendMode: readKey("hs-stableStepBlendMode", GLOBAL_PARAM_DEFAULTS.stableStepBlendMode),
  stableStepCrossoverHz: readKey("hs-stableStepCrossoverHz", GLOBAL_PARAM_DEFAULTS.stableStepCrossoverHz),
  stableStepCrossoverWidthHz: readKey("hs-stableStepCrossoverWidthHz", GLOBAL_PARAM_DEFAULTS.stableStepCrossoverWidthHz),
  stableStepMix: readKey("hs-stableStepMix", GLOBAL_PARAM_DEFAULTS.stableStepMix),
  // SA3 refine seed: follows the generation seed by default (LM-seed pattern)
  stableStepSeed: readKey("hs-stableStepSeed", GLOBAL_PARAM_DEFAULTS.stableStepSeed),
  stableStepSeedFollowsDit: readKey("hs-stableStepSeedFollowsDit", GLOBAL_PARAM_DEFAULTS.stableStepSeedFollowsDit),
  // SA3 sampler: steps + Lua solver/scheduler/guidance routing. Deliberately
  // SEPARATE fields from the generation-side inferMethod/scheduler/guidanceMode
  // — StableStep is a post-processing refine, and tying its sampler to the DiT's
  // would mean changing one silently changes the other.
  stableStepSteps: readKey("hs-stableStepSteps", GLOBAL_PARAM_DEFAULTS.stableStepSteps),
  stableStepSolver: readKey("hs-stableStepSolver", GLOBAL_PARAM_DEFAULTS.stableStepSolver),
  stableStepScheduler: readKey("hs-stableStepScheduler", GLOBAL_PARAM_DEFAULTS.stableStepScheduler),
  stableStepGuidanceMode: readKey("hs-stableStepGuidanceMode", GLOBAL_PARAM_DEFAULTS.stableStepGuidanceMode),
  stableStepGuidanceScale: readKey("hs-stableStepGuidanceScale", GLOBAL_PARAM_DEFAULTS.stableStepGuidanceScale),
  coverArtEnabled: readKey("hs-coverArtEnabled", GLOBAL_PARAM_DEFAULTS.coverArtEnabled),
  coverArtSubject: readKey("hs-coverArtSubject", GLOBAL_PARAM_DEFAULTS.coverArtSubject),
  qualityEvalEnabled: readKey("hs-qualityEvalEnabled", GLOBAL_PARAM_DEFAULTS.qualityEvalEnabled),
  qualityEvalTarget: readKey("hs-qualityEvalTarget", GLOBAL_PARAM_DEFAULTS.qualityEvalTarget),

  // Dynamic Lua plugin params -- `pluginParams`, hydrated per backend by the
  // ...hydrateBackendScoped() spread above (BACKEND_SCOPED_FIELDS).

  // Whisper Lyrics Transcription
  whisperLyricsEnabled: readKey("hs-whisperLyricsEnabled", GLOBAL_PARAM_DEFAULTS.whisperLyricsEnabled),
  whisperModel: readKey("hs-whisperModel", GLOBAL_PARAM_DEFAULTS.whisperModel),
  whisperLanguage: readKey("hs-whisperLang", GLOBAL_PARAM_DEFAULTS.whisperLanguage),
  whisperBeamSize: readKey("hs-whisperBeam", GLOBAL_PARAM_DEFAULTS.whisperBeamSize),
  whisperIsolateVocals: readKey("hs-whisperIsolate", GLOBAL_PARAM_DEFAULTS.whisperIsolateVocals),

  // YuE2 forced alignment (capabilities.features.forcedAlignment). Off by
  // default: it is a second model (1.26 GB) and a second forward over the
  // whole track, which nobody should pay for without asking.
  yue2AlignLyrics: readKey("hs-yue2AlignLyrics", GLOBAL_PARAM_DEFAULTS.yue2AlignLyrics),

  // Postprocess plugin (replaces built-in VAE tiled decoder)
  postprocessEnabled: readKey('hs-postprocessEnabled', GLOBAL_PARAM_DEFAULTS.postprocessEnabled),
  postprocessPlugin: readKey('hs-postprocessPlugin', GLOBAL_PARAM_DEFAULTS.postprocessPlugin),

  // Final Normalizer (LUFS) — runs last, after the VST chain and mastering
  lufsEnabled: readKey('hs-lufsEnabled', GLOBAL_PARAM_DEFAULTS.lufsEnabled),
  lufsPreset: readKey('hs-lufsPreset', GLOBAL_PARAM_DEFAULTS.lufsPreset),
  lufsTarget: readKey('hs-lufsTarget', GLOBAL_PARAM_DEFAULTS.lufsTarget),
  lufsCeilingDb: readKey('hs-lufsCeilingDb', GLOBAL_PARAM_DEFAULTS.lufsCeilingDb),

  // -- Actions --
  setDitModel: (v: any) => { set({ ditModel: v }); writeKey("hs-ditModel", v); mirrorActiveModels({ ditModel: v }); },
  setLmModel: (v: any) => { set({ lmModel: v }); writeKey("hs-lmModel", v); mirrorActiveModels({ lmModel: v }); },
  setLmAdapter: (v: any) => { set({ lmAdapter: v }); writeKey("hs-lmAdapter", v); },
  setLmAdapterScale: (v: any) => { set({ lmAdapterScale: v }); writeKey("hs-lmAdapterScale", v); },
  setVaeModel: (v: any) => {
    const model = normalizeModelSelection('vaeModel', v);
    set({ vaeModel: model });
    writeKey("hs-vaeModel", model);
  },
  setEmbeddingModel: (v: any) => { set({ embeddingModel: v }); writeKey("hs-embeddingModel", v); },
  setAdapter: (v: any) => { set({ adapter: v }); writeKey("hs-adapter", v); },
  setAdapterScale: (v: any) => { set({ adapterScale: v }); writeKey("hs-adapterScale", v); },
  setAdapterStack: (v: any) => { set({ adapterStack: v }); writeKey("hs-adapterStack", v); },
  // Add/remove an adapter path from the stack (idempotent toggle).
  toggleAdapterInStack: (path: string, scale = 1.0) => {
    const cur: { path: string; scale: number }[] = get().adapterStack || [];
    const exists = cur.some(a => a.path === path);
    const next = exists ? cur.filter(a => a.path !== path) : [...cur, { path, scale }];
    set({ adapterStack: next }); writeKey("hs-adapterStack", next);
  },
  // Set the per-adapter scale (sum mode) or relative weight (blend mode) for one entry.
  setAdapterStackScale: (path: string, scale: number) => {
    const cur: { path: string; scale: number }[] = get().adapterStack || [];
    const next = cur.map(a => (a.path === path ? { ...a, scale } : a));
    set({ adapterStack: next }); writeKey("hs-adapterStack", next);
  },
  // Set one entry's active-timestep window (timestep-dependent adapters).
  // Axis is remaining-steps fraction: 1 = first step (noise), 0 = last step
  // (clean). Evaluated per STEP by the engine (gain_domain 'steps'), so 50%
  // means half the steps even on shift-skewed schedules.
  // Full range [0,1] means "always on" and is stripped to keep entries clean.
  setAdapterStackWindow: (path: string, stepStart: number, stepEnd: number) => {
    const cur: { path: string; scale: number; stepStart?: number; stepEnd?: number }[] = get().adapterStack || [];
    const full = stepStart <= 0 && stepEnd >= 1;
    const next = cur.map(a => {
      if (a.path !== path) return a;
      if (full) { const { stepStart: _s, stepEnd: _e, ...rest } = a; return rest; }
      return { ...a, stepStart, stepEnd };
    });
    set({ adapterStack: next }); writeKey("hs-adapterStack", next);
  },
  setAdapterStackMode: (v: any) => { set({ adapterStackMode: v }); writeKey("hs-adapterStackMode", v); },
  setAdapterStackBudget: (v: any) => { set({ adapterStackBudget: v }); writeKey("hs-adapterStackBudget", v); },
  setAdapterSectionAlignAt: (v: any) => { set({ adapterSectionAlignAt: v }); writeKey("hs-adapterSectionAlignAt", v); },
  setAdapterSectionIsolation: (v: any) => { set({ adapterSectionIsolation: v }); writeKey("hs-adapterSectionIsolation", v); },
  setAdapterMode: (v: any) => { set({ adapterMode: v }); writeKey("hs-adapterMode", v); },
  setAdapterRuntimeQuant: (v: any) => { set({ adapterRuntimeQuant: v }); writeKey("hs-adapterRuntimeQuant", v); },
  setAdapterRuntimeDora: (v: boolean) => { set({ adapterRuntimeDora: v }); writeKey("hs-adapterRuntimeDora", v); },
  setAdapterMergeLowVram: (v: any) => { set({ adapterMergeLowVram: v }); writeKey("hs-adapterMergeLowVram", v); },
  setAdapterGroupScales: (v: any) => { set({ adapterGroupScales: v }); writeKey("hs-adapterGroupScales", v); },
  setRebaseSource: (v: any) => { set({ rebaseSource: v }); writeKey("hs-rebaseSource", v); },
  setRebaseBeta: (v: any) => { set({ rebaseBeta: v }); writeKey("hs-rebaseBeta", v); },
  setAdapterFolder: (v: any) => { set({ adapterFolder: v }); writeKey("hs-adapterFolder", v); },
  setLmAdapterFolder: (v: any) => { set({ lmAdapterFolder: v }); writeKey("hs-lmAdapterFolder", v); },
  setAdvancedAdapters: (v: any) => { set({ advancedAdapters: v }); writeKey("hs-advancedAdapters", v); },
  setNoAdapterRender: (v: any) => { set({ noAdapterRender: v }); writeKey("hs-noAdapterRender", v); },
  setAdaptersOpen: (v: any) => { set({ adaptersOpen: v }); writeKey("hs-adaptersOpen", v); },
  setInferenceSteps: (v: any) => { set({ inferenceSteps: v }); writeKey("hs-inferenceSteps", v); },
  setGuidanceScale: (v: any) => { set({ guidanceScale: v }); writeKey("hs-guidanceScale", v); },
  setCfgIntervalStart: (v: number) => { set({ cfgIntervalStart: v }); writeKey("hs-cfgIntervalStart", v); },
  setCfgIntervalEnd: (v: number) => { set({ cfgIntervalEnd: v }); writeKey("hs-cfgIntervalEnd", v); },
  setRetakeSeed: (v: number) => { set({ retakeSeed: v }); writeKey("hs-retakeSeed", v); },
  setRetakeVariance: (v: number) => { set({ retakeVariance: v }); writeKey("hs-retakeVariance", v); },
  setCfgCutoffRatio: (v: any) => { set({ cfgCutoffRatio: v }); writeKey("hs-cfgCutoffRatio", v); },
  setLmCfgCutoffRatio: (v: any) => { set({ lmCfgCutoffRatio: v }); writeKey("hs-lmCfgCutoffRatio", v); },
  setCacheRatio: (v: any) => { set({ cacheRatio: v }); writeKey("hs-cacheRatio", v); },
  setShift: (v: any) => { set({ shift: v }); writeKey("hs-shift", v); },
  setDitSlidingWindow: (v: any) => { set({ ditSlidingWindow: v }); writeKey("hs-ditSlidingWindow", v); },
  // scopedKey(): these three land in the ACTIVE backend's slot, not a shared one.
  setInferMethod: (v: any) => { set({ inferMethod: v }); writeKey(scopedKey("hs-inferMethod"), v); },
  setScheduler: (v: any) => { set({ scheduler: v }); writeKey(scopedKey("hs-scheduler"), v); },
  setGuidanceMode: (v: any) => { set({ guidanceMode: v }); writeKey(scopedKey("hs-guidanceMode"), v); },
  setSeed: (v: any) => { const seed = normalizeSeed(v); set({ seed }); writeKey("hs-seed", seed); },
  setBackendParam: (key: string, v: any) => {
    const next = { ...(get().backendParams || {}), [key]: v };
    set({ backendParams: next });
    writeKey(scopedKey("hs-backendParams"), next);
  },
  setRandomSeed: (v: any) => {
    set({ randomSeed: v }); writeKey("hs-randomSeed", v);
    // When disabling random, snap seed away from -1 (the random sentinel)
    if (!v && get().seed === -1) {
      set({ seed: 42 }); writeKey("hs-seed", 42);
    }
  },
  setLmSeed: (v: any) => { set({ lmSeed: v }); writeKey("hs-lmSeed", v); },
  setLmSeedFollowsDit: (v: any) => { set({ lmSeedFollowsDit: v }); writeKey("hs-lmSeedFollowsDit", v); },
  setBatchSize: (v: any) => { set({ batchSize: v }); writeKey("hs-batchSize", v); },
  setStorkSubsteps: (v: any) => { set({ storkSubsteps: v }); writeKey("hs-storkSubsteps", v); },
  setBeatStability: (v: any) => { set({ beatStability: v }); writeKey("hs-beatStability", v); },
  setFrequencyDamping: (v: any) => { set({ frequencyDamping: v }); writeKey("hs-frequencyDamping", v); },
  setTemporalSmoothing: (v: any) => { set({ temporalSmoothing: v }); writeKey("hs-temporalSmoothing", v); },
  setApgMomentum: (v: any) => { set({ apgMomentum: v }); writeKey("hs-apgMomentum", v); },
  setApgNormThreshold: (v: any) => { set({ apgNormThreshold: v }); writeKey("hs-apgNormThreshold", v); },
  setDcwEnabled: (v: any) => { set({ dcwEnabled: v }); writeKey("hs-dcwEnabled", v); },
  setDcwMode: (v: any) => { set({ dcwMode: v }); writeKey("hs-dcwMode", v); },
  setDcwLowScaler: (v: any) => { set({ dcwLowScaler: v }); writeKey("hs-dcwLowScaler", v); },
  setDcwHighScaler: (v: any) => { set({ dcwHighScaler: v }); writeKey("hs-dcwHighScaler", v); },
  setLatentShift: (v: any) => { set({ latentShift: v }); writeKey("hs-latentShift", v); },
  setLatentRescale: (v: any) => { set({ latentRescale: v }); writeKey("hs-latentRescale", v); },
  setCustomTimesteps: (v: any) => { set({ customTimesteps: v }); writeKey("hs-customTimesteps", v); },
  setDenoiseStrength: (v: any) => { set({ denoiseStrength: v }); writeKey("hs-denoiseStrength", v); },
  setDenoiseSmoothing: (v: any) => { set({ denoiseSmoothing: v }); writeKey("hs-denoiseSmoothing", v); },
  setDenoiseMix: (v: any) => { set({ denoiseMix: v }); writeKey("hs-denoiseMix", v); },
  setLssStrength: (v: any) => { set({ lssStrength: v }); writeKey("hs-lssStrength", v); },
  setLssVarThresh: (v: any) => { set({ lssVarThresh: v }); writeKey("hs-lssVarThresh", v); },
  setLssDcRemove: (v: any) => { set({ lssDcRemove: v }); writeKey("hs-lssDcRemove", v); },
  setAutoTrimEnabled: (v: any) => { set({ autoTrimEnabled: v }); writeKey("hs-autoTrimEnabled", v); },
  setDurationBuffer: (v: any) => { set({ durationBuffer: v }); writeKey("hs-durationBuffer", v); },
  setAutoTrimFadeMs: (v: any) => { set({ autoTrimFadeMs: v }); writeKey("hs-autoTrimFadeMs", v); },
  setSkipLm: (v: any) => { set({ skipLm: v }); writeKey("hs-skipLm", v); },
  setSkipLrc: (v: any) => { set({ skipLrc: v }); writeKey("hs-skipLrc", v); },
  setUseCotCaption: (v: any) => { set({ useCotCaption: v }); writeKey("hs-useCotCaption", v); },
  setLmTemperature: (v: any) => { set({ lmTemperature: v }); writeKey("hs-lmTemperature", v); },
  setLmCfgScale: (v: any) => { set({ lmCfgScale: v }); writeKey("hs-lmCfgScale", v); },
  setLmTopK: (v: any) => { set({ lmTopK: v }); writeKey("hs-lmTopK", v); },
  setLmTopP: (v: any) => { set({ lmTopP: v }); writeKey("hs-lmTopP", v); },
  setLmRepPenalty: (v: any) => { set({ lmRepPenalty: v }); writeKey("hs-lmRepPenalty", v); },
  setLmMinP: (v: any) => { set({ lmMinP: v }); writeKey("hs-lmMinP", v); },
  setLmCfgMinP: (v: any) => { set({ lmCfgMinP: v }); writeKey("hs-lmCfgMinP", v); },
  setLmCfgLogprob: (v: any) => { set({ lmCfgLogprob: v }); writeKey("hs-lmCfgLogprob", v); },
  setLmCfgRescale: (v: any) => { set({ lmCfgRescale: v }); writeKey("hs-lmCfgRescale", v); },
  setLmRepMode: (v: any) => { set({ lmRepMode: v }); writeKey("hs-lmRepMode", v); },
  setLmDryBase: (v: any) => { set({ lmDryBase: v }); writeKey("hs-lmDryBase", v); },
  setLmDryMinLen: (v: any) => { set({ lmDryMinLen: v }); writeKey("hs-lmDryMinLen", v); },
  setLmRepWindow: (v: any) => { set({ lmRepWindow: v }); writeKey("hs-lmRepWindow", v); },
  setLmNegativePrompt: (v: any) => { set({ lmNegativePrompt: v }); writeKey("hs-lmNegativePrompt", v); },
  setLmCodesStrength: (v: any) => { set({ lmCodesStrength: v }); writeKey("hs-lmCodesStrength", v); },
  setLmCodesMode: (v: any) => { set({ lmCodesMode: v }); writeKey("hs-lmCodesMode", v); },
  setLmCodesSteps: (v: any) => { set({ lmCodesSteps: v }); writeKey("hs-lmCodesSteps", v); },
  setPostProcessingEnabled: (v: any) => { set({ postProcessingEnabled: v }); writeKey("hs-postProcessingEnabled", v); },
  setHissyEnabled: (v: any) => { set({ hissyEnabled: v }); writeKey("hs-hissyEnabled", v); },
  setHissyStrength: (v: any) => { set({ hissyStrength: v }); writeKey("hs-hissyStrength", v); },
  setSpectralLifterEnabled: (v: any) => { set({ spectralLifterEnabled: v }); writeKey("hs-spectralLifterEnabled", v); },
  setSlDenoiseStrength: (v: any) => { set({ slDenoiseStrength: v }); writeKey("hs-slDenoiseStrength", v); },
  setSlNoiseFloor: (v: any) => { set({ slNoiseFloor: v }); writeKey("hs-slNoiseFloor", v); },
  setSlHfMix: (v: any) => { set({ slHfMix: v }); writeKey("hs-slHfMix", v); },
  setSlTransientBoost: (v: any) => { set({ slTransientBoost: v }); writeKey("hs-slTransientBoost", v); },
  setSlShimmerReduction: (v: any) => { set({ slShimmerReduction: v }); writeKey("hs-slShimmerReduction", v); },
  setMasteringEnabled: (v: any) => { set({ masteringEnabled: v }); writeKey("hs-masteringEnabled", v); },
  setMasteringReference: (v: any) => { set({ masteringReference: v }); writeKey("hs-masteringReference", v); },
  setTimbreReference: (v: any) => { set({ timbreReference: v }); writeKey("hs-timbreReference", v); },
  setTimbreAudioPath: (v: any) => { set({ timbreAudioPath: v }); writeKey("hs-timbreAudioPath", v); },
  setTimbreReferenceStrength: (v: any) => { set({ timbreReferenceStrength: v }); writeKey("hs-timbreReferenceStrength", v); },
  setVocalNaturalizerEnabled: (v: any) => { set({ vocalNaturalizerEnabled: v }); writeKey("hs-vocalNaturalizerEnabled", v); },
  setGainOffsetDb: (v: any) => { set({ gainOffsetDb: v }); writeKey("hs-gainOffsetDb", v); },
  setNaturalizeAmount: (v: any) => { set({ naturalizeAmount: v }); writeKey("hs-naturalizeAmount", v); },
  setNatVibratoRate: (v: any) => { set({ natVibratoRate: v }); writeKey("hs-natVibratoRate", v); },
  setNatVibratoDepth: (v: any) => { set({ natVibratoDepth: v }); writeKey("hs-natVibratoDepth", v); },
  setNatFormantStrength: (v: any) => { set({ natFormantStrength: v }); writeKey("hs-natFormantStrength", v); },
  setNatMetallicReduction: (v: any) => { set({ natMetallicReduction: v }); writeKey("hs-natMetallicReduction", v); },
  setNatQuantizationMask: (v: any) => { set({ natQuantizationMask: v }); writeKey("hs-natQuantizationMask", v); },
  setNatTransitionSmooth: (v: any) => { set({ natTransitionSmooth: v }); writeKey("hs-natTransitionSmooth", v); },
  setPpVaeReencode: (v: any) => { set({ ppVaeReencode: v }); writeKey("hs-ppVaeReencode", v); },
  setPpVaeBlend: (v: any) => { set({ ppVaeBlend: v }); writeKey("hs-ppVaeBlend", v); },
  setMm3RefinerSettings: (patch: Mm3RefinerSettings) => {
    const next = normalizeMm3RefinerSettings({ ...get(), ...patch });
    set(next);
    for (const [key, value] of Object.entries(next)) writeKey(`hs-${key}`, value);
  },
  setMm3RefinerEnabled: (v: boolean) => get().setMm3RefinerSettings({ mm3RefinerEnabled: v }),
  setMm3RefinerSteps: (v: number) => get().setMm3RefinerSettings({ mm3RefinerSteps: v }),
  setMm3RefinerWindowSeconds: (v: number) => get().setMm3RefinerSettings({ mm3RefinerWindowSeconds: v }),
  setMm3RefinerOverlapSeconds: (v: number) => get().setMm3RefinerSettings({ mm3RefinerOverlapSeconds: v }),
  setMm3RefinerMix: (v: number) => get().setMm3RefinerSettings({ mm3RefinerMix: v }),
  setStableStepOn: (v: any) => { set({ stableStepOn: v }); writeKey("hs-stableStepOn", v); },
  setStableStepStrength: (v: any) => { set({ stableStepStrength: v }); writeKey("hs-stableStepStrength", v); },
  setStableStepBackend: (v: any) => { const backend = normalizeModelSelection('stableStepBackend', v); set({ stableStepBackend: backend }); writeKey("hs-stableStepBackend", backend); },
  setStableStepAdapters: (v: Sa3AdapterSelection[]) => { set({ stableStepAdapters: v }); writeKey("hs-stableStepAdapters", v); },
  setSa3Adapters: (v: Sa3AdapterSelection[]) => {
    const sa3Adapters = primarySa3Selection(v);
    set({ sa3Adapters });
    writeKey("hs-sa3Adapters", sa3Adapters);
  },
  setStableStepPreserveDynamics: (v: any) => { set({ stableStepPreserveDynamics: v }); writeKey("hs-stableStepPreserveDynamics", v); },
  setStableStepVocalPpVae: (v: any) => { set({ stableStepVocalPpVae: v }); writeKey("hs-stableStepVocalPpVae", v); },
  setStableStepVocalTrimDb: (v: any) => { set({ stableStepVocalTrimDb: v }); writeKey("hs-stableStepVocalTrimDb", v); },
  setStableStepBlendMode: (v: any) => { set({ stableStepBlendMode: v }); writeKey("hs-stableStepBlendMode", v); },
  setStableStepCrossoverHz: (v: any) => { set({ stableStepCrossoverHz: v }); writeKey("hs-stableStepCrossoverHz", v); },
  setStableStepCrossoverWidthHz: (v: any) => { set({ stableStepCrossoverWidthHz: v }); writeKey("hs-stableStepCrossoverWidthHz", v); },
  setStableStepMix: (v: any) => { set({ stableStepMix: v }); writeKey("hs-stableStepMix", v); },
  setStableStepSeed: (v: any) => { set({ stableStepSeed: v }); writeKey("hs-stableStepSeed", v); },
  setStableStepSeedFollowsDit: (v: any) => { set({ stableStepSeedFollowsDit: v }); writeKey("hs-stableStepSeedFollowsDit", v); },
  setStableStepSteps: (v: any) => { set({ stableStepSteps: v }); writeKey("hs-stableStepSteps", v); },
  setStableStepSolver: (v: any) => { set({ stableStepSolver: v }); writeKey("hs-stableStepSolver", v); },
  setStableStepScheduler: (v: any) => { set({ stableStepScheduler: v }); writeKey("hs-stableStepScheduler", v); },
  setStableStepGuidanceMode: (v: any) => { set({ stableStepGuidanceMode: v }); writeKey("hs-stableStepGuidanceMode", v); },
  setStableStepGuidanceScale: (v: any) => { set({ stableStepGuidanceScale: v }); writeKey("hs-stableStepGuidanceScale", v); },
  setCoverArtEnabled: (v: any) => { set({ coverArtEnabled: v }); writeKey("hs-coverArtEnabled", v); },
  setCoverArtSubject: (v: any) => { set({ coverArtSubject: v }); writeKey("hs-coverArtSubject", v); },
  setQualityEvalEnabled: (v: any) => { set({ qualityEvalEnabled: v }); writeKey("hs-qualityEvalEnabled", v); },
  setQualityEvalTarget: (v: any) => { set({ qualityEvalTarget: v }); writeKey("hs-qualityEvalTarget", v); },
  setWhisperLyricsEnabled: (v: any) => { set({ whisperLyricsEnabled: v }); writeKey("hs-whisperLyricsEnabled", v); },
  setWhisperModel: (v: any) => { set({ whisperModel: v }); writeKey("hs-whisperModel", v); },
  setWhisperLanguage: (v: any) => { set({ whisperLanguage: v }); writeKey("hs-whisperLang", v); },
  setWhisperBeamSize: (v: any) => { set({ whisperBeamSize: v }); writeKey("hs-whisperBeam", v); },
  setWhisperIsolateVocals: (v: any) => { set({ whisperIsolateVocals: v }); writeKey("hs-whisperIsolate", v); },
  setYue2AlignLyrics: (v: any) => { set({ yue2AlignLyrics: v }); writeKey("hs-yue2AlignLyrics", v); },
  setPostprocessEnabled: (v: any) => { set({ postprocessEnabled: v }); writeKey("hs-postprocessEnabled", v); },
  setPostprocessPlugin: (v: any) => { set({ postprocessPlugin: v }); writeKey("hs-postprocessPlugin", v); },
  setLufsEnabled: (v: any) => { set({ lufsEnabled: v }); writeKey('hs-lufsEnabled', v); },
  setLufsPreset: (v: any) => {
    set({ lufsPreset: v });
    writeKey('hs-lufsPreset', v);
    // Auto-set target from preset
    const presetTargets: Record<string, number> = {
      spotify: -14, apple: -16, ebu: -23, club: -8,
    };
    if (v !== 'custom' && presetTargets[v] !== undefined) {
      set({ lufsTarget: presetTargets[v] });
      writeKey('hs-lufsTarget', presetTargets[v]);
    }
  },
  setLufsTarget: (v: any) => { set({ lufsTarget: v }); writeKey('hs-lufsTarget', v); },
  setLufsCeilingDb: (v: any) => { set({ lufsCeilingDb: v }); writeKey('hs-lufsCeilingDb', v); },

  // Plugin param helpers
  setPluginParam: (key: string, value: string) => {
    const prev = get().pluginParams;
    const next = { ...prev, [key]: value };
    set({ pluginParams: next });
    writeKey(scopedKey('hs-pluginParams'), next);
  },
  resetPluginParams: (pluginName: string) => {
    const prev = get().pluginParams;
    const next: Record<string, string> = {};
    for (const [k, v] of Object.entries(prev)) {
      if (!k.startsWith(pluginName + ':')) next[k] = v as string;
    }
    set({ pluginParams: next });
    writeKey(scopedKey('hs-pluginParams'), next);
  },

  // -- Derived: assemble generation params --
  // `overrides` shadows store fields for this call only, without touching the
  // real state. It exists for the forced post-processing re-run: every PP field
  // below is gated on `s.postProcessingEnabled`, so building the payload for a
  // song rendered with the master toggle OFF has to pretend it was on. Doing it
  // here rather than in a second builder means a PP knob added later is picked
  // up by both paths automatically.
  getGlobalParams: (overrides?: Record<string, any>): Partial<GenerationParams> => {
    const s = overrides ? { ...get(), ...overrides } : get();
    const refiner = normalizeMm3RefinerSettings(s);
    const settings: AppSettings = readKey('ace-settings', DEFAULT_SETTINGS);
    const backendState = useBackendStore.getState();
    const heartmulaModels = backendState.activeBackendId === 'heartmula'
      ? backendState.models.heartmula?.defaults : undefined;

    // Effective adapter stack: the multi-adapter list when in Advanced mode,
    // otherwise the single `adapter` folded into a one-element stack. `primary`
    // drives the single-adapter features (trigger word, basin re-base, group
    // scales) which remain keyed on the first adapter. Gated on advancedAdapters
    // to match the badge/UI — a stack persisted from a previous Advanced session
    // must not override the Simple-mode selection.
    const isStack = !!(s.advancedAdapters && s.adapterStack && s.adapterStack.length > 0);
    const rawStack: { path: string; scale: number; stepStart?: number; stepEnd?: number }[] = isStack
      ? s.adapterStack
      : (s.adapter ? [{ path: s.adapter, scale: s.adapterScale }] : []);

    // Blend mode (multi-adapter stacks only): treat each entry's `scale` as a
    // relative weight and normalise so the effective scales sum to the budget,
    // keeping combined strength constant regardless of how many are stacked.
    // Sum mode (and the single-adapter fallback) sends the raw scales as-is.
    // Blend only applies with 2+ adapters — a single adapter's strength is just
    // its own scale, sent as-is.
    let stack = rawStack;
    if (isStack && s.adapterStackMode === 'blend' && rawStack.length >= 2) {
      const budget = s.adapterStackBudget ?? 0.75;
      const sumW = rawStack.reduce((acc, e) => acc + (e.scale || 0), 0);
      // Spread each entry so per-adapter extras (stepStart/stepEnd timestep
      // window, etc.) survive the blend re-scale.
      stack = sumW > 0
        ? rawStack.map(e => ({ ...e, scale: +(budget * (e.scale || 0) / sumW).toFixed(4) }))
        : rawStack.map(e => ({ ...e, scale: +(budget / rawStack.length).toFixed(4) }));
    }
    const primary = stack[0]?.path || '';
    // Timestep windows force runtime mode server-side regardless of the selected
    // adapter mode — runtime-only knobs must flow whenever they're present.
    const hasStepWindows = stack.some(
      (e: { stepStart?: number; stepEnd?: number }) => e.stepStart !== undefined || e.stepEnd !== undefined,
    );

    // Trigger words. The server resolves each adapter's EMBEDDED trigger from
    // its safetensors metadata — that is what the adapter was actually trained
    // with, so it wins and needs nothing from us. What we send is the filename
    // fallback for adapters that carry no embedded trigger, tagged with the
    // adapter path so the server can match it per-adapter rather than applying
    // it to the whole stack.
    // docs/plans/2026-07-28-adapter-trigger-embedding.md T6
    const triggerPlacement = (settings.triggerPlacement || 'prepend') as 'prepend' | 'append' | 'replace';
    const triggerSpecs = settings.triggerUseFilename
      ? stack
          .map(e => ({
            word: e.path.split(/[\\\/]/).pop()?.replace(/\.safetensors$/i, '') || '',
            placement: triggerPlacement,
            source: 'filename' as const,
            path: e.path,
          }))
          .filter(s => s.word)
      : [];
    const triggerWords: string[] = triggerSpecs.map(s => s.word);
    const triggerWord = triggerWords.join(', ');

    // LM codes window → audio_cover_strength fraction. Steps mode converts the
    // absolute count against the current step budget; +0.5 lands mid-bin so the
    // engine's floor(num_steps * strength) yields exactly that many steps
    // despite f32 rounding. At or above the budget → 1.0 (no silence switch).
    const lmCodesEff = s.lmCodesMode === 'steps'
      ? (s.lmCodesSteps >= s.inferenceSteps ? 1.0 : Math.max(0, s.lmCodesSteps + 0.5) / s.inferenceSteps)
      : s.lmCodesStrength;

    const backendParams = { ...(s.backendParams || {}) };
    // A cover marker is per job, never a setting: an older Reuse stored one here and every Custom-Gen render became a cover (#478).
    delete backendParams.yue2Cover;
    // An imported preset can still contain the old Custom-Gen song ID (#526).
    delete backendParams.yue2FlashCodes;
    // Reuse in v1.4.1 to v1.5.2 stored a saved Build session here, and every later render returned that song.
    delete backendParams.yue2Build;
    const mm3Selected = backendState.activeBackendId === 'minimax-m3'
      && typeof backendParams.mm3LmAdapter === 'string' && !!backendParams.mm3LmAdapter
      && !/(^|[\\/])artist_token\.safetensors$/i.test(backendParams.mm3LmAdapter);
    if (!mm3Selected) {
      for (const key of Object.keys(backendParams)) {
        if (key.startsWith('mm3LmAdapter') || key === 'mm3LmMergeGpu') delete backendParams[key];
      }
    }
    return {
      // Backend-declared knobs (capabilities().extensions), flattened alongside
      // the core params. Spread FIRST on purpose: later properties win in an
      // object literal, so a backend can never shadow a core field by picking a
      // colliding key.
      ...backendParams,
      ...(backendState.activeBackendId === 'flash' && backendParams.flashRenderer === 'yue2'
        ? { flashYue2: yue2RendererSnapshot() } : {}),
      ...(backendState.activeBackendId === 'heartmula' ? { backendOverride: 'heartmula' } : {}),
      // Freeze component choices with queued requests, including an explicit
      // empty adapter so a later selection cannot change a base-model job.
      ...(heartmulaModels ? {
        heartmulaVariant: String(heartmulaModels.variant ?? ''),
        heartmulaGlobalModel: String(heartmulaModels.global ?? ''),
        heartmulaLocalModel: String(heartmulaModels.local ?? ''),
        heartmulaFlowModel: String(heartmulaModels.flow ?? ''),
        heartmulaScalarDecoderModel: String(heartmulaModels.scalar_decoder ?? ''),
        heartmulaAdapter: String(heartmulaModels.lmAdapter ?? ''),
      } : {}),
      // Multi-backend: which engine backend this request targets. Read directly
      // from backendStore (not a globalParamsStore field) so it's always the
      // live active id; defaults to 'ace' for installs with no second backend
      // registered (docs/plans/multi-backend-architecture.md §4.5).
      backend: useBackendStore.getState().activeBackendId || 'ace',
      ditModel: s.ditModel, lmModel: s.lmModel, vaeModel: s.vaeModel, embeddingModel: s.embeddingModel,
      // Planner-LM adapter (runtime LoRA on the 5Hz LM) — aceReq fields, so
      // they survive the LM-echo synth rebuild by construction.
      // lmAdapterScale is emitted UNCONDITIONALLY: like the DiT loraScale, the
      // global strength governs album-preset planner adapters too (the preset
      // supplies only the path).
      lmAdapter: backendState.activeBackendId === 'ace' ? s.lmAdapter || undefined : undefined,
      lmAdapterScale: backendState.activeBackendId === 'ace' ? s.lmAdapterScale : undefined,
      loraPath: primary, loraScale: stack[0]?.scale ?? 1.0,
      // Multi-adapter stack (>1 entry) — sent alongside loraPath; the engine
      // prefers the stack and applies each adapter with its own scale.
      loraStack: stack.length > 0 ? stack : undefined,
      // Stack scaling mode + budget — reused for per-section masking transforms.
      adapterStackMode: s.adapterStackMode,
      adapterStackBudget: s.adapterStackBudget,
      // Per-section masking tuning (only meaningful with a 2+ adapter stack).
      adapterSectionAlignAt: stack.length >= 2 ? s.adapterSectionAlignAt : undefined,
      adapterSectionIsolation: stack.length >= 2 ? s.adapterSectionIsolation : undefined,
      adapterGroupScales: primary ? s.adapterGroupScales : undefined,
      adapterMode: primary ? s.adapterMode : 'merge',
      adapterRuntimeDora: s.adapterRuntimeDora === true ? true : undefined,
      // Runtime delta quantization (VRAM saver) — relevant in both runtime modes
      // (lowrank still stores full-size re-base corrections / Conv1d fallbacks).
      // Also sent when timestep windows are active: they force runtime mode
      // server-side even from Merge, and gating on the *selected* mode silently
      // killed the knob there (full BF16 deltas, 2×8 GB — the 32 GB bug).
      adapterRuntimeQuant: (primary && (s.adapterMode === 'runtime' || s.adapterMode === 'runtime_lowrank' || hasStepWindows))
        ? s.adapterRuntimeQuant : undefined,
      // Merge low-VRAM storage (native-quant re-encode) — only relevant in merge mode.
      adapterMergeLowVram: (primary && s.adapterMode !== 'runtime' && s.adapterMergeLowVram) ? true : undefined,
      // No-adapter reference render — only meaningful with a DiT adapter loaded.
      noAdapterRender: (primary && s.noAdapterRender) ? true : undefined,
      // Basin re-base: only sent with an adapter and a chosen source. Works in
      // both merge and runtime modes (runtime folds the nudge into the delta sum);
      // the engine skips it on the per-section masking path.
      rebaseSource: (primary && s.rebaseSource) ? s.rebaseSource : undefined,
      rebaseBeta: (primary && s.rebaseSource) ? s.rebaseBeta : undefined,
      triggerSpecs: triggerSpecs.length ? triggerSpecs : undefined,
      triggerWord: triggerWord || undefined,
      triggerWords: triggerWords.length ? triggerWords : undefined,
      // '|| prepend' fallback matches the queue path (audioGenQueueStore):
      // an ace-settings object saved before triggerPlacement existed has the
      // key undefined, and translateParams skips injection entirely without a
      // placement — which silently dropped trigger words on Create/custom-gen.
      triggerPlacement: triggerWords.length ? triggerPlacement : undefined,
      inferenceSteps: s.inferenceSteps, guidanceScale: s.guidanceScale, shift: s.shift,
      // ditSlidingWindow deliberately not sent while the feature is parked, so
      // requests are byte-identical to pre-feature generations.
      cfgIntervalStart: s.cfgIntervalStart !== 0.0 ? s.cfgIntervalStart : undefined,
      cfgIntervalEnd: s.cfgIntervalEnd !== 1.0 ? s.cfgIntervalEnd : undefined,
      retakeSeed: s.retakeSeed !== -1 ? s.retakeSeed : undefined,
      retakeVariance: s.retakeVariance !== 0.0 ? s.retakeVariance : undefined,
      cfgCutoffRatio: s.cfgCutoffRatio < 1.0 ? s.cfgCutoffRatio : undefined,
      lmCfgCutoffRatio: s.lmCfgCutoffRatio < 1.0 ? s.lmCfgCutoffRatio : undefined,
      cacheRatio: s.cacheRatio > 0 ? s.cacheRatio : undefined,
      inferMethod: s.inferMethod, scheduler: s.scheduler, guidanceMode: s.guidanceMode,
      // HeartMuLa and YuE2 take a uint64 seed as a decimal string; ACE and MM3
      // read only JSON numbers and would treat the string as "random".
      seed: STRING_SEED_BACKENDS.has(backendState.activeBackendId) ? s.seed : Number(s.seed),
      randomSeed: s.randomSeed,
      lmSeed: s.lmSeed, lmSeedFollowsDit: s.lmSeedFollowsDit,
      batchSize: Math.min(s.batchSize, backendState.capabilities[backendState.activeBackendId]?.core.batch.max ?? s.batchSize),
      storkSubsteps: (s.inferMethod === 'stork2' || s.inferMethod === 'stork4') ? s.storkSubsteps : undefined,
      beatStability: s.inferMethod === 'jkass_fast' ? s.beatStability : undefined,
      frequencyDamping: s.inferMethod === 'jkass_fast' ? s.frequencyDamping : undefined,
      temporalSmoothing: s.inferMethod === 'jkass_fast' ? s.temporalSmoothing : undefined,
      apgMomentum: s.guidanceMode === 'apg' ? s.apgMomentum : undefined,
      apgNormThreshold: s.guidanceMode === 'apg' ? s.apgNormThreshold : undefined,
      skipLm: s.skipLm, useCotCaption: s.useCotCaption,
      skipLrc: s.skipLrc || undefined,
      lmTemperature: s.lmTemperature, lmCfgScale: s.lmCfgScale,
      lmTopK: s.lmTopK, lmTopP: s.lmTopP, lmNegativePrompt: s.lmNegativePrompt,
      lmRepPenalty: s.lmRepPenalty > 1.0 ? s.lmRepPenalty : undefined,
      lmMinP: s.lmMinP > 0 ? s.lmMinP : undefined,
      lmCfgMinP: s.lmCfgMinP > 0 ? s.lmCfgMinP : undefined,
      lmCfgLogprob: s.lmCfgLogprob || undefined,
      lmCfgRescale: s.lmCfgRescale > 0 ? s.lmCfgRescale : undefined,
      lmRepWindow: s.lmRepPenalty > 1.0 ? s.lmRepWindow : undefined,
      lmRepMode: s.lmRepPenalty > 1.0 ? s.lmRepMode : undefined,
      lmDryBase: (s.lmRepPenalty > 1.0 && s.lmRepMode === 'dry') ? s.lmDryBase : undefined,
      lmDryMinLen: (s.lmRepPenalty > 1.0 && s.lmRepMode === 'dry') ? s.lmDryMinLen : undefined,
      audioCoverStrength: (!s.skipLm && lmCodesEff < 1.0) ? lmCodesEff : undefined,
      postProcessingEnabled: s.postProcessingEnabled,
      hissyEnabled: s.postProcessingEnabled ? s.hissyEnabled : false,
      hissyStrength: (s.postProcessingEnabled && s.hissyEnabled) ? s.hissyStrength : undefined,
      spectralLifterEnabled: s.postProcessingEnabled ? s.spectralLifterEnabled : false,
      slDenoiseStrength: (s.postProcessingEnabled && s.spectralLifterEnabled) ? s.slDenoiseStrength : undefined,
      slNoiseFloor: (s.postProcessingEnabled && s.spectralLifterEnabled) ? s.slNoiseFloor : undefined,
      slHfMix: (s.postProcessingEnabled && s.spectralLifterEnabled) ? s.slHfMix : undefined,
      slTransientBoost: (s.postProcessingEnabled && s.spectralLifterEnabled) ? s.slTransientBoost : undefined,
      slShimmerReduction: (s.postProcessingEnabled && s.spectralLifterEnabled) ? s.slShimmerReduction : undefined,
      masteringEnabled: s.postProcessingEnabled ? s.masteringEnabled : false,
      masteringReference: (s.postProcessingEnabled && s.masteringEnabled) ? s.masteringReference : undefined,
      timbreReference: s.timbreAudioPath
        ? s.timbreAudioPath
        : (s.postProcessingEnabled && s.masteringEnabled && s.timbreReference && s.masteringReference) ? true : undefined,
      timbreReferenceStrength: (s.timbreAudioPath || (s.postProcessingEnabled && s.masteringEnabled && s.timbreReference && s.masteringReference)) && s.timbreReferenceStrength !== 1
        ? s.timbreReferenceStrength : undefined,
      dcwEnabled: s.dcwEnabled,
      dcwMode: s.dcwEnabled ? s.dcwMode : undefined,
      // Route the correct scaler to dcw_scaler based on mode:
      // low/double/pix use dcwLowScaler, high uses dcwHighScaler
      dcwScaler: s.dcwEnabled
        ? (s.dcwMode === 'high' ? s.dcwHighScaler * 0.02 : s.dcwLowScaler * 0.05)
        : undefined,
      dcwHighScaler: (s.dcwEnabled && s.dcwMode === 'double') ? s.dcwHighScaler * 0.02 : undefined,
      latentShift: s.latentShift !== 0 ? s.latentShift : undefined,
      latentRescale: s.latentRescale !== 1 ? s.latentRescale : undefined,
      customTimesteps: s.customTimesteps || undefined,
      denoiseStrength: s.denoiseStrength > 0 ? s.denoiseStrength : undefined,
      denoiseSmoothing: s.denoiseStrength > 0 ? s.denoiseSmoothing : undefined,
      denoiseMix: s.denoiseStrength > 0 ? s.denoiseMix : undefined,
      lssStrength: s.lssStrength > 0 ? s.lssStrength : undefined,
      lssVarThresh: s.lssStrength > 0 ? s.lssVarThresh : undefined,
      lssDcRemove: s.lssStrength > 0 ? s.lssDcRemove : undefined,
      pluginParams: Object.keys(s.pluginParams).length > 0 ? s.pluginParams : undefined,
      autoTrimEnabled: s.autoTrimEnabled || undefined,
      durationBuffer: s.autoTrimEnabled ? s.durationBuffer : undefined,
      autoTrimFadeMs: s.autoTrimEnabled ? s.autoTrimFadeMs : undefined,
      vocalNaturalizerEnabled: s.postProcessingEnabled ? s.vocalNaturalizerEnabled : false,
      gainOffsetDb: (s.postProcessingEnabled && s.gainOffsetDb !== 0) ? s.gainOffsetDb : undefined,
      naturalizeAmount: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.naturalizeAmount : undefined,
      natVibratoRate: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natVibratoRate : undefined,
      natVibratoDepth: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natVibratoDepth : undefined,
      natFormantStrength: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natFormantStrength : undefined,
      natMetallicReduction: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natMetallicReduction : undefined,
      natQuantizationMask: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natQuantizationMask : undefined,
      natTransitionSmooth: (s.postProcessingEnabled && s.vocalNaturalizerEnabled) ? s.natTransitionSmooth : undefined,
      ppVaeReencode: (s.postProcessingEnabled && s.ppVaeReencode) || undefined,
      ppVaeBlend: (s.postProcessingEnabled && s.ppVaeReencode && s.ppVaeBlend > 0) ? s.ppVaeBlend : undefined,
      mm3RefinerEnabled: (s.postProcessingEnabled && s.mm3RefinerEnabled) || undefined,
      mm3RefinerSteps: (s.postProcessingEnabled && s.mm3RefinerEnabled) ? refiner.mm3RefinerSteps : undefined,
      mm3RefinerWindowSeconds: (s.postProcessingEnabled && s.mm3RefinerEnabled) ? refiner.mm3RefinerWindowSeconds : undefined,
      mm3RefinerOverlapSeconds: (s.postProcessingEnabled && s.mm3RefinerEnabled) ? refiner.mm3RefinerOverlapSeconds : undefined,
      mm3RefinerMix: (s.postProcessingEnabled && s.mm3RefinerEnabled) ? refiner.mm3RefinerMix : undefined,
      stableStepOn: (s.postProcessingEnabled && s.stableStepOn) || undefined,
      stableStepStrength: (s.postProcessingEnabled && s.stableStepOn) ? s.stableStepStrength : undefined,
      stableStepBackend: (s.postProcessingEnabled && s.stableStepOn && s.stableStepBackend === 'gguf')
        ? 'gguf' : undefined,
      stableStepAdapters: (s.postProcessingEnabled && s.stableStepOn)
        ? enabledSa3Adapters(s.stableStepAdapters ?? [])
        : undefined,
      // An explicit empty list keeps SA3 from falling back to StableStep's selection.
      sa3Adapters: backendState.activeBackendId === 'sa3'
        ? enabledSa3Adapters(s.sa3Adapters ?? [])
        : undefined,
      stableStepPreserveDynamics: (s.postProcessingEnabled && s.stableStepOn)
        ? s.stableStepPreserveDynamics !== false : undefined,
      // Opt-in only — omitted means "leave the AS1.5 vocals alone"
      stableStepVocalPpVae: (s.postProcessingEnabled && s.stableStepOn && s.stableStepVocalPpVae)
        || undefined,
      stableStepVocalTrimDb: (s.postProcessingEnabled && s.stableStepOn && s.stableStepVocalTrimDb !== 0)
        ? s.stableStepVocalTrimDb : undefined,
      stableStepBlendMode: (s.postProcessingEnabled && s.stableStepOn && s.stableStepBlendMode !== 'off')
        ? s.stableStepBlendMode : undefined,
      stableStepCrossoverHz: (s.postProcessingEnabled && s.stableStepOn && s.stableStepBlendMode === 'crossover')
        ? s.stableStepCrossoverHz : undefined,
      stableStepCrossoverWidthHz: (s.postProcessingEnabled && s.stableStepOn && s.stableStepBlendMode === 'crossover')
        ? s.stableStepCrossoverWidthHz : undefined,
      stableStepMix: (s.postProcessingEnabled && s.stableStepOn && s.stableStepBlendMode === 'mix')
        ? s.stableStepMix : undefined,
      stableStepSeedFollowsDit: (s.postProcessingEnabled && s.stableStepOn)
        ? s.stableStepSeedFollowsDit !== false : undefined,
      stableStepSeed: (s.postProcessingEnabled && s.stableStepOn && s.stableStepSeedFollowsDit === false)
        ? s.stableStepSeed : undefined,
      // SA3 sampler routing. Each field is emitted only when it departs from the
      // engine default, so an untouched StableStep keeps the original
      // pingpong/euler path with nothing extra on the wire.
      stableStepSteps: (s.postProcessingEnabled && s.stableStepOn && s.stableStepSteps !== 8)
        ? s.stableStepSteps : undefined,
      stableStepSolver: (s.postProcessingEnabled && s.stableStepOn && s.stableStepSolver)
        ? s.stableStepSolver : undefined,
      stableStepScheduler: (s.postProcessingEnabled && s.stableStepOn && s.stableStepScheduler)
        ? s.stableStepScheduler : undefined,
      stableStepGuidanceMode: (s.postProcessingEnabled && s.stableStepOn && s.stableStepGuidanceMode)
        ? s.stableStepGuidanceMode : undefined,
      stableStepGuidanceScale: (s.postProcessingEnabled && s.stableStepOn && s.stableStepGuidanceMode
                                && s.stableStepGuidanceScale > 1)
        ? s.stableStepGuidanceScale : undefined,
      // Lua plugins read their declared params out of the shared pluginParams
      // map (keyed "<plugin>:<key>"), the same one the generation dropdowns
      // populate — so a plugin's knobs work identically in both places.
      stableStepPluginParams: (s.postProcessingEnabled && s.stableStepOn
                               && (s.stableStepSolver || s.stableStepScheduler || s.stableStepGuidanceMode))
        ? s.pluginParams : undefined,
      coverArtEnabled: (s.postProcessingEnabled && s.coverArtEnabled) || undefined,
      coverArtSubject: (s.postProcessingEnabled && s.coverArtEnabled && s.coverArtSubject) ? s.coverArtSubject : undefined,
      qualityEvalEnabled: (s.postProcessingEnabled && s.qualityEvalEnabled) || undefined,
      qualityEvalTarget: (s.postProcessingEnabled && s.qualityEvalEnabled) ? s.qualityEvalTarget : undefined,
      postprocessPlugin: (s.postProcessingEnabled && s.postprocessEnabled && s.postprocessPlugin) ? s.postprocessPlugin : undefined,
      // Independent of masteringEnabled: the Final Normalizer is the last stage
      // in the chain whether or not the reference-mastering stage is on.
      lufsEnabled: (s.postProcessingEnabled && s.lufsEnabled) || undefined,
      lufsTarget: (s.postProcessingEnabled && s.lufsEnabled) ? s.lufsTarget : undefined,
      lufsCeilingDb: (s.postProcessingEnabled && s.lufsEnabled) ? s.lufsCeilingDb : undefined,
      whisperLyricsEnabled: s.whisperLyricsEnabled,
      whisperModel: s.whisperLyricsEnabled ? s.whisperModel : undefined,
      whisperLanguage: s.whisperLyricsEnabled ? s.whisperLanguage : undefined,
      whisperBeamSize: s.whisperLyricsEnabled ? s.whisperBeamSize : undefined,
      whisperIsolateVocals: s.whisperLyricsEnabled ? s.whisperIsolateVocals : undefined,
      // Sent unconditionally: the backend that ignores it does not read it,
      // and gating it on the active backend here would drop it on a render
      // queued while the manifest is still loading.
      yue2AlignLyrics: s.yue2AlignLyrics || undefined,
    };
  },
}));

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

// One-shot boot sync. An existing install already has a DiT chosen in
// localStorage that the server has never been told about, and a user who never
// touches the dropdown again would otherwise never mirror it — leaving the
// Training Studio on its old "first BF16 in the catalogue" fallback.
mirrorActiveModels({
  ditModel: useGlobalParamsStore.getState().ditModel || '',
  lmModel: useGlobalParamsStore.getState().lmModel || '',
  vaeModel: useGlobalParamsStore.getState().vaeModel || '',
});
