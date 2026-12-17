// paramProfiles.ts — collect/apply the full generation-parameter state
//
// One shared implementation behind three features:
//   • Preset export/import (JSON file, GlobalParamBar)
//   • Parameter profiles (server-stored, ProfilesModal)
//   • Any future "restore these exact settings" flow
//
// Format v2 is a RAW snapshot of the globalParamsStore fields (exactly as
// set in the UI) plus the CreatePanel content fields. This differs from
// getGlobalParams(), which is a *request assembler*: it renames fields
// (adapter → loraPath), rescales values (dcwScaler) and omits knobs whose
// feature is currently disabled — fine for a request, lossy for a snapshot.
// v1 files (the old export, shaped like getGlobalParams() output) are still
// accepted via a small reverse-mapping in applyProfileData().

import {
  useGlobalParamsStore,
  scopedKey,
  normalizeModelSelection,
  normalizeMm3RefinerSettings,
} from '@/stores/globalParamsStore';
import { writePersistedState } from '@/hooks/usePersistedState';
import { PARAM_GROUPS, PROFILE_FIELDS } from './paramProfileGroups';
import { mergeProfileField } from './profileMerge';
import { readJson, writeJson } from '@/utils/storage/storageJson';

// ── Content fields (CreatePanel state, persisted via usePersistedState) ──
// profile key → localStorage key
const CONTENT_KEYS: Record<string, string> = {
  caption: 'hs-caption',
  lyrics: 'hs-lyrics',
  negativePrompt: 'hs-negative-prompt',
  instrumental: 'hs-instrumental',
  bpm: 'hs-bpm',
  duration: 'hs-duration',
  keyScale: 'hs-keyScale',
  timeSignature: 'hs-timeSignature',
  vocalLanguage: 'hs-vocalLanguage',
  loraTrigger: 'hs-lora-trigger',
  beatIntro: 'hs-beat-intro',
  introBars: 'hs-intro-bars',
};


// Store fields whose localStorage key is not simply `hs-<field>`
const FIELD_KEY_OVERRIDES: Record<string, string> = {
  whisperLanguage: 'hs-whisperLang',
  whisperBeamSize: 'hs-whisperBeam',
  whisperIsolateVocals: 'hs-whisperIsolate',
};

function fieldStorageKey(field: string): string {
  // scopedKey() is a no-op for everything except the per-backend fields
  // (solver / scheduler / guidance, plugin + backend params). Applying a
  // preset while MiniMax-Music3 is active has to write into MM3's slot —
  // writing the bare key would put the values somewhere the live store never
  // reads back, so the next backend switch would silently undo the preset.
  return scopedKey(FIELD_KEY_OVERRIDES[field] ?? `hs-${field}`);
}

/** One saved preset, as the profile file stores it: flat keys, `_format` and
 *  `_version` on top. `Record<string, unknown>` because a preset carries keys
 *  the app does not know, and apply leaves those alone. */
export type PresetData = Record<string, unknown>;

function readLS<T>(key: string, fallback: T): T {
  return readJson(key, fallback);
}

// ── Collect ──────────────────────────────────────────────────────────────

/**
 * Snapshot every generation parameter + content field, exactly as set.
 * Pass includeContent=false to omit the CONTENT_KEYS group entirely (issue
 * #77 — caption/lyrics opt-out). applyProfileData() already leaves a field
 * untouched when it's absent from the data, so an old profile (which always
 * has these keys) still applies exactly as before.
 */
export function collectProfileData(includeContent = true, ace = true): PresetData {
  const s = useGlobalParamsStore.getState();
  const out: PresetData = { _format: 'hot-step-preset', _version: 2 };
  if (includeContent) {
    for (const [field, lsKey] of Object.entries(CONTENT_KEYS)) {
      out[field] = readLS(lsKey, undefined);
    }
  }
  // Another engine's profile carries no ACE-Step groups, so applying it
  // leaves ACE's DiT, adapters and LM exactly as they are.
  for (const g of PARAM_GROUPS) {
    if (g.ace && !ace) continue;
    for (const field of g.fields) out[field] = s[field];
  }
  return out;
}

// ── Apply ────────────────────────────────────────────────────────────────

// Reverse-map v1 preset files (shaped like getGlobalParams() output) onto
// store field names. Derived-only fields (triggerWord, loraStack) are ignored.
function mapV1(p: PresetData): PresetData {
  const out = { ...p };
  if (out.adapter === undefined && typeof out.loraPath === 'string') out.adapter = out.loraPath;
  if (out.adapterScale === undefined && typeof out.loraScale === 'number')
    out.adapterScale = out.loraScale;
  if (out.lmCodesStrength === undefined && typeof out.audioCoverStrength === 'number')
    out.lmCodesStrength = out.audioCoverStrength;
  // v1 stored timbreReference as either boolean or the audio path string
  if (typeof out.timbreReference === 'string') {
    out.timbreAudioPath = out.timbreReference;
    out.timbreReference = true;
  }
  // v1 pre-scaled the DCW scalers (dcwScaler = low ×0.05, or high ×0.02 in
  // high mode; double mode additionally exported dcwHighScaler ×0.02) — invert
  if (out.dcwLowScaler === undefined && typeof out.dcwScaler === 'number') {
    if (out.dcwMode === 'high') out.dcwHighScaler = out.dcwScaler / 0.02;
    else {
      out.dcwLowScaler = out.dcwScaler / 0.05;
      if (out.dcwMode === 'double' && typeof out.dcwHighScaler === 'number') {
        out.dcwHighScaler = out.dcwHighScaler / 0.02;
      }
    }
  }
  return out;
}

/**
 * Apply a preset/profile to the live UI — no page reload needed.
 * Content fields go through writePersistedState() so CreatePanel's
 * usePersistedState hooks pick them up in place; store fields are written
 * in one setState plus their hs-* localStorage keys.
 * Unknown keys are ignored, so both v1 and v2 files are safe.
 */
export function applyProfileData(raw: PresetData): void {
  const p = raw._version === 2 ? raw : mapV1(raw);

  for (const [field, lsKey] of Object.entries(CONTENT_KEYS)) {
    if (p[field] !== undefined) writePersistedState(lsKey, p[field]);
  }

  const partial: Record<string, unknown> = {};
  // The store is created untyped, so this is the one place its live fields are
  // read as a bag; the annotation states that without a second assertion.
  const live: Record<string, unknown> = useGlobalParamsStore.getState();
  for (const field of PROFILE_FIELDS) {
    if (p[field] !== undefined) {
      let value: unknown =
        field === 'vaeModel'
          ? normalizeModelSelection('vaeModel', p[field])
          : field === 'stableStepBackend'
            ? normalizeModelSelection('stableStepBackend', p[field])
            : p[field];
      value = mergeProfileField(field, value, live[field], p._mergeMaps === true);
      partial[field] = value;
      writeJson(fieldStorageKey(field), value);
    }
  }
  // Profiles saved before the LM-codes step-count mode existed carry only
  // lmCodesStrength; restore them in ratio mode so they behave as saved.
  if (p.lmCodesStrength !== undefined && p.lmCodesMode === undefined) {
    partial.lmCodesMode = 'ratio';
    writeJson('hs-lmCodesMode', 'ratio');
  }
  if (Object.keys(partial).some((key) => key.startsWith('mm3Refiner'))) {
    const refiner = normalizeMm3RefinerSettings({ ...live, ...partial });
    Object.assign(partial, refiner);
    for (const [key, value] of Object.entries(refiner)) {
      writeJson(fieldStorageKey(key), value);
    }
  }
  useGlobalParamsStore.setState(partial);
}

/** Short human summary of a profile for list rows, e.g. "32s · euler · linear · apg 9". */
export function summarizeProfile(p: PresetData): string {
  const parts: string[] = [];
  if (typeof p.inferenceSteps === 'number') parts.push(`${p.inferenceSteps}s`);
  if (typeof p.inferMethod === 'string' && p.inferMethod) parts.push(p.inferMethod);
  if (typeof p.scheduler === 'string' && p.scheduler) parts.push(p.scheduler);
  if (typeof p.guidanceMode === 'string' && p.guidanceMode) {
    const g = typeof p.guidanceScale === 'number' ? ` ${p.guidanceScale}` : '';
    parts.push(`${p.guidanceMode}${g}`);
  }
  const dit = typeof p.ditModel === 'string' ? p.ditModel.split(/[\\/]/).pop() : '';
  if (dit) parts.push(dit.replace(/\.(gguf|safetensors)$/i, ''));
  return parts.join(' · ');
}

// ── Inspector ──────────────────────────────────────────────────────────────

/** camelCase field name → "Camel Case" label for display. */
function prettifyKey(key: string): string {
  return key
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/^./, (c) => c.toUpperCase())
    .replace(/\bLm\b/g, 'LM')
    .replace(/\bDit\b/g, 'DiT')
    .replace(/\bDcw\b/g, 'DCW')
    .replace(/\bApg\b/g, 'APG')
    .replace(/\bLss\b/g, 'LSS')
    .replace(/\bVae\b/g, 'VAE')
    .replace(/\bLufs\b/g, 'LUFS')
    .replace(/\bCfg\b/g, 'CFG')
    .replace(/\bBpm\b/g, 'BPM')
    .replace(/\bCot\b/g, 'CoT');
}

/** Human-readable value for the inspector. */
function formatValue(v: unknown): string {
  if (v === undefined || v === null || v === '') return '—';
  if (typeof v === 'boolean') return v ? 'On' : 'Off';
  if (typeof v === 'number') return String(v);
  if (typeof v === 'string') {
    const base = v.split(/[\\/]/).pop() || v; // shorten model/adapter paths
    return base.length > 60 ? base.slice(0, 57) + '…' : base;
  }
  try {
    const json = JSON.stringify(v);
    return json.length > 80 ? json.slice(0, 77) + '…' : json;
  } catch {
    return String(v);
  }
}

interface InspectRow {
  key: string;
  label: string;
  value: string;
}
export interface InspectGroup {
  title: string;
  rows: InspectRow[];
}

/**
 * Break a profile's data into display groups for the inspector. Only fields
 * actually present in the profile are shown; a leading "Content" group carries
 * the CreatePanel fields (caption/lyrics/etc.).
 */
export function describeProfileGroups(data: PresetData): InspectGroup[] {
  const groups: InspectGroup[] = [];

  const contentRows: InspectRow[] = [];
  for (const field of Object.keys(CONTENT_KEYS)) {
    if (data[field] !== undefined) {
      contentRows.push({ key: field, label: prettifyKey(field), value: formatValue(data[field]) });
    }
  }
  if (contentRows.length) groups.push({ title: 'Content', rows: contentRows });

  for (const g of PARAM_GROUPS) {
    const rows: InspectRow[] = [];
    for (const field of g.fields) {
      if (data[field] !== undefined) {
        rows.push({ key: field, label: prettifyKey(field), value: formatValue(data[field]) });
      }
    }
    if (rows.length) groups.push({ title: g.title, rows });
  }
  return groups;
}
