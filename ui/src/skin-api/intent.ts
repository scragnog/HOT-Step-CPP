// intent.ts — the pieces a shell needs to build a Create intent the way the classic Create page
// does, then send it with generateIntent() (library.ts). The functions are the app's own, so a
// shell that calls them sends the request classic would.

import { GENERATION_DEFAULTS } from '../../../server/src/contracts/generationControls';
import { resolveGenerationParams } from '../../../server/src/contracts/resolveGenerationParams';
import { createContentFromDraft, createContentParams } from '../components/create/createContent';
import { DEFAULT_SETTINGS, type AppSettings } from '../app/appSettings';
import { useBackendStore } from '../stores/backendStore';
import { useGlobalParamsStore } from '../stores/globalParamsStore';
import { readParam } from '../app/paramStore';
import type { IntentKit, SkinJson } from './types';
import { readJson } from '@/utils/storage/storageJson';

/** The app's Settings, as saved (`ace-settings`), over their defaults. */
function readSettings(): AppSettings {
  return { ...DEFAULT_SETTINGS, ...readJson<Partial<AppSettings>>('ace-settings', {}) };
}

function toSkinJson(value: unknown): SkinJson {
  if (value === null || typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') return value;
  if (Array.isArray(value)) return value.map(toSkinJson);
  if (typeof value === 'object') return toSkinObject(value);
  return null;
}

function toSkinObject(value: object): Record<string, SkinJson> {
  return Object.fromEntries(
    Object.entries(value)
      .filter(([, nested]) => nested !== undefined)
      .map(([key, nested]) => [key, toSkinJson(nested)]),
  );
}

/** Everything createIntent() (ui-next/src/derive/request.ts) needs from the app, read now: call
 *  it when the user clicks Generate, not once at start. Extensions and longest duration come
 *  from the capabilities the host has already loaded (the active backend always; the others once
 *  seen), so a backend not loaded yet has no extensions and a null duration limit. */
export function intentKit(): IntentKit {
  const caps = useBackendStore.getState().capabilities;
  const s = readSettings();
  return {
    /* a model the shell leaves unset is the one classic would send: the host's selection */
    resolveGenerationParams: (params, opts) => {
      const out = resolveGenerationParams(params, opts) as Record<string, unknown>, g = useGlobalParamsStore.getState() as Record<string, unknown>;
      for (const k of ['ditModel', 'lmModel', 'vaeModel', 'embeddingModel'] as const) if (!out[k]) out[k] = readParam(g, k);
      return out;
    },
    createContentParams: (content, opts) => createContentParams(content as never, opts as never) as Record<string, unknown>,
    contentDefaults: toSkinObject(createContentFromDraft({})),
    generationDefaults: GENERATION_DEFAULTS as Record<string, SkinJson>,
    extensions: Object.fromEntries(Object.entries(caps).map(([id, c]) => [id, c.extensions as readonly { key: string; default?: SkinJson }[]])),
    durationMax: Object.fromEntries(Object.entries(caps).map(([id, c]) => [id, c.core.duration.max ?? null])),
    settings: {
      trigger: { triggerUseFilename: s.triggerUseFilename, triggerPlacement: s.triggerPlacement },
      request: {
        source: 'create', coResident: s.coResident, cacheLmCodes: s.cacheLmCodes,
        parallelWhisper: s.parallelWhisper, parallelQualityEval: s.parallelQualityEval, parallelCoverArt: s.parallelCoverArt,
      },
    },
  };
}
