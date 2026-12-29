// services/daw/dawCapabilities.ts - the v2 capability document for GET /api/v1/daw/capabilities.
//
// Slice 1 of the DAW capability schema. Pure: it takes the backend manifest and the installed DiT list
// the facade already reads for GET /status, and describes what a client may send. It is versioned by its
// own `capabilities_schema` field; the facade version `api` stays 1, and GET /status is untouched, so v1
// clients read exactly what they read before. Later slices (Precision Rack, stems/MIDI detail) add
// sections here and bump nothing else.

import { DAW_API_VERSION, DAW_MODES, SEED_MAX, modeNeedsSource } from './dawSchema.js';

export const DAW_CAPABILITIES_SCHEMA = 2;

/** Modes the DAW_MODES list names but parseDawRequest rejects, so the document must not advertise them. */
const UNSUPPORTED_MODES: ReadonlySet<string> = new Set(['complete']);

export interface DawDitModel { name: string; kind: string }

/** One typed control of a plugin, as a DAW client needs it: no UI labels, option values only. */
export interface DawPluginParam {
  key: string;
  type: 'slider' | 'select' | 'toggle' | 'text';
  default?: number | string | boolean;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
}

export interface DawPluginDescriptor {
  id: string;
  display: string;
  params: DawPluginParam[];
  /** solver only: engine flags, present when the plugin declares them. */
  nfe?: number;
  order?: number;
  stateful?: boolean;
  stochastic?: boolean;
  needs_model?: boolean;
}

const PARAM_TYPES: ReadonlySet<string> = new Set(['slider', 'select', 'toggle', 'text']);
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

function describeParam(p: any): DawPluginParam | null {
  if (!p || typeof p.key !== 'string' || !PARAM_TYPES.has(p.type)) return null;
  const out: DawPluginParam = { key: p.key, type: p.type };
  if (p.default !== undefined && (typeof p.default === 'number' || typeof p.default === 'string' || typeof p.default === 'boolean')) out.default = p.default;
  if (p.type === 'slider') {
    if (isNum(p.min)) out.min = p.min;
    if (isNum(p.max)) out.max = p.max;
    if (isNum(p.step)) out.step = p.step;
  }
  if (p.type === 'select' && Array.isArray(p.options)) {
    out.options = p.options.map((o: any) => (o && typeof o.value === 'string' ? o.value : null)).filter((v: string | null): v is string => v !== null);
  }
  return out;
}

function describePlugins(list: unknown, solver: boolean): DawPluginDescriptor[] {
  if (!Array.isArray(list)) return [];
  const out: DawPluginDescriptor[] = [];
  for (const p of list as any[]) {
    if (!p || typeof p.name !== 'string' || !p.name) continue;
    const d: DawPluginDescriptor = {
      id: p.name,
      display: typeof p.display === 'string' && p.display ? p.display : p.name,
      params: (Array.isArray(p.params) ? p.params : []).map(describeParam).filter((x: DawPluginParam | null): x is DawPluginParam => x !== null),
    };
    if (solver) {
      if (isNum(p.nfe)) d.nfe = p.nfe;
      if (isNum(p.order)) d.order = p.order;
      for (const k of ['stateful', 'stochastic', 'needs_model'] as const) if (typeof p[k] === 'boolean') d[k] = p[k];
    }
    out.push(d);
  }
  return out;
}

export interface DawCapabilitiesV2 {
  api: number;
  capabilities_schema: number;
  backend: string | null;
  features: Record<string, unknown>;
  modes: Array<{ id: string; supported: boolean; needs_source: boolean }>;
  limits: {
    seed_max: number;
    seed_blend: [number, number];
    cover_strength: [number, number];
    steps_min: number;
    guidance_min: number;
  };
  stems: { supported: boolean; names: string[] };
  dit_models: DawDitModel[];
  /** The engine's Lua plugin registry, typed. Empty lists with plugins_available:false when it could not be read. */
  solvers: DawPluginDescriptor[];
  schedulers: DawPluginDescriptor[];
  guiders: DawPluginDescriptor[];
  plugins_available: boolean;
}

const names = (list: unknown): string[] =>
  Array.isArray(list) ? (list as any[]).map((p) => p?.name).filter((n): n is string => typeof n === 'string' && n !== '') : [];

/** Scheduler values the UI builds: `beta:a,b`, `power:x`, `composite:...`. The Lua plugin is the part before ':';
 *  `composite` is the UI's two-stage form, not a plugin. */
const schedulerKey = (v: string): string => v.split(':')[0];

/**
 * The compatibility gate for a DAW generate request: returns a message when the request names a solver,
 * scheduler or guidance_mode the engine's plugin registry does not list, otherwise null. A kind the registry
 * lists nothing for (registry unreadable, or empty) is not judged: the facade never blocks on missing information.
 */
export function checkPluginSelection(req: { solver?: string; scheduler?: string; guidance_mode?: string }, registry: any): string | null {
  const checks: Array<[string, string | undefined, string[], (v: string) => string]> = [
    ['solver', req.solver, names(registry?.solvers), (v) => v],
    ['scheduler', req.scheduler, names(registry?.schedulers), schedulerKey],
    ['guidance_mode', req.guidance_mode, names(registry?.guidance), (v) => v],
  ];
  for (const [field, value, known, key] of checks) {
    if (!value || known.length === 0) continue;
    const k = key(value);
    if (field === 'scheduler' && k === 'composite') continue;
    if (!known.includes(k)) return `${field} "${value}" is not available; use one of: ${known.join(', ')}`;
  }
  return null;
}

/**
 * @param manifest  the active backend's manifest as GET /status exposes it (with `stems` when ACE has the
 *                  stems flag on), or null when the upstream could not be read.
 * @param ditModels the installed DiT names with their kind.
 * @param registry  the plugin registry as GET /api/plugins answers ({solvers, schedulers, guidance}), or null
 *                  when it could not be read.
 */
export function buildCapabilitiesV2(manifest: any, ditModels: DawDitModel[], registry: any = null): DawCapabilitiesV2 {
  const names: string[] = Array.isArray(manifest?.stems) ? manifest.stems.filter((n: unknown) => typeof n === 'string') : [];
  const solvers = describePlugins(registry?.solvers, true);
  const schedulers = describePlugins(registry?.schedulers, false);
  const guiders = describePlugins(registry?.guidance, false);
  return {
    api: DAW_API_VERSION,
    capabilities_schema: DAW_CAPABILITIES_SCHEMA,
    backend: typeof manifest?.backend === 'string' ? manifest.backend : null,
    features: manifest?.features && typeof manifest.features === 'object' ? { ...manifest.features } : {},
    modes: DAW_MODES.map((id) => ({ id, supported: !UNSUPPORTED_MODES.has(id), needs_source: modeNeedsSource(id) })),
    limits: { seed_max: SEED_MAX, seed_blend: [0, 1], cover_strength: [0, 1], steps_min: 1, guidance_min: 0 },
    stems: { supported: names.length > 0, names },
    dit_models: ditModels.map((m) => ({ name: m.name, kind: m.kind })),
    solvers,
    schedulers,
    guiders,
    plugins_available: solvers.length + schedulers.length + guiders.length > 0,
  };
}
