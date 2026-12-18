// types.ts — the skin-api's own types. Nothing here is imported from the app's internals, so
// a refactor behind the API cannot change what a skin sees (docs/dev/skins.md#versioning).

export type ThemeMode = 'system' | 'light' | 'dark';

/** A generation parameter id: a core control (`inferenceSteps`) or `backendParams.<key>`. */
export type ParamId = string;

export interface ParamOption {
  value: string;
  label: string;
}

/** What a control is: enough to draw it. `min`, `max` and `options` may be absent: draw a
 *  number or text field then, and fill select options from the catalogue hooks. */
export interface ParamMeta {
  id: ParamId;
  type: 'slider' | 'select' | 'toggle' | 'text' | 'array' | 'object';
  label: string;
  hint?: string;
  default: unknown;
  min?: number;
  max?: number;
  step?: number;
  options?: ParamOption[];
  /** False for content fields (caption, lyrics, bpm...): send them through generate(). */
  editable: boolean;
}

export interface ParamHistoryStep {
  label: string;
  at: number;
}

export interface SkinSong {
  id: string;
  title: string;
  caption: string;
  lyrics: string;
  audioUrl: string;
  coverUrl: string;
  /** Seconds, 0 when unknown. */
  duration: number;
  artistName: string;
  createdAt: string;
  /** The backend that rendered it ('ace', 'minimax-m3'...); '' when unknown. */
  backend: string;
  /** The seed it rendered with, as a decimal string (seeds can pass 2^53); '' when unknown. */
  seed: string;
  /** The generation parameters the render used, as saved; {} when none were kept. */
  generationParams: Readonly<Record<string, unknown>>;
}

export type QueueState = 'waiting' | 'running' | 'done' | 'failed';

export interface SkinQueueItem {
  id: string;
  title: string;
  state: QueueState;
  /** What the engine is doing right now. */
  stage: string;
  /** 0 to 100; 0 when the engine has not reported any. */
  progress: number;
  error: string;
  /** The saved song, once there is one. */
  songId: string;
}

/** Content fields of a Create render. The global controls (models, steps, guidance...) are
 *  added by the host from the parameters; set those with params.set(). */
export interface GenerateRequest {
  caption: string;
  lyrics?: string;
  title?: string;
  instrumental?: boolean;
  /** Seconds. */
  duration?: number;
  bpm?: number;
  keyScale?: string;
  timeSignature?: string;
  vocalLanguage?: string;
}

export interface SkinBackend {
  id: string;
  name: string;
  active: boolean;
}

export interface SkinCapabilities {
  backend: string;
  /** False while the backend's server is not answering. */
  up: boolean;
  /** Longest render in seconds. */
  maxDuration: number;
  supportsBpm: boolean;
  supportsKeyScale: boolean;
  supportsNegativePrompt: boolean;
  maxBatch: number;
  /** Backend-declared extra controls, as parameter ids (`backendParams.<key>`). */
  extensionIds: ParamId[];
}

export interface SkinModelCatalogue {
  backend: string;
  /** Model files by bucket (`dit`, `lm`, `vae`...). Buckets differ per backend. */
  buckets: Readonly<Record<string, readonly string[]>>;
  adapters: readonly string[];
  /** The file in force per bucket (dit, lm...); a bucket with none is absent. */
  selected: Readonly<Record<string, string>>;
  /** Bytes per file, by bucket, where the server knows them. */
  sizes: Readonly<Record<string, Readonly<Record<string, number>>>>;
  /** True when the backend holds its model choice as engine state (backend.selectModels). */
  selectable: boolean;
}

export interface SkinVram {
  usedMb: number;
  totalMb: number;
  freeMb: number;
}

export interface SkinLogLine {
  id: number;
  ts: number;
  text: string;
  source: 'engine' | 'server';
}

/** Where openInStudio() can send you. Each reloads into the classic UI for now. */
export type StudioKind = 'library' | 'cover' | 'stem' | 'midi' | 'repaint' | 'settings';

/** A Create intent: the request a shell builds with intentKit() and sends with generateIntent(). */
export interface SkinIntent {
  kind: 'create';
  params: Record<string, unknown>;
  compose: Record<string, unknown>;
  captionSource?: Record<string, unknown>;
}

export type SkinJson = string | number | boolean | null | SkinJson[] | { [key: string]: SkinJson };

/** What createIntent() needs from the app: the shape of ui-next's RealApp. Read it at click time. */
export interface IntentKit {
  resolveGenerationParams(params: Record<string, unknown>, opts: { backendId: string; settings: Record<string, unknown> }): Record<string, unknown>;
  createContentParams(content: Record<string, unknown>, opts: Record<string, unknown>): Record<string, unknown>;
  contentDefaults: Readonly<Record<string, SkinJson>>;
  generationDefaults: Readonly<Record<string, SkinJson>>;
  /** Each loaded backend's declared extensions. */
  extensions: Readonly<Record<string, readonly { key: string; default?: SkinJson }[]>>;
  /** Each loaded backend's longest song in seconds; null when not loaded or unlimited. */
  durationMax: Readonly<Record<string, number | null>>;
  settings: { trigger: Record<string, unknown>; request: Record<string, unknown> };
}

export interface SkinLanguage { code: string; name: string }
export interface SkinOption { value: string; label: string }

/** A Lua plugin (solver, scheduler, guidance or post-process). */
export interface SkinPlugin {
  name: string;
  display: string;
  description: string;
  /** Controls it declares; the host keys them into pluginParams as <name>:<key>. */
  params: readonly { key: string; type: 'slider' | 'select' | 'toggle' | 'text'; label: string; default?: number | string | boolean; min?: number; max?: number; step?: number; options?: readonly SkinOption[] }[];
}
export interface SkinPlugins {
  solvers: readonly SkinPlugin[];
  schedulers: readonly SkinPlugin[];
  guidance: readonly SkinPlugin[];
  postprocess: readonly SkinPlugin[];
}

export interface SkinVstPlugin { uid: string; name: string; vendor: string; path: string }
export interface SkinVstChainEntry extends SkinVstPlugin { enabled: boolean }

/** An adapter file on disk. target is the model it loads into; kind its format (a DiT adapter is always safetensors). */
export interface SkinAdapterFile {
  name: string;
  path: string;
  size: number;
  target: 'dit' | 'lm';
  kind: 'safetensors' | 'peft' | 'lokr';
  /** Trigger word the adapter carries; '' for none. */
  trigger: string;
}
