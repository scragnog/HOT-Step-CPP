/**
 * backend/types.ts — the backend registry's wire shapes, mirroring
 * server/src/services/backends/types.ts (§4.2).
 *
 * Split out of backendStore.ts so the store module is state and
 * transitions; these are the contract other modules import. Re-exported from
 * the store, so no importer moved. D4's end state is a shared server contract;
 * this is the file-level split, not a second definition.
 */

// ── Types (mirror server/src/services/backends/types.ts — §4.2) ──

export interface BackendInfo {
  id: string;
  displayName: string;
  resourcePool: 'gpu' | 'remote';
  active: boolean;
}

export interface BackendCoreCapabilities {
  /** `auto`: the backend picks the length itself when none is asked for (MM3's
   *  planner LM stops on its own EOS token). Optional because a manifest cached
   *  from a server older than the flag has no such field. */
  duration: { max: number; auto?: boolean; editable?: boolean };
  captionSource?: 'none' | 'mm3-tracks' | 'yue2-dataset';
  /** Omitted means supported for compatibility with older manifests. */
  vocals?: boolean;
  loraTrigger?: boolean;
  bpm: boolean;
  keyscale: boolean;
  /** false hides Create's BPM and Key controls, for a backend that picks both itself and
   *  has no way to take them (Flash's plan). Omitted shows them. */
  bpmKeyControls?: boolean;
  negativePrompt: boolean;
  batch: { max: number };
  seed: boolean;
  // ── Forward-declared optional fields (docs/plans/yue2/01-seam-design.md
  // §4.2) ── typed here so callers get a real type instead of `unknown`
  // through the index signature below. Every field stays OPTIONAL: a
  // manifest from a backend (or an older server) that doesn't set it simply
  // omits it, and nothing may assume presence. None of these are MM3- or
  // YuE2-specific — any backend can declare any of them.
  /** Shape the backend wants its prompt in. `'structured'` = a headed
   *  template (MM3's Structured Caption); `'freeform'` = a plain style +
   *  lyrics prompt (ACE, and YuE2's declared shape). Cosmetic in this slice —
   *  nothing branches on it yet (that's the CreatePanel/MetadataSection wiring
   *  in the doc above, not done here). */
  captionFormat?: 'freeform' | 'structured';
  /** Backend honors a time-signature core param, the same sense `bpm`/
   *  `keyscale` above report support for those two. */
  timeSignature?: boolean;
  /** What this backend's "language" field actually controls: `'vocal'` (sung
   *  language) or `'lyrics'` (the lyrics text's own language). Hint only. */
  languageMeans?: 'vocal' | 'lyrics';
  /** True only when the backend is reachable and ITS OWN weight files
   *  specifically weren't found — never for engine-down or corrupt-file
   *  cases (see GlobalParamBar's models-missing banner). Promoted out of the
   *  index signature below since it's now read generically, not just by MM3. */
  modelsMissing?: boolean;
  /** Paired with `modelsMissing` — a short user-facing explanation (e.g. "both
   *  GGUFs (~24 GB)") shown instead of a generic fallback when present. */
  modelsMissingHint?: string;
  /** Plain-text license line for this backend's weights, e.g. YuE2's "CC
   *  BY-NC 4.0, but the authors have clarified…" notice. Cosmetic only — not
   *  a legal control, just something to surface to the user. */
  license?: string;
  /** Short muted notice to pair with the backend picker — e.g. a weights-
   *  licence reminder with an upstream contact address. Rendered
   *  verbatim by BackendToggle.tsx: never truncated, reworded, or paraphrased. */
  notice?: string;
  // Open — backends may report extra core-ish knobs (mirrors the server-side
  // index signature in backends/types.ts). Nothing here is guaranteed to
  // exist; check with `=== true` / `?.`, never assume presence.
  [key: string]: unknown;
}

export interface BackendFeatureCapabilities {
  /** Backend exposes a selectable model catalogue. Separate from `lm` —
   *  MiniMax-Music3 has selectable weights (a quant ladder) but no ACE-style
   *  LM/CoT stage, and gating the Models cluster on `lm` hid its picker. */
  models: boolean;
  lm: boolean;
  plugins: boolean;
  /** The Lua sampler plugins (solvers, schedulers, guidance) actually RUN on
   *  this backend's denoiser. Distinct from `plugins`, which selects WHICH
   *  Generation dropdown renders — MiniMax-Music3 needs the generic one for its
   *  own knobs while still running the plugins, so it reports
   *  `plugins: false, samplerPlugins: true`. Optional here because a backend
   *  registered by an older server won't send it. */
  samplerPlugins?: boolean;
  /** Full-loop solvers drive their own iteration, so the backend's per-step
   *  blend cannot wrap them (MM3 has seams; SA3 renders in one pass). Present
   *  only on backends that can run them. */
  samplerPluginsOwnsLoop?: boolean;
  adapters: boolean;
  /** The backend exposes runtime LM LoRA adapters (picker + strength dials on
   *  its language/planner stage). Separate from `adapters`, which gates ACE's
   *  DiT adapter stack UI. Optional here because a backend registered by an
   *  older server won't send it. */
  lmAdapters?: boolean;
  /** The LM adapter is ENGINE STATE (POST /api/backends/models, `lmAdapter`
   *  bucket) rather than a per-request parameter — YuE2 merges the delta into
   *  the resident weights at load, so picking one evicts the model instead of
   *  riding along on the next generation. Optional: absent means the
   *  per-request kind (MiniMax-Music3). */
  lmAdapterSelectable?: boolean;
  /** Model-agnostic post stages (VST chain, reference mastering) run for this
   *  backend. Separate from `plugins`, which also gates the ACE-VAE-coupled
   *  stages (PP-VAE re-encode, Spectral Lifter). */
  postProcess: boolean;
  /** StableStep / SA3 refinement is available for this backend's output. */
  stableStep: boolean;
  /** Whisper transcription of the rendered audio (backend-agnostic). */
  whisper: boolean;
  /** LRC timestamps from the model's own generation-time attention. */
  lyricTimestamps: boolean;
  /** The render is force-aligned against its own lyrics afterwards, for a
   *  backend whose model cannot time them itself (YuE2). Opt-in per render —
   *  gp.yue2AlignLyrics. */
  forcedAlignment: boolean;
  cover: boolean;
  /** Audio-to-audio transform without a lead sheet or vocal conditioning. */
  coverAudioTransform?: boolean;
  /** Cover by replaying a reference's encoded codes (MM3 planks). */
  coverCodeForcing?: boolean;
  repaint: boolean;
  lego: boolean;
  extract: boolean;
  streaming: boolean;
  training: boolean;
  midi: boolean;
  stems: boolean;
  understand: boolean;
  conceptSteering: boolean;
}

/** Backend-specific knob schema — rendered generically by PluginControls,
 *  same shape as the Lua plugin param schema (types/pluginTypes.ts). */
/** Which top-bar cluster a declared knob belongs in. Absent means
 *  'generation' — the behaviour before groups existed, and what a manifest
 *  cached from an older server will look like. */
export type BackendExtensionGroup = 'generation' | 'lm' | 'adapter';

export interface BackendExtensionParam {
  key: string;
  /** Top-bar cluster this knob renders in. Optional: older manifests have no
   *  such field and every knob falls back to the Generation panel. */
  group?: BackendExtensionGroup;
  /** Accordion inside the cluster; absent = rendered flat. A section renders where its first knob is declared. */
  section?: string;
  section_hint?: string;
  type: 'slider' | 'select' | 'toggle' | 'text';
  /** text only: render a multi-line box (lead sheets, anything pasted). */
  multiline?: boolean;
  label: string;
  hint?: string;
  transform?: string;
  default?: number | string | boolean;
  min?: number;
  max?: number;
  step?: number;
  options?: { value: string; label: string }[];
  visible_when?: {
    key: string;
    equals?: string;
    not_equals?: string;
    greater_than?: number;
    less_than?: number;
  };
}

export interface BackendCapabilities {
  backend: string;
  up: boolean;
  core: BackendCoreCapabilities;
  features: BackendFeatureCapabilities;
  extensions: BackendExtensionParam[];
  /** Plain-text weights-licence line (e.g. CC BY-NC 4.0 notice); optional, additive. */
  license?: string;
}

/** Backend-shaped model catalogue (GET /api/backends/models). Buckets differ
 *  per backend — ACE reports {lm,dit,vae,embedding} file names, MiniMax-Music3
 *  reports {lm,synth} quant ladders — so consumers render what they are given
 *  rather than branching on backend id. */
export interface BackendModelCatalogue {
  backend: string;
  /** True when the backend holds model choice as engine state and accepts
   *  POST /api/backends/models. False (e.g. ACE) means the picker is owned
   *  elsewhere — per-request model names on generate. */
  selectable: boolean;
  buckets: Record<string, string[]>;
  adapters?: string[];
  lmAdapters?: string[];
  /** Optional per-entry detail for `lmAdapters`, keyed by the same reference
   *  the list carries. `trigger` is the load-bearing one: a YuE2 NAR adapter
   *  does nothing unless its trigger word leads the style prompt. */
  lmAdapterMeta?: Record<
    string,
    {
      label?: string;
      runName?: string;
      trigger?: string;
      triggerInferred?: boolean;
      /** Typed in the Adapters dropdown: the file, its run and its dataset carry none. */
      triggerManual?: boolean;
      rank?: number;
      steps?: number;
      bytes?: number;
      /** HeartMuLa: the adapter carries MLP factors, so its MLP dial does something. */
      mlp?: boolean;
      /** HeartMuLa: the variant the adapter was trained on (its home base for re-base). */
      variant?: string;
      /** YuE2: the LM variant the adapter was trained on; a mismatched home is re-based. */
      home?: string;
      dataset?: string;
      final?: boolean;
      /** Mean of the last 20 logged step losses up to this checkpoint. */
      loss?: number;
      /** Held-out minted_val at this checkpoint's step, AR only. */
      valLoss?: number;
    }
  >;
  /** What is actually in force right now, per bucket. */
  defaults?: Record<string, unknown>;
  /** Optional per-option metadata. A disabledReason prevents selection. */
  meta?: Record<
    string,
    Record<string, { label?: string; bytes?: number; disabledReason?: string }>
  >;
}
