// backends/yue2/client.ts — typed HTTP client for the engine's /yue2/* family
//
// YuE2 lives INSIDE the same ace-server process as ACE and MiniMax-Music3
// (docs/plans/yue2/06-engine-port-plan.md §7 Endpoints), so this client talks
// to the same base URL aceClient/minimax's client do — there is no second
// engine port. Only the family-scoped endpoints differ:
//
//   GET  /yue2/props            discovery + residency (see the BLOCKING warning)
//   POST /yue2/synth            production generation -> the COMMON shared job id
//   POST /yue2/warm             idempotent pre-load
//   POST /yue2/unload           free YuE2 VRAM (idempotent)
//   POST /yue2/select-model     variant/quant picker
//
// Progress / result / cancel for a YuE2 job go through the SAME shared job
// endpoints ACE and MM3 already use (GET /job?id=, GET /job?id=&result=1,
// POST /job?id=&cancel=1) via aceClient.pollJob / getJobResult / cancelJob —
// per the plan, YuE2 registers NO /yue2/job route of its own (06-engine-port-
// plan.md §7: "A YuE2-specific /yue2/job, /yue2/cancel, or /yue2/result route
// would be new, unnecessary surface — do not add one"). This module therefore
// does not duplicate that machinery; generate.ts calls aceClient directly.
//
// ASSUMPTION (flagged, not settled by either plan doc): end_reason /
// stage_end_reasons and the score.abc / semantic-id artifacts are described
// as "additive result-body keys riding alongside the shared Job struct's
// generic fields" (06-engine-port-plan.md §7). The shared GET /job status
// route today serializes exactly {status, phase, phase_step, phase_total}
// (hot-step-server.cpp:3579) — nothing for arbitrary extra keys yet. This
// client reads end_reason/stage_end_reasons/abc/semantic_ids optimistically
// off that SAME status JSON once status is 'done', typed as optional
// unknown-shaped extras, so it costs nothing today and picks up the fields
// the moment the engine side (queued, not YuE2-specific, per §7 "Queued
// engine-window changes" item 3) starts emitting them. If the engine team
// instead lands a different wire shape for the artifacts, only this file's
// yue2FinalDetail() needs to change.
//
// NOTE on the base URL: aceClient.ts snapshots config.aceServer.url at import
// time (a known latent staleness bug). This module reads it per call instead,
// matching minimax/client.ts's own workaround.

import { config } from '../../../config.js';
import { isEngineSuspended, enginePausedError } from '../../aceEngineProcess.js';
import fs from 'node:fs';
import path from 'node:path';
import { hasLyricLines, type Yue2AlignWord } from './align.js';
import type { Yue2LyricScheduleWire } from './lyricSchedule.js';

const base = () => config.aceServer.url;

/** GET /yue2/props may take an engine-side mutex the same way MM3's does —
 *  never wait on it. 2.5 s, then fall back to the last known-good manifest. */
const TIMEOUT_PROPS = 2_500;
const TIMEOUT_QUICK = 15_000;   // synth submit, warm, unload, select-model
/** An unload or a weight change waits engine-side for every render already on
 *  the NAR lane (#204), each up to a few minutes. Long enough for a full queue. */
/** A uint64 seed, exact: a Number while it is a safe integer, else its decimal string
 *  (JSON.parse/JS arithmetic round past 2^53; the engine takes either form). */
export type Yue2Seed = number | string;
export function yue2Seed(v: unknown): Yue2Seed | undefined {
  if (typeof v === 'number' && Number.isInteger(v) && v >= 0) return Number.isSafeInteger(v) ? v : String(BigInt(v));
  if (typeof v !== 'string' || !/^\d{1,20}$/.test(v)) return undefined;
  const b = BigInt(v);
  return b > 0xFFFFFFFFFFFFFFFFn ? undefined : b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b.toString();
}
export const yue2SeedPlus = (s: Yue2Seed, n: number): Yue2Seed => yue2Seed((BigInt(s) + BigInt(n)).toString())!;

export const TIMEOUT_DRAIN = 30 * 60_000;

// ── Wire shapes (mirrors engine/src/yue2/yue2-server.h, per the port plan) ──

export interface Yue2PropsFile {
  found?: boolean;
  probe_ok?: boolean;
  name?: string;
  bytes?: number;
  error?: string;
  path?: string;
  [k: string]: unknown;
}

/** One installed YuE2 LM variant: a GGUF quant or the CUDA ConvRot checkpoint. */
export interface Yue2VariantFile {
  type: string;
  filename: string;
  bytes: number;
}

export interface Yue2LmVariants {
  available: Yue2VariantFile[];
  selected: string;
  requested: string;
}

/** The NAR LoRA state block of GET /yue2/props (yue2-server.h's props handler).
 *
 *  `requested` is the adapter key the engine was last TOLD to use — the
 *  `<path>@<scale, 4dp>` spelling yue2_adapter_key() builds, `;`-joined for a
 *  stack. `merged` is what is actually baked into the resident weights, which
 *  is empty until the next warm/synth after a selection (the merge happens at
 *  load). A UI showing only one of them lies for exactly that window. */
export interface Yue2PropsAdapter {
  requested?: string;
  merged?: string;
  tensors?: number;
  /** Which half the merged adapters landed on: 'ar', 'nar', or 'ar+nar' when a
   *  stack covers both. AR and NAR share no weights, so both are merge targets
   *  and a bare tensor count reads identically whichever one it patched —
   *  which is exactly what loading the wrong file gets wrong. Absent from
   *  engines older than the AR-family loader. */
  family?: string;
  in_force?: boolean;
  /** Per-adapter breakdown of the same merge, in request order. The fields
   *  above answer "is this model adapted at all"; with an AR slot and a NAR
   *  slot in the picker that stopped being one question, and a combined
   *  'ar+nar' family string cannot say that one of the two landed while the
   *  other is still pending. Absent from engines older than the two-slot
   *  picker. */
  /** rebase_variant: the variant it was trained on when that is not the loaded
   *  one ("base" = the base model); rebase_file: the LM it was re-based onto,
   *  '' when that variant is not installed. */
  entries?: Array<{ path?: string; family?: string; tensors?: number; rebase_variant?: string; rebase_file?: string }>;
}

export interface Yue2Props {
  backend: string;                 // 'yue2'
  model: string;                   // 'YuE2'
  available: boolean;
  loaded: boolean;
  /** OPTIONAL on purpose: engines built before this key existed omit it, and an
   *  omitted key parses as undefined, which is not true — so a reader that
   *  treats it as required reports the backend down forever. index.ts derives
   *  readiness from `available` + the VAE files when it is missing. */
  synth_ready?: boolean;
  models_dir?: string;
  files?: {
    lm?: Yue2PropsFile;
    convrot?: Yue2PropsFile;
    vae_standard?: Yue2PropsFile;
    vae_legacy?: Yue2PropsFile;
    vae_dec2x?: Yue2PropsFile;
    vae_rs_x3?: Yue2PropsFile;
    vae_rs_x3_v2?: Yue2PropsFile;
    vae_rs_x3_v3_1?: Yue2PropsFile;
    vae_rs_x3_v3_2?: Yue2PropsFile;
  };
  variants?: {
    lm?: Yue2LmVariants;
  };
  adapter?: Yue2PropsAdapter;
  vram?: Record<string, number>;
  errors?: string[];
  /** Batch ceilings the engine's request parser enforces; absent on older engines (single track). */
  max_lm_batch?: number;
  max_synth_batch?: number;
  /** Songs per plan_only request ("songs" entries); absent on engines older than 2026-09-28. */
  max_plan_batch?: number;
  /** plan_only + plan_continue + abc plans one section on from a kept score; absent on older engines. */
  plan_continue?: boolean;
  /** plan_follow_tags: one planned section per lyric section tag; absent on older engines. */
  plan_follow_tags?: boolean;
  nar_resident?: boolean;
  /** The checkpoint's sampler defaults per stage (GGUF yue2.sampling.*). */
  sampling?: { plan?: Yue2StageDefaults; semantic?: Yue2StageDefaults };
  [k: string]: unknown;
}

export interface Yue2PropsResult {
  /** null only if /yue2/props has never answered since server start. */
  props: Yue2Props | null;
  /** true when `props` came from the last-known-good cache (probe timed out
   *  or failed), so callers can degrade honestly instead of reporting "down". */
  stale: boolean;
  error?: string;
  fetchedAt: number;
}

/** How hard one adapter pushes, broken out by where in the model it lands.
 *  Mirrors the engine's Yue2LmAdapterScales (engine/src/yue2/yue2-adapter.h)
 *  field for field. Every dial defaults to 1.0 and multiplies independently:
 *  `global` is the master, attn/mlp pick by module kind, and early/mid/late by
 *  which third of the block stack a module sits in. */
export interface Yue2AdapterScales {
  global: number;
  attn: number;
  mlp: number;
  early: number;
  mid: number;
  late: number;
  /** Planner strength: stands in for `global` on the jobs that only write the
   *  score (plan_only), so the AR can plan at one strength and compose at
   *  another. Server-side only, never a dial on the wire. Absent = `global`. */
  plan?: number;
  /** Basin re-base beta, 0 to 1: how far the layers an adapter trained on
   *  another YuE2 variant targets move toward that variant before it merges.
   *  Absent = the engine's 0.75. Ignored for an adapter trained on the loaded
   *  variant. */
  rebase?: number;
}

/** One adapter in a stack, with its own dials. The engine merges AR and NAR
 *  into disjoint tensor sets, so a stack of one AR file and one NAR file is
 *  legal and is the normal case now the picker has a slot for each. */
export interface Yue2AdapterRef {
  /** Absolute path to the .safetensors — the engine opens it as given. */
  path: string;
  scales: Yue2AdapterScales;
}

/** Per-role selection. '' (or omitted) = auto/best-first. Mirrors
 *  mm3SelectModel's shape at YuE2's much smaller (two-part) scale. */
export interface Yue2Selection {
  lm?: string;
  vae_variant?: Yue2VaeVariant;
  /** A NAR LoRA to merge into the LM at load, as an ABSOLUTE path.
   *
   *  The engine opens the path AS GIVEN — yue2-adapter.h resolves it against
   *  nothing, unlike MM3's root-relative adapter references — so a relative
   *  path here means "relative to ace-server's working directory", which is
   *  not a promise anyone should make.
   *
   *  Three states, and the difference between the last two is the point:
   *    undefined (key omitted)  leave whatever the engine has alone
   *    null (or '')             explicitly clear a merged adapter
   *    '<abs path>'             merge this one
   *
   *  A caller that serialises its whole option struct would otherwise clear an
   *  adapter it never meant to touch, which is why yue2_parse_adapter_field
   *  tracks `given` separately from the value. */
  lm_adapter?: string | null | readonly Yue2AdapterRef[];
  /** Merge strength, default 1.0 engine-side. Only sent alongside lm_adapter —
   *  on its own it would change the key the engine compares against and force
   *  a needless teardown. Ignored when lm_adapter is an array: every entry
   *  carries its own dials there. */
  lm_adapter_scale?: number;
}

/** Mirrors yue2_handle_select_model's actual response body
 *  (engine/src/yue2/yue2-server.h) — {selected, vae_variant, lm_type_want,
 *  lm_file, lm_found}, not mm3SelectModel's {changed, lm} shape. */
export interface Yue2SelectModelResult {
  selected: boolean;
  vae_variant: string;
  lm_type_want: string;
  lm_file: string;
  lm_found: boolean;
  /** The adapter key now requested, and the one actually merged right now —
   *  the latter is '' whenever the call itself tore the model down, because
   *  the merge happens on the next warm/synth. Optional: an engine built
   *  before the adapter field existed answers without them. */
  lm_adapter_want?: string;
  lm_adapter_merged?: string;
  error?: string;
}

export interface Yue2WarmRequest {
  lm?: string;
  vae_variant?: Yue2VaeVariant;
}

export interface Yue2UnloadResult {
  unloaded: boolean;
  loaded: boolean;
  freed_bytes?: number;
  freed_mb?: number;
}

/** POST /yue2/synth request body — field names per
 *  docs/plans/yue2/06-engine-port-plan.md §7's request-fields list verbatim
 *  (style/caption, lyrics, cot, abc, seed, cfg_scale, ode_steps, ode_method,
 *  vae_variant, noise_source). `style` is the wire name for what the UI calls
 *  the caption/prompt field. */
export interface Yue2SynthRequest {
  /** The job's model pick (#204), captured when the job was queued. The
   *  engine applies it when the job starts, after renders still on the NAR
   *  lane have finished; a pick equal to the current one costs nothing.
   *  Omitted = render with whatever the engine holds (training callers). */
  lm_type?: string;
  lm_adapter?: Yue2AdapterWire;
  style: string;
  lyrics?: string;
  cot: 'off' | 'melody' | 'full';
  /** Externally-supplied ABC — skips the ABC-stage model call. Not exposed
   *  by the UI in v1; carried here for completeness/API callers. */
  abc?: string;
  /** Stop after the plan stage and return only the ABC score — the score
   *  preview flow. Needs cot melody/full and no `abc` (unless plan_continue). */
  plan_only?: boolean;
  /** With plan_only: `abc` (or every `songs` entry's) is a kept score ending
   *  in the label line of the next section plus its newline. The planner
   *  writes that one section and stops before the next `%` line; the result
   *  abc is the prefix byte-for-byte plus the section, and
   *  stage_end_reasons.plan is section_end, eos or limit_hit.
   *  plan_max_tokens then caps generated tokens only. Engines that support
   *  it report props.plan_continue. */
  plan_continue?: boolean;
  /** Plan one section per lyric section tag, in tag order, each labelled with
   *  the tag's text. Songs without tags plan freely; ignored under
   *  plan_continue. Engines that support it report props.plan_follow_tags. */
  plan_follow_tags?: boolean;
  /** Tempo the planner must write its score at, a whole number to 400. The engine
   *  writes the score's Q: line with it before any note is drawn. */
  plan_bpm?: number;
  /** Stop after the semantic stage: the result body is the raw codec id
   *  stream as a JSON array. No NAR, no VAE. A planner probe for training. */
  semantic_only?: boolean;
  /** Recompose on a composer runaway (semantic stage at its cap): new seed,
   *  up to this many extra tries, before the NAR runs. 0/absent = off. */
  semantic_retries?: number;
  seed?: Yue2Seed;
  /** Optional override; unset = mode-dependent engine default
   *  (1.01 for cot=off, 1.0 otherwise, per protocol.py's own SongRequest). */
  cfg_scale?: number;
  /** Dual guidance: the lyrics' own scale on the music tokens (cfg_scale
   *  then guides the style). Absent = the single blend. */
  cfg_lyrics?: number;
  ode_steps?: number;
  /** NAR midpoint-solver step-level velocity caching (0 = off/default,
   *  every ODE step computed for real; higher = faster, lower quality).
   *  Exposed in the UI as the "NAR Cache Ratio" slider (yue2NarCacheRatio
   *  extension, index.ts). A/B-tested at 0.3/0.5/0.7: 0.5 is the quality
   *  ceiling for full-quality renders, 0.7+ is fine for quick drafts. */
  nar_cache_ratio?: number;
  /** Cap on NAR chunk length in frames (25/s); 0/absent = one reference-size
   *  chunk. yue2NarChunkSeconds in the UI. */
  nar_chunk_frames?: number;
  ode_method?: 'midpoint';
  /** Optional NAR Lua overrides. Absent fields keep the checkpoint's midpoint path. */
  infer_method?: 'md_wasserstein_yue2' | 'md_ancestral_yue2' | 'md_latent_eq_yue2' | 'md_tlie_yue2';
  scheduler?: 'md_ht_scheduler V3' | 'md_plan_aware_yue2' | 'md_plan_loose_yue2' | 'md_plan_overdrive_yue2';
  plugin_params?: Record<string, string | number | boolean>;
  vae_variant?: Yue2VaeVariant;
  /** Validator-only per the plan; never sent by this backend's own mapping. */
  noise_source?: 'native' | 'fixture';
  /** Preview-only semantic frame ceiling; 0 leaves normal generation limits. */
  preview_max_frames?: number;
  /** The codec frame the NAR and VAE start at; the audio covers only [it, end). Section-by-section takes. */
  render_from_frame?: number;
  /** The composer's codec stream, prefilled instead of sampled; with
   *  continue_codec_ids, a prefix the composer resumes from. */
  codec_ids?: number[];
  continue_codec_ids?: boolean;
  /** Songs per request (seeds seed+i), 1..props.max_lm_batch. Omitted at 1. */
  lm_batch_size?: number;
  /** A coalesced batch: one entry per song with its own prompt, score and
   *  seeds; everything else comes from the request. Sets the batch size
   *  (1..props.max_lm_batch) and replaces style/lyrics/abc/seed/noise_seed.
   *  Not combinable with lm_batch_size > 1. Tracks come back song-major. */
  songs?: Array<{ style: string; lyrics?: string; abc?: string; seed?: Yue2Seed; noise_seed?: Yue2Seed; plan_bpm?: number }>;
  /** Noise variations per song (NAR noise seeds noise_seed+j), 1..props.max_synth_batch. Omitted at 1. */
  synth_batch_size?: number;
  /** NAR noise seed; defaults to `seed`. Set from a track's echoed noise_seed to replay one variation. */
  noise_seed?: Yue2Seed;
  /** LM tab: per-stage sampler overrides. Absent = the checkpoint's own
   *  yue2.sampling.<stage>.* value (props.sampling shows them). */
  plan_temperature?: number;
  plan_top_p?: number;
  plan_top_k?: number;
  plan_repetition_penalty?: number;
  plan_penalty_window?: number;
  plan_max_tokens?: number;
  semantic_temperature?: number;
  semantic_top_p?: number;
  semantic_top_k?: number;
  semantic_repetition_penalty?: number;
  semantic_penalty_window?: number;
  semantic_min_tokens?: number;
  semantic_max_tokens?: number;
  /** Not a checkpoint field: drop tokens under this fraction of the top
   *  token's probability after top-p. 0/absent = off. */
  semantic_min_p?: number;
  /** Opt-in refinements of the semantic stage's logit CFG
   *  (engine/src/lm-cfg-extras.h). Absent/0/false = the reference blend. */
  cfg_min_p?: number;
  cfg_logprob?: boolean;
  cfg_rescale?: number;
  /** Source guide for covers (sourceGuide.ts, engine yue2-guide.h). */
  guide_path?: string;
  guide_scale?: number;
  guide_k?: number;
  guide_outside?: number;
  guide_offset_sec?: number;
  guide_allow_end?: boolean;
  guide_schedule?: 'flat' | 'up' | 'down' | 'sin' | 'inv_sin';
  guide_schedule_power?: number;
  guide_lfo?: 'off' | 'sine' | 'triangle' | 'saw' | 'square';
  guide_lfo_period_sec?: number;
  guide_lfo_depth?: number;
  guide_lfo_phase?: number;
  /** Ending controls (semantic stage): stop once P(END) reaches end_threshold;
   *  add end_bias to END's logit from end_bias_from_sec, ramping over
   *  end_bias_ramp_sec. 0 = off. */
  end_threshold?: number;
  end_bias?: number;
  end_bias_from_sec?: number;
  end_bias_ramp_sec?: number;
  /** C6 lyric schedule (lyricSchedule.ts): hide each timed section's lyrics,
   *  and optionally its score lines, from the composer until its first Vocal
   *  note, plus any blind windows (improv bars). Absent = off. Needs abc and
   *  one prompt for the batch; under guidance the negative prompt hides the
   *  same score lines. */
  lyric_schedule?: Yue2LyricScheduleWire;
  /** HOT-Step: name of a registered Lua postprocess plugin to route the VAE
   *  decode through (yue2-pipeline.h's yue2_run_vae_stage hook). Absent/empty =
   *  built-in tiled decode, byte-identical to before this field existed. The
   *  plugin's params arrive via plugin_params using the "pluginName:key" prefix
   *  the engine's shared plugin_params map expects. */
  postprocess_plugin?: string;
}

export interface Yue2StageDefaults {
  temperature: number; top_p: number; top_k: number; repetition_penalty: number;
  penalty_window: number; min_tokens: number; max_tokens: number;
}

/** One track of a batch, as the engine reports it on the status JSON
 *  (`tracks`, part order == multipart part order, song-major). */
export interface Yue2TrackDetail {
  song: number;
  variation: number;
  seed: Yue2Seed;
  noise_seed: Yue2Seed;
  end_reason?: Yue2JobEndReason;
  frames?: number;
  stage_end_reasons?: Partial<Record<'plan' | 'semantic' | 'nar' | 'vae', Yue2StageEndReason>>;
  abc?: string;
  /** The composer's codec stream (raw ids), for resuming it with codec_ids. */
  semantic_ids?: number[];
  /** The codec frame the track's audio starts at (render_from_frame, clamped); 0 or missing: the start. */
  audio_from?: number;
}

export interface Yue2SynthResponse {
  job_id: string;
  id: string;
  seed: number;
  seed_str?: string;
  duration?: number;
  ode_steps?: number;
  nar_cache_ratio?: number;
  cfg_scale?: number;
  cfg_lyrics?: number;
  vae_variant?: string;
  instrumental?: boolean;
  [k: string]: unknown;
}

/** Named per-stage end reason, per §7's Job result contract. */
export type Yue2StageEndReason = 'eos' | 'limit_hit' | 'preview_limit' | 'skipped' | 'section_end';
export type Yue2JobEndReason = 'completed' | 'cancelled' | 'engine_failed' | 'limit_hit' | 'preview_limit' | 'failed';

/** The additive extras this client reads OPTIMISTICALLY off the shared GET
 *  /job status JSON once status is 'done' — see the ASSUMPTION note above. */
export interface Yue2FinalDetail {
  end_reason?: Yue2JobEndReason;
  stage_end_reasons?: Partial<Record<'plan' | 'semantic' | 'nar' | 'vae', Yue2StageEndReason>>;
  /** Human-readable decoded ABC text, if the request went through the
   *  ABC-plan stage (absent when the request supplied `abc` itself). */
  abc?: string;
  /** Raw semantic (codec) id array, if the engine returned it. */
  semantic_ids?: number[];
  /** Per-track detail for a batched render; absent (or one entry) for a single track. */
  tracks?: Yue2TrackDetail[];
}

// ── Helpers ──

async function yue2ErrorMessage(res: Response, endpoint: string): Promise<string> {
  const body = await res.text().catch(() => '');
  let msg = body;
  try {
    const parsed = JSON.parse(body) as { error?: string };
    if (parsed?.error) msg = parsed.error;
  } catch { /* non-JSON body — use it raw */ }
  return `ace-server ${endpoint} failed (${res.status}): ${msg || 'unknown error'}`;
}

async function yue2Post<T>(endpoint: string, body: unknown, timeoutMs: number): Promise<T> {
  const res = await fetch(`${base()}${endpoint}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body ?? {}),
    signal: AbortSignal.timeout(timeoutMs),
  }).catch(err => { if (isEngineSuspended()) throw enginePausedError(); throw err; });
  if (!res.ok) throw new Error(await yue2ErrorMessage(res, `POST ${endpoint}`));
  return await res.json() as T;
}

// ── Props (with last-known-good cache) ──

let lastGoodProps: Yue2Props | null = null;
let lastGoodAt = 0;

async function addInstalledLmGgufs(props: Yue2Props): Promise<void> {
  const root = props.models_dir;
  const lm = props.variants?.lm;
  if (!root || !lm) return;

  // The engine snapshots its catalogue at discovery, but resolves an explicit
  // LM type again when a render switches to it. Include files installed since
  // discovery, using the same names and search order as the engine.
  const known = new Set(lm.available.map(file => file.type));
  for (const dir of [path.join(root, 'yue2'), root]) {
    const names = await fs.promises.readdir(dir).catch(() => []);
    const additions = await Promise.all(names.map(async filename => {
      const type = /^yue2-lm-(.+)\.gguf$/.exec(filename)?.[1];
      if (!type || known.has(type)) return;
      const stat = await fs.promises.stat(path.join(dir, filename)).catch(() => undefined);
      if (stat?.isFile() && stat.size > 0) return { type, filename, bytes: stat.size };
    }));
    for (const file of additions) {
      if (!file) continue;
      lm.available.push(file);
      known.add(file.type);
    }
  }
}

/** GET /yue2/props with a short timeout and a last-known-good fallback — same
 *  contract as mm3Props(): a timeout here almost always means a YuE2
 *  generation is running and holding an engine-side lock, not that the
 *  backend is down. */
export async function yue2Props(timeoutMs = TIMEOUT_PROPS): Promise<Yue2PropsResult> {
  try {
    const res = await fetch(`${base()}/yue2/props`, { signal: AbortSignal.timeout(timeoutMs) });
    if (!res.ok) throw new Error(await yue2ErrorMessage(res, 'GET /yue2/props'));
    const props = await res.json() as Yue2Props;
    await addInstalledLmGgufs(props);
    lastGoodProps = props;
    lastGoodAt = Date.now();
    return { props, stale: false, fetchedAt: lastGoodAt };
  } catch (err: any) {
    return {
      props: lastGoodProps,
      stale: true,
      error: err?.message || String(err),
      fetchedAt: lastGoodAt,
    };
  }
}

/** The cached manifest without touching the engine (never blocks). */
export function yue2PropsCached(): Yue2Props | null {
  return lastGoodProps;
}

/** Recheck disk even with a cached manifest: files can disappear while queued.
 * Older engines may omit probe_ok, name and models_dir; retain their found flag. */
export function yue2AssetReason(props: Yue2Props | null, file: Yue2PropsFile | undefined): string | undefined {
  if (!props || !file) return 'Asset availability could not be verified. Refresh the model list.';
  if (file.found !== true) return 'Not installed. Download it in Model Manager or choose an installed model.';
  if (file.probe_ok === false) return `Metadata probe failed${file.error ? `: ${file.error}` : '.'}`;
  const candidates = file.path ? [file.path] : props.models_dir && file.name
    ? [path.join(props.models_dir, 'yue2', file.name), path.join(props.models_dir, file.name)] : [];
  if (candidates.length && !candidates.some(p => {
    try { const st = fs.statSync(p); return st.isFile() && st.size > 0; } catch { return false; }
  })) return 'Not installed or empty on disk. Download it in Model Manager or choose an installed model.';
  return undefined;
}

/** The engine's VAE variants (YUE2_VAE_VARIANT_NAME in engine/src/yue2/yue2-model.h).
 *  rs-x3 is Ruach Studio's YuE2-VAE-RS x3 decoder (v1); rs-x3-v2, -v3.1 and -v3.2 are its later releases. */
export const YUE2_VAE_VARIANTS = ['standard', 'legacy', 'dec2x', 'rs-x3', 'rs-x3-v2', 'rs-x3-v3.1', 'rs-x3-v3.2'] as const;
export type Yue2VaeVariant = typeof YUE2_VAE_VARIANTS[number];
export const isYue2VaeVariant = (v: unknown): v is Yue2VaeVariant =>
  (YUE2_VAE_VARIANTS as readonly unknown[]).includes(v);
/** The /yue2/props file entry for a variant (`vae_rs_x3` for rs-x3, `vae_rs_x3_v3_1` for rs-x3-v3.1). */
export const yue2VaeFile = (props: Yue2Props | null | undefined, v: Yue2VaeVariant): Yue2PropsFile | undefined =>
  props?.files?.[`vae_${v.replace(/[-.]/g, '_')}` as keyof NonNullable<Yue2Props['files']>];

/** A ConvRot LM type: 'convrot' (the 3B) or '<variant>-convrot' (yue2_<variant>_int8_convrot.safetensors). */
export const yue2IsConvRot = (lm: string): boolean => lm === 'convrot' || lm.endsWith('-convrot');

export type Yue2AssetPick =Pick<Yue2SynthRequest, 'lm_type' | 'plan_only' | 'semantic_only'> & { vae_variant?: string };

/** Validate the captured pick, before planning can spend any GPU time. */
export function yue2ValidateAssets(props: Yue2Props | null, pick: Yue2AssetPick): void {
  const requireAsset = (label: string, file: Yue2PropsFile | undefined) => {
    const reason = yue2AssetReason(props, file);
    if (reason) throw new Error(`Cannot start generation: YuE2 ${label} ${reason.charAt(0).toLowerCase()}${reason.slice(1)}`);
  };
  const lm = pick.lm_type;
  if (lm && yue2IsConvRot(lm)) {
    // ConvRot still uses the GGUF for configuration and tokenization.
    requireAsset('base LM', props?.files?.lm);
    const variant = props?.variants?.lm?.available.find(v => v.type === lm);
    requireAsset('ConvRot LM', props?.variants?.lm?.selected === lm || (lm === 'convrot' && !variant) ? props?.files?.convrot
      : variant ? { found: true, name: variant.filename } : { found: false });
  } else if (lm && props?.variants?.lm) {
    const variant = props.variants.lm.available.find(v => v.type === lm);
    const file = props.variants.lm.selected === lm ? props.files?.lm
      : variant ? { found: true, name: variant.filename } : { found: false };
    requireAsset(`LM (${lm})`, file);
  } else {
    requireAsset('base LM', props?.files?.lm);
  }
  if (!pick.plan_only && !pick.semantic_only) {
    const vae = pick.vae_variant || 'standard';
    if (!isYue2VaeVariant(vae)) {
      throw new Error(`Cannot start generation: unknown YuE2 VAE variant (${vae}). Choose ${YUE2_VAE_VARIANTS.join(', ')}.`);
    }
    requireAsset(`VAE (${vae})`, yue2VaeFile(props, vae));
  }
}

export async function yue2Preflight(pick: Yue2AssetPick): Promise<void> {
  const { props } = await yue2Props();
  yue2ValidateAssets(props, pick);
}

// ── Residency ──

/** POST /yue2/warm — idempotent pre-load (06-engine-port-plan.md §7
 *  Residency: "calling it while already warm is a cheap no-op, never a
 *  double-allocate or a crash"). Soft-fails: warming is an optimization,
 *  never something that should throw out of a capability poll or a
 *  reconciliation pass. */
export async function yue2Warm(sel: Yue2WarmRequest = {}): Promise<{ warm: boolean; [k: string]: unknown } | null> {
  try {
    return await yue2Post('/yue2/warm', sel, TIMEOUT_QUICK);
  } catch {
    return null;
  }
}

/** POST /yue2/unload — free YuE2 weights (lm_resident + vae_resident, per
 *  yue2-model.h §1 — there is no AR-cache-keeping concept to preserve, unlike
 *  MM3's keepArCache). Soft-fails like mm3Unload: VRAM arbitration must never
 *  break a generation or a backend switch. */
export async function yue2Unload(timeoutMs = TIMEOUT_QUICK): Promise<Yue2UnloadResult | null> {
  try {
    const res = await fetch(`${base()}/yue2/unload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!res.ok) return null;
    return await res.json() as Yue2UnloadResult;
  } catch {
    return null;
  }
}

// ── Model selection ──

/** POST /yue2/select-model — choose the LM dtype and the VAE variant.
 *  '' means auto (engine picks best-first). Throws on an unknown
 *  type/variant (400) — a failed model switch must be visible, not
 *  swallowed, matching mm3SelectModel's contract.
 *
 *  Wire field is `lm_type`, not `lm` — matches the engine's
 *  yue2_handle_select_model (engine/src/yue2/yue2-server.h), which reads
 *  `req.lm_type` and otherwise silently keeps lm_type_given false, i.e. a
 *  picked LM would never actually apply.
 *
 *  `lm_adapter` is written into the body ONLY when the caller named one (see
 *  Yue2Selection): sending `null` on every call would clear a merged adapter
 *  every time anyone changed the VAE variant, and the omitted-vs-null
 *  distinction is the whole reason the engine parses the field the way it
 *  does. Changing the adapter set costs a full teardown + lazy reload
 *  engine-side, so a no-op repeat must stay a no-op. */
/** An adapter stack in the engine's `lm_adapter` wire form, shared by
 *  /yue2/select-model and /yue2/synth (yue2_parse_adapter_field). Empty means
 *  clear, spelled as null rather than [] so the engine reads the same
 *  explicit-clear it documents. Order is the caller's and is load-bearing: the
 *  engine renders its change key by walking the list, so a reordered stack
 *  reads as a different one and costs a needless model reload. */
export type Yue2AdapterWire = Array<{
  path: string; scale: number; scale_attn: number; scale_mlp: number;
  scale_early: number; scale_mid: number; scale_late: number; rebase?: number;
}> | null;

export function yue2AdapterWire(stack: readonly Yue2AdapterRef[]): Yue2AdapterWire {
  return stack.length === 0 ? null : stack.map(a => ({
    path: a.path,
    scale: a.scales.global,
    scale_attn: a.scales.attn,
    scale_mlp: a.scales.mlp,
    scale_early: a.scales.early,
    scale_mid: a.scales.mid,
    scale_late: a.scales.late,
    ...(a.scales.rebase === undefined ? {} : { rebase: a.scales.rebase }),
  }));
}

export async function yue2SelectModel(sel: Yue2Selection): Promise<Yue2SelectModelResult> {
  const body: Record<string, unknown> = {
    lm_type: sel.lm ?? '',
    vae_variant: sel.vae_variant ?? '',
  };
  if (sel.lm_adapter !== undefined) {
    if (Array.isArray(sel.lm_adapter)) {
      body.lm_adapter = yue2AdapterWire(sel.lm_adapter);
    } else {
      // '' and null both clear; send null, which is the engine's documented
      // explicit-clear spelling and cannot be mistaken for "auto".
      body.lm_adapter = sel.lm_adapter === null || sel.lm_adapter === '' ? null : sel.lm_adapter;
      if (typeof sel.lm_adapter_scale === 'number' && Number.isFinite(sel.lm_adapter_scale)) {
        body.lm_adapter_scale = sel.lm_adapter_scale;
      }
    }
  }
  return yue2Post<Yue2SelectModelResult>('/yue2/select-model', body, TIMEOUT_QUICK);
}

// ── Generation ──

/** POST /yue2/synth — submit a generation. Returns the COMMON engine job id
 *  from the shared job system (06-engine-port-plan.md §7: "not a YuE2-scoped
 *  id") — progress/result/cancel all go through aceClient's existing
 *  pollJob/getJobResult/cancelJob against that id, unchanged. */
export async function yue2Synth(req: Yue2SynthRequest): Promise<Yue2SynthResponse> {
  const res = await yue2Post<Yue2SynthResponse>('/yue2/synth', req, TIMEOUT_QUICK);
  // The engine answers {"id": ...} (the ACE /synth spelling); MM3's engine sends
  // both spellings. Normalise so callers can rely on job_id.
  if (!res.job_id && res.id) res.job_id = res.id;
  if (!res.job_id) throw new Error('YuE2 /yue2/synth returned no job id');
  return res;
}

/** Best-effort read of the additive end_reason/stage_end_reasons/artifact
 *  extras off the shared GET /job status JSON (see the ASSUMPTION note at the
 *  top of this file). Never throws: an engine build that doesn't populate
 *  these fields yet simply yields an empty object, and every caller already
 *  treats every field here as optional. */
export async function yue2FinalDetail(jobId: string): Promise<Yue2FinalDetail> {
  try {
    const res = await fetch(`${base()}/job?id=${encodeURIComponent(jobId)}`, {
      signal: AbortSignal.timeout(10_000),
    });
    if (!res.ok) return {};
    const detail = await res.json() as Yue2FinalDetail;
    // The engine echoes seeds as decimal strings (a uint64 does not survive JSON.parse as a number).
    for (const t of detail.tracks ?? []) { t.seed = yue2Seed(t.seed) ?? t.seed; t.noise_seed = yue2Seed(t.noise_seed) ?? t.noise_seed; }
    return detail;
  } catch {
    return {};
  }
}

// ── Forced alignment ──

/** POST /yue2/align's result: one span per sung word, `char0`/`char1` being a
 *  half-open CODEPOINT span in the lyrics that were sent. `align.ts` turns
 *  these into the `.lyrics.json` the player reads. */
export interface Yue2AlignResult {
  audio_s: number;
  frames: number;
  model: string;
  words: Yue2AlignWord[];
}

/**
 * POST /yue2/align — force-align a finished render against its own lyrics.
 *
 * multipart/form-data, because the two parts are one binary and one long
 * string and neither belongs in a query: raw-body-plus-query (the /supersep
 * shape) cannot carry a lyric sheet, and base64 in JSON would inflate a
 * four-minute WAV by a third for nothing.
 *
 * `lyrics` MUST be the exact string the render was given — the returned
 * offsets index into it.
 *
 * The timeout is generous on purpose: this is one wav2vec2-large forward over
 * the WHOLE track (the model layer-normalises across its entire input, so it
 * cannot be chunked) plus a CTC Viterbi, and on CPU that is ~100 s per four
 * minutes. It runs once, at the end of a render that already took longer.
 */
export async function yue2Align(
  audio: Buffer, lyrics: string, timeoutMs = 900_000,
): Promise<Yue2AlignResult> {
  // Lyric-free (Instrumental) ranges have nothing to align; the engine would reject them.
  if (!hasLyricLines(lyrics)) return { audio_s: 0, frames: 0, model: '', words: [] };
  const form = new FormData();
  form.append('audio', new Blob([new Uint8Array(audio)], { type: 'audio/wav' }), 'render.wav');
  form.append('lyrics', lyrics);
  const res = await fetch(`${base()}/yue2/align`, {
    method: 'POST',
    body: form,
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(await yue2ErrorMessage(res, 'POST /yue2/align'));
  return await res.json() as Yue2AlignResult;
}

/** Split a `multipart/mixed` body into its raw parts (the engine's batch
 *  result: one WAV per part, no per-part headers worth reading). */
export function splitMultipartMixed(body: Buffer, contentType: string): Buffer[] {
  const m = /boundary=([^;]+)/.exec(contentType);
  if (!m) return [body];
  const boundary = Buffer.from(`--${m[1].trim()}`);
  const parts: Buffer[] = [];
  let pos = body.indexOf(boundary);
  while (pos !== -1) {
    const lineEnd = pos + boundary.length;
    if (body[lineEnd] === 0x2d && body[lineEnd + 1] === 0x2d) break;  // closing "--boundary--"
    const headerEnd = body.indexOf('\r\n\r\n', lineEnd);
    if (headerEnd === -1) break;
    const dataStart = headerEnd + 4;
    const next = body.indexOf(boundary, dataStart);
    if (next === -1) break;
    // Each part's data is followed by "\r\n" before the next boundary line.
    parts.push(body.subarray(dataStart, next - 2));
    pos = next;
  }
  return parts;
}
