// backends/yue2/index.ts — YuE2 backend
//
// The third registered generation backend (docs/plans/yue2/06-engine-port-
// plan.md §7, docs/plans/yue2/01-seam-design.md §4.2). Thin by design, same
// shape as backends/minimax/index.ts: the heavy lifting is C++/GGML inside
// the SAME ace-server process, so this module is a capability manifest + a
// client wrapper, with the generation path in ./generate.ts.
//
// LICENSE NOTE: YuE2 weights are stamped CC BY-NC 4.0, but on 2026-09-15 the
// upstream authors clarified in a Hugging Face discussion on m-a-p/YuE2-3B
// that individual creators, musicians and researchers may use the model and
// its outputs freely, including commercially — only companies need to buy a
// commercial licence. That is the authors' stated intent, not an amended
// LICENSE file, so the notice names the licence AND attributes the carve-out
// rather than presenting it as licence text. The picker, Model Manager and
// Training Studio all carry it plus the upstream contact
// (gezhang@umich.edu). `license` below is additive on BackendCapabilities so
// the UI has one place to read it from rather than hardcoding the string a
// second time.

import fs from 'fs';
import path from 'path';

import { engineReady } from '../../../engineState.js';
import { isEngineSuspended } from '../../aceEngineProcess.js';
import { getSetting, setSetting } from '../../../db/lireekDb.js';
import { listAllYue2Runs, readSafetensorsMeta, type Yue2AdapterMeta } from '../../training/yue2Runs.js';
import { listAllYue2ArRuns } from '../../training/yue2ArRuns.js';
import { listAllYue2AitkRuns, onYue2AitkSnapshotChange, yue2AitkWeightStamp, type Yue2AitkRunRecord } from '../../training/yue2AitkRuns.js';
import { listDatasets } from '../../training/datasetsRepo.js';
import { yue2AdapterHome, yue2LmVariant } from '../../training/yue2Train.js';
import { yue2AdapterTrigger, setYue2ManualTrigger } from './jointAdapterContext.js';
import { coverScoreChoices, transformCoverScore, type CoverScoreChoices } from './coverScoreTransform.js';
import { EMPTY_COVER_SCORE_ERROR, hasSoundingScore, hasSoundingVocalBar } from './scoreHealth.js';
import { yue2CoverGuide, type Yue2CoverGuide } from './sourceGuide.js';
import { runYue2Generation, yue2FixedSeed } from './generate.js';
import { flashDitOptions } from '../flash/index.js';
import { flashRendersYue2 } from './flashRender.js';
import { yue2Continuation } from './continuation.js';
import {
  yue2Props, yue2PropsCached, yue2SelectModel, yue2Unload, TIMEOUT_DRAIN,
  yue2AssetReason, yue2ValidateAssets, yue2Preflight,
  YUE2_VAE_VARIANTS, isYue2VaeVariant, yue2VaeFile,
} from './client.js';
import type { Yue2AdapterRef, Yue2AdapterScales, Yue2Props, Yue2Selection } from './client.js';
import type {
  EngineBackend,
  BackendCapabilities,
  BackendModels,
  BackendLifecycleStatus,
  GenerationArtifact,
  GenerationContext,
  GenerationOperation,
  GenerationOutcome,
  ResolvedRequest,
} from '../types.js';
import type { GenerationJob } from '../../generation/jobTypes.js';

/** Mirrors capabilities().core.duration.max — the plan/semantic stages end on
 *  their own terminator; this is the most the Max Song Length knob
 *  (yue2MaxMinutes) can ask for. The checkpoint default stays 6 min. */
const YUE2_MAX_DURATION_SEC = 900;

/** CC BY-NC 4.0, with the authors' individual-use carve-out. See the header
 *  note above and the Model Manager entry for the same text. */
export const YUE2_LICENSE_NOTICE =
  "YuE2's weights are licensed CC BY-NC 4.0, but the upstream authors have clarified that "
  + 'individual creators, musicians and researchers may use the model and its outputs freely, '
  + 'including commercially. Only companies need a commercial licence — contact them at '
  + 'gezhang@umich.edu.';

const LM_TYPE_SETTING = 'yue2_lm_type';
const VAE_VARIANT_SETTING = 'yue2_vae_variant';
/** Legacy single-slot keys, from before the picker had an AR slot and a NAR
 *  slot. Read once and migrated into the per-slot keys below, then cleared —
 *  see migrateLegacyAdapterPick. */
const LM_ADAPTER_SETTING = 'yue2_lm_adapter';
const LM_ADAPTER_SCALE_SETTING = 'yue2_lm_adapter_scale';

/** Absolute path to the LoRA merged into each half, '' for none. Absolute
 *  because the engine opens the path as given (yue2-adapter.h) — see
 *  Yue2Selection. The halves are separate settings rather than one list
 *  because they are separate picks: AR and NAR share no weights, an adapter
 *  trained on one is refused on the other, and clearing one must not disturb
 *  the other. */
const SLOT_PATH_SETTING: Record<Yue2LmAdapterKind, string> = {
  ar: 'yue2_lm_adapter_ar',
  nar: 'yue2_lm_adapter_nar',
};
/** That slot's six dials, as one JSON blob rather than six more key names. */
const SLOT_SCALES_SETTING: Record<Yue2LmAdapterKind, string> = {
  ar: 'yue2_lm_adapter_ar_scales',
  nar: 'yue2_lm_adapter_nar_scales',
};

/** A folder the user pointed the picker at, '' for none. Adapters trained on
 *  another machine and copied over are not in this machine's run index, so the
 *  catalogue also scans here — the YuE2 twin of AS1.5's adapter folder. */
const ADAPTER_FOLDER_SETTING = 'yue2_lm_adapter_folder';

/** The order the stack is sent in, load-bearing rather than cosmetic: the
 *  engine builds its change key by walking the list it was given, so the same
 *  two adapters in the other order read as a different request and cost a full
 *  model reload. One order, defined once. */
export const YUE2_ADAPTER_SLOTS: readonly Yue2LmAdapterKind[] = ['ar', 'nar'];

function yue2DefaultScales(kind?: Yue2LmAdapterKind): Yue2AdapterScales {
  return { global: kind === 'ar' ? 0.6 : 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1 };
}

/** A dial value the engine will accept: finite and not negative. Anything else
 *  (a blank field, a stray letter, a setting written by hand) falls back to the
 *  default rather than travelling on to become a silently wrong merge. 0 is
 *  allowed and means "do not adapt this part of the model", which the merge
 *  honours by skipping those tensors. */
function yue2Dial(raw: unknown, fallback: number): number {
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

/** The engine's default basin re-base beta (Yue2LmAdapterScales::rebase). */
export const YUE2_REBASE_DEFAULT = 0.75;

/** A re-base beta the engine accepts: a dial clamped to 0..1. */
function yue2Rebase(raw: unknown): number {
  return Math.min(1, yue2Dial(raw, YUE2_REBASE_DEFAULT));
}

// The LM variant rule (re-base decisions here, the companion in training).
export { yue2LmVariant, yue2AdapterHome };

function yue2ReadScales(kind: Yue2LmAdapterKind): Yue2AdapterScales {
  const base = yue2DefaultScales(kind);
  const raw = getSetting(SLOT_SCALES_SETTING[kind], '');
  if (!raw) return base;
  try {
    const parsed = JSON.parse(raw) as Partial<Record<keyof Yue2AdapterScales, unknown>>;
    return {
      global: yue2Dial(parsed.global, base.global),
      attn: yue2Dial(parsed.attn, base.attn),
      mlp: yue2Dial(parsed.mlp, base.mlp),
      early: yue2Dial(parsed.early, base.early),
      mid: yue2Dial(parsed.mid, base.mid),
      late: yue2Dial(parsed.late, base.late),
      ...(parsed.plan === undefined ? {} : { plan: yue2Dial(parsed.plan, base.global) }),
      ...(parsed.rebase === undefined ? {} : { rebase: yue2Rebase(parsed.rebase) }),
    };
  } catch {
    return base;
  }
}

/** Which half an adapter file trains, from the training-run catalogue. null for
 *  a file the catalogue does not know (a hand-copied export, say) — the
 *  engine's own format gate is the real authority, and this is here only so the
 *  picker can refuse an obviously wrong slot before paying for a reload. */
function yue2AdapterKindOf(ref: string): Yue2LmAdapterKind | null {
  try {
    return yue2LmAdapterCatalogue().meta[path.resolve(ref)]?.kind ?? null;
  } catch {
    return null;
  }
}

let legacyAdapterMigrated = false;

/** Move a pre-two-slot pick into whichever slot it belongs to.
 *
 *  The old setting recorded a path and a strength and never recorded which half
 *  the file trains, so the half is re-derived from the run catalogue. A file the
 *  catalogue no longer knows falls back to NAR, the only thing the single-slot
 *  picker ever called itself.
 *
 *  Runs once per process and writes the result back, so the catalogue scan is
 *  not repeated on every read of the selection. */
function migrateLegacyAdapterPick(): void {
  if (legacyAdapterMigrated) return;
  legacyAdapterMigrated = true;
  const legacy = getSetting(LM_ADAPTER_SETTING, '');
  if (!legacy) return;
  const alreadySplit = YUE2_ADAPTER_SLOTS.some(k => getSetting(SLOT_PATH_SETTING[k], ''));
  if (!alreadySplit) {
    const kind = yue2AdapterKindOf(legacy) ?? 'nar';
    const scales = yue2DefaultScales(kind);
    const legacyScale = getSetting(LM_ADAPTER_SCALE_SETTING, '').trim();
    if (legacyScale) scales.global = yue2Dial(legacyScale, scales.global);
    setSetting(SLOT_PATH_SETTING[kind], legacy);
    setSetting(SLOT_SCALES_SETTING[kind], JSON.stringify(scales));
    console.log(`[Backends] YuE2 adapter pick migrated into the ${kind.toUpperCase()} slot: `
      + path.basename(legacy));
  }
  setSetting(LM_ADAPTER_SETTING, '');
  setSetting(LM_ADAPTER_SCALE_SETTING, '');
}

export interface Yue2PersistedSlot {
  /** '' = base model, nothing merged into this half. */
  path: string;
  scales: Yue2AdapterScales;
}

export interface Yue2PersistedSelection {
  lm: string;
  vae_variant: string;
  adapters: Record<Yue2LmAdapterKind, Yue2PersistedSlot>;
}

/** The persisted selection. '' = auto (engine best-first / standard). */
export function yue2PersistedSelection(): Yue2PersistedSelection {
  migrateLegacyAdapterPick();
  return {
    lm: getSetting(LM_TYPE_SETTING, ''),
    vae_variant: getSetting(VAE_VARIANT_SETTING, ''),
    adapters: {
      ar: { path: getSetting(SLOT_PATH_SETTING.ar, ''), scales: yue2ReadScales('ar') },
      nar: { path: getSetting(SLOT_PATH_SETTING.nar, ''), scales: yue2ReadScales('nar') },
    },
  };
}

/** After a Training Studio cleanup moves a finished run's output directory
 *  (into a `refined/` subfolder), repoint any persisted AR/NAR slot pick that
 *  was pointing inside the old directory, so the loaded adapter selection
 *  survives the move instead of pointing at a path that no longer exists. */
export function yue2RepointPersistedAdapters(oldRoot: string, newRoot: string): void {
  const oldPrefix = path.resolve(oldRoot);
  const newPrefix = path.resolve(newRoot);
  for (const kind of YUE2_ADAPTER_SLOTS) {
    const current = getSetting(SLOT_PATH_SETTING[kind], '');
    if (!current) continue;
    const resolved = path.resolve(current);
    if (resolved === oldPrefix || resolved.startsWith(oldPrefix + path.sep)) {
      setSetting(SLOT_PATH_SETTING[kind], newPrefix + resolved.slice(oldPrefix.length));
    }
  }
}

/** The engine's own key spelling for an adapter set (yue2_adapter_key):
 *  `<path>@<global>,a<attn>,m<mlp>,e<early>,i<mid>,l<late>`, every number to
 *  4dp, `; `-joined for a stack. Built here so the persisted pick can be
 *  compared against what GET /yue2/props reports without guessing at
 *  formatting.
 *
 *  This mirrors the C++ byte for byte and the two have to change together.
 *  Drift does not throw: it makes reconcileSelection believe the engine has
 *  wandered off on every poll, and re-select on every poll with it. */
function yue2AdapterKey(specs: ReadonlyArray<Yue2AdapterRef>, legacy = false): string {
  if (legacy) {
    // An engine built before the group dials renders `<path>@<scale>` and
    // nothing else. Comparing the six-dial spelling against that would read as
    // permanent drift, and reconcileSelection would re-select on every poll
    // forever. Speak the old spelling to an old engine.
    return specs.map(a => `${a.path}@${a.scales.global.toFixed(4)}`).join('; ');
  }
  return specs.map(a => `${a.path}@${a.scales.global.toFixed(4)},a${a.scales.attn.toFixed(4)}`
    + `,m${a.scales.mlp.toFixed(4)},e${a.scales.early.toFixed(4)}`
    + `,i${a.scales.mid.toFixed(4)},l${a.scales.late.toFixed(4)}`
    // The engine writes re-base only off its default, so older keys stay as they were.
    + (a.scales.rebase !== undefined && a.scales.rebase !== YUE2_REBASE_DEFAULT ? `,r${a.scales.rebase.toFixed(4)}` : '')).join('; ');
}

/** Is this engine old enough to predate the group dials?
 *
 *  `synth_ready` and the dials landed in the same build, so its absence is the
 *  marker. On such an engine the extra scale_* fields are parsed and dropped:
 *  the adapter still merges at its master strength, the group dials simply do
 *  nothing until the binary is rebuilt. That is a real limitation and the UI
 *  cannot tell — but silently thrashing the selection every ten seconds on
 *  top of it would be worse. */
function yue2EngineIsPreDials(props: Yue2Props | null): boolean {
  return !!props && typeof props.synth_ready !== 'boolean';
}

/** The stack as the engine should receive it: every slot that holds a usable
 *  file, in YUE2_ADAPTER_SLOTS order. */
export function yue2StackFrom(adapters: Record<Yue2LmAdapterKind, Yue2PersistedSlot>): Yue2AdapterRef[] {
  const out: Yue2AdapterRef[] = [];
  for (const kind of YUE2_ADAPTER_SLOTS) {
    const slot = adapters[kind];
    if (slot.path) out.push({ path: slot.path, scales: slot.scales });
  }
  return out;
}

/** The stack a plan_only job loads: each slot's planner strength in place of
 *  its master. Equal to yue2StackFrom when no slot sets one. A slot planning
 *  at 0 is left out: the engine refuses an adapter that merges no tensors, and
 *  the replan fallback would then plan at the master strength instead. */
export function yue2PlanStackFrom(adapters: Record<Yue2LmAdapterKind, Yue2PersistedSlot>): Yue2AdapterRef[] {
  return yue2StackFrom(adapters)
    .map(a => ({ ...a, scales: { ...a.scales, global: a.scales.plan ?? a.scales.global } }))
    .filter(a => a.scales.global !== 0);
}

/** Does planning need its own load? Only when some slot's planner strength
 *  differs from its master. */
export function yue2PlanScaleDiffers(adapters: Record<Yue2LmAdapterKind, Yue2PersistedSlot>): boolean {
  return yue2StackFrom(adapters).some(a => a.scales.plan !== undefined && a.scales.plan !== a.scales.global);
}

/** An adapter reference the engine can actually open, or null.
 *
 *  Deliberately NOT confined to the training root: a hand-trained or copied
 *  adapter anywhere on disk is a legitimate pick, and the reference comes from
 *  the local user either way. What is refused is a reference that would fail
 *  silently later — a relative path (the engine would resolve it against
 *  ace-server's working directory, which is nobody's intent), a missing file,
 *  or something that is not a .safetensors. A bad path must fail the pick, not
 *  the next generation. */
function resolveYue2Adapter(ref: string): string | null {
  const trimmed = ref.trim();
  if (!trimmed) return null;
  if (!path.isAbsolute(trimmed)) return null;
  if (!/\.safetensors$/i.test(trimmed)) return null;
  try {
    if (!fs.statSync(trimmed).isFile()) return null;
  } catch {
    return null;
  }
  return path.normalize(trimmed);
}

const YUE2_OPERATIONS: readonly GenerationOperation[] = ['text2music'];

function firstText(submission: Readonly<Record<string, unknown>>, keys: string[]): string {
  for (const key of keys) {
    const value = submission[key];
    if (typeof value === 'string' && value) return value;
  }
  return '';
}

/** Cover provenance keeps the source, reviewed score and render choices;
 *  the transformed ABC travels on the existing `yue2Abc` field (#181). */
export interface Yue2CoverSubmission extends Partial<CoverScoreChoices> {
  /** Opaque identity of the source recording (a song id, an upload id —
   *  whatever the submitter has); required so provenance is never blank. */
  sourceId?: string;
  /** MusicXML scores have no source recording. Absent means the legacy audio path. */
  sourceKind?: 'audio' | 'musicxml';
  /** Optional human-readable label for logs and metadata. */
  sourceLabel?: string;
  /** Reviewed full score, retained beside the score actually rendered. */
  fullScore?: string;
  /** The rendered score before Free tempo removed its Q: lines (tempo clock only). */
  clockScore?: string;
  /** Set at submission when Ins supplies the missing vocal melody. */
  melodyFromInstrument?: true;
  /** Follow source: steer the composer with the source recording itself
   *  (sourceGuide.ts). Absent = the score alone, as before. */
  guide?: Yue2CoverGuide;
}

/** Reads the same `yue2Cover` shape back out of envelope.options.yue2 (the
 *  captured copy) as out of a live submission — the field layout is
 *  identical, only the source differs. Shared so a render's provenance read
 *  can never drift from what submit-time validation accepted. */
export function yue2CoverFromSubmission(submission: Readonly<Record<string, unknown>>): Yue2CoverSubmission | undefined {
  const raw = submission.yue2Cover;
  // Only a genuinely ABSENT marker means "not a cover". Anything else present
  // (true, a string, an array, ...) is a malformed cover attempt and must
  // fail the submit — silently treating it as "no marker" would let a
  // malformed cover render as an ordinary generation with its score dropped,
  // exactly what this marker exists to prevent.
  if (raw === undefined || raw === null) return undefined;
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    throw new Error('yue2Cover must be an object with a sourceId when supplied.');
  }
  const r = raw as Record<string, unknown>;
  const sourceKind = r.sourceKind === undefined ? 'audio' : r.sourceKind;
  if (sourceKind !== 'audio' && sourceKind !== 'musicxml') throw new Error('yue2Cover.sourceKind must be audio or musicxml.');
  const sourceId = typeof r.sourceId === 'string' ? r.sourceId.trim() : '';
  if (sourceKind === 'audio' && !sourceId) throw new Error('A cover job needs yue2Cover.sourceId identifying the source recording.');
  if (sourceKind === 'musicxml' && sourceId) throw new Error('MusicXML covers cannot also name a source recording.');
  const sourceLabel = typeof r.sourceLabel === 'string' && r.sourceLabel.trim() ? r.sourceLabel.trim() : undefined;
  const rawChoices = Object.fromEntries(
    (['voices', 'keepChords', 'tempo', 'key', 'keyShift', 'cfgScale'] as const)
      .filter(key => r[key] !== undefined).map(key => [key, r[key]]));
  // Validate marker fields even when this reads an older captured envelope.
  coverScoreChoices(rawChoices as Partial<CoverScoreChoices>);
  const fullScore = typeof r.fullScore === 'string' ? r.fullScore : undefined;
  const clockScore = typeof r.clockScore === 'string' ? r.clockScore : undefined;
  const guide = yue2CoverGuide(r.guide);
  if (guide && sourceKind === 'musicxml') throw new Error('Follow source needs a source recording; a MusicXML cover has none.');
  return { ...(sourceId ? { sourceId } : {}), ...(sourceKind === 'musicxml' ? { sourceKind } : {}),
    ...(sourceLabel ? { sourceLabel } : {}),
    ...rawChoices as Partial<CoverScoreChoices>,
    ...(fullScore !== undefined ? { fullScore } : {}),
    ...(clockScore !== undefined ? { clockScore } : {}),
    ...(r.melodyFromInstrument === true ? { melodyFromInstrument: true as const } : {}),
    ...(guide ? { guide } : {}) };
}

/** The persisted selection a cover job's pick is resolved against: same LM
 *  and VAE default, but both adapter slots forced empty. Pure (no DB read)
 *  so the "base mode clears, an explicit pick still wins" contract is
 *  testable without touching persisted settings. */
export function yue2CoverPickBase(persisted: Yue2PersistedSelection): Yue2PersistedSelection {
  const empty = { path: '', scales: yue2DefaultScales() };
  return { ...persisted, adapters: { ar: empty, nar: empty } };
}

/** Use the instrument melody when the approved cover has no sounding Vocal. */
export function coverInstrumentMelody(abc: string): string {
  if (hasSoundingVocalBar(abc) || !/^V:\s*Ins\b/im.test(abc)) return abc;
  const swapped = abc.replace(/^(V:\s*)(Vocal|Vocals|Ins)\b([^\r\n]*)/gim,
    (_line, prefix: string, id: string, attrs: string) => {
      const instrument = /^ins$/i.test(id);
      const renamed = attrs.replace(/(name|snm)="[^"]*"/gi, (field: string, key: string) =>
        `${key}="${instrument ? (key.toLowerCase() === 'name' ? 'Vocal Melody' : 'Vocal') : (key.toLowerCase() === 'name' ? 'Ins Melody' : 'Inst.')}"`);
      return `${prefix}${instrument ? 'Vocal' : 'Ins'}${renamed}`;
    });
  return hasSoundingVocalBar(swapped) ? swapped : abc;
}

/** Pure descriptive snapshot. The live mapper remains mapYue2Params(). */
function resolveRequest(submission: Readonly<Record<string, unknown>>): ResolvedRequest {
  const instrumental = typeof submission.instrumental === 'boolean'
    ? submission.instrumental : undefined;
  // generate.ts renders instrumental when flagged or when there are no lyrics.
  const instrumentalRender = instrumental === true
    || !(typeof submission.lyrics === 'string' && submission.lyrics);
  const soundingFor = (abc: string) => instrumentalRender ? hasSoundingScore(abc) : hasSoundingVocalBar(abc, true);
  const cover = yue2CoverFromSubmission(submission);
  const continuation = yue2Continuation(submission.yue2Continuation);
  if (continuation && (cover || submission.yue2Build)) throw new Error('Continuation cannot be combined with a cover or a build session.');
  if (cover?.sourceKind === 'musicxml' && submission.sourceAudioUrl) {
    throw new Error('MusicXML covers cannot also supply source audio.');
  }
  let coverAbc: string | undefined;
  if (cover) {
    // A cover IS its approved score; rendering a plain text2music job instead
    // (planning a fresh one, or silently dropping the score under cot=off —
    // generate.ts's existing drop-with-note behaviour) would throw the
    // melody away without telling anyone. Reject at submit instead.
    const cotRaw = typeof submission.yue2Cot === 'string' ? submission.yue2Cot : 'full';
    if (cotRaw === 'off') {
      throw new Error('A cover needs Chain of Thought set to melody or full — "off" has no plan '
        + 'stage to render the approved score from.');
    }
    const abc = typeof submission.yue2Abc === 'string' ? submission.yue2Abc.trim() : '';
    if (!abc) {
      throw new Error('A cover needs an approved lead sheet (yue2Abc) — none was supplied.');
    }
    coverAbc = instrumentalRender ? abc : coverInstrumentMelody(abc);
    if (!soundingFor(coverAbc)) throw new Error(EMPTY_COVER_SCORE_ERROR);
  }
  const options: Record<string, unknown> = {};
  for (const key of Object.keys(submission)) {
    if (key.startsWith('yue2')) options[key] = submission[key];
  }
  if (continuation) options.yue2Continuation = continuation;
  if (![undefined, 'yue2', 'flash'].includes(submission.yue2Renderer as string | undefined)) throw new Error('YuE2 renderer must be yue2 or flash');
  if (flashRendersYue2(submission)) options.yue2Flash = flashDitOptions(submission.yue2Flash);
  if (cover && coverAbc) {
    const choices = coverScoreChoices(cover);
    // `choices` spreads the raw cover, so a resubmitted cover carries its old clockScore: drop it, recompute below.
    const { clockScore: _staleClock, ...pickedChoices } = choices as typeof choices & { clockScore?: string };
    const score = transformCoverScore(coverAbc, choices);
    // Dropping the instrumental voices can leave nothing to sing.
    if (!soundingFor(score.renderedAbc)) throw new Error(EMPTY_COVER_SCORE_ERROR);
    options.yue2Cover = { ...(cover.sourceId ? { sourceId: cover.sourceId } : {}),
      ...(cover.sourceKind ? { sourceKind: cover.sourceKind } : {}),
      ...(cover.sourceLabel ? { sourceLabel: cover.sourceLabel } : {}),
      ...pickedChoices, ...(choices.tempo === 'free' ? { clockScore: score.clockScore } : {}), fullScore: typeof submission.yue2Abc === 'string' ? submission.yue2Abc.trim() : score.fullScore,
      ...(coverAbc !== (submission.yue2Abc as string).trim() ? { melodyFromInstrument: true as const } : {}), ...(cover.guide ? { guide: cover.guide } : {}) } satisfies Yue2CoverSubmission;
    options.yue2Abc = score.renderedAbc;
    options.yue2CfgScale = choices.cfgScale;
  }
  const common = {
    caption: firstText(submission, ['prompt', 'songDescription', 'caption', 'style']),
    lyrics: instrumental === true ? '' : typeof submission.lyrics === 'string' ? submission.lyrics : '',
    ...(instrumental === undefined ? {} : { instrumental }),
    ...(typeof submission.seed === 'number' && Number.isFinite(submission.seed) ? { seed: submission.seed } : {}),
    ...(typeof submission.randomSeed === 'boolean' ? { randomSeed: submission.randomSeed } : {}),
    ...(typeof submission.title === 'string' ? { title: submission.title } : {}),
  };
  // The job's pick, resolved once here at submit (#204): the persisted default
  // overlaid with the job's own yue2Pick. Everything downstream reads it back
  // from envelope.models (yue2PickFromModels), never the live picker.
  //
  // A cover job is the one exception to "no pick = persisted default": base
  // mode (no pair explicitly chosen) must render with NO adapters, not
  // whatever the picker happens to have loaded at submit time — a cover
  // should sound like the model the user asked for, not a silently-inherited
  // pick meant for ordinary generation. An explicit yue2Pick on the cover
  // submission still wins (resolveSlots), same as any other job.
  const picked = yue2ResolvePick(submission, cover ? yue2CoverPickBase(yue2PersistedSelection()) : undefined);
  const manifest = yue2PropsCached();
  if (manifest) yue2ValidateAssets(manifest, { lm_type: picked.lm, vae_variant: picked.vae_variant });
  // BackendModelSelection is string-valued, so the dials are stringified rather
  // than dropped: the snapshot records what the request was resolved against,
  // and how hard each merged adapter pushed is part of that. A slot holding
  // nothing contributes nothing.
  const pickedModels: Record<string, string> = { lm: picked.lm, vae_variant: picked.vae_variant };
  for (const kind of YUE2_ADAPTER_SLOTS) {
    const slot = picked.adapters[kind];
    if (!slot.path) continue;
    pickedModels[`lm_adapter_${kind}`] = slot.path;
    pickedModels[`lm_adapter_${kind}_scale`] = String(slot.scales.global);
    pickedModels[`lm_adapter_${kind}_scale_attn`] = String(slot.scales.attn);
    pickedModels[`lm_adapter_${kind}_scale_mlp`] = String(slot.scales.mlp);
    pickedModels[`lm_adapter_${kind}_scale_early`] = String(slot.scales.early);
    pickedModels[`lm_adapter_${kind}_scale_mid`] = String(slot.scales.mid);
    pickedModels[`lm_adapter_${kind}_scale_late`] = String(slot.scales.late);
    if (slot.scales.plan !== undefined) pickedModels[`lm_adapter_${kind}_scale_plan`] = String(slot.scales.plan);
    if (slot.scales.rebase !== undefined) pickedModels[`lm_adapter_${kind}_rebase`] = String(slot.scales.rebase);
  }
  return {
    operation: 'text2music',
    common,
    models: pickedModels,
    options,
    // Render failures are not retried (failYue2Job); what reaches a retry (manifest,
    // eviction, the lane) does not depend on the seed, so a fixed one is kept.
    policy: { retry: { maxAttempts: 2, reseedOnRetry: !yue2FixedSeed(submission) } },
  };
}

function outcomeFromJob(job: GenerationJob): GenerationOutcome {
  const result = job.result;
  const artifacts: GenerationArtifact[] = (result?.audioUrls ?? []).map((url, trackIndex) => ({
    kind: 'audio', trackIndex, url,
  }));
  (result?.masteredAudioUrls ?? []).forEach((url, trackIndex) => {
    if (url) artifacts.push({ kind: 'mastered', trackIndex, url });
  });
  return {
    endReason: job.status === 'succeeded' ? 'completed' : job.status === 'cancelled' ? 'cancelled' : 'failed',
    stages: result?.timing ?? [],
    artifacts,
    songIds: result?.songIds ?? [],
    result,
    error: job.error,
  };
}

/** Is the engine in a state where POST /yue2/synth would get as far as loading
 *  weights?
 *
 *  The engine answers this directly with `synth_ready`, and that is the signal
 *  to prefer. But engines built before that key existed simply omit it, and an
 *  omitted key is undefined, and undefined is not true — so reading it alone
 *  reports this backend permanently down on an older binary. That is not a
 *  cosmetic lie: the UI refuses to cache a down manifest (issue #153), so
 *  every cluster in the top bar falls back to ACE's controls for the whole
 *  session, which is exactly how this surfaced.
 *
 *  So: trust the key when the engine sends one, and otherwise derive the same
 *  answer from the file probe it has always sent — the LM found and parsed,
 *  plus at least one VAE variant the same. Same definition, one build older. */
function yue2SynthReady(props: Yue2Props | null): boolean {
  if (!props) return false;
  if (typeof props.synth_ready === 'boolean') return props.synth_ready;
  const vaeOk = props.files?.vae_standard?.found === true || props.files?.vae_legacy?.found === true;
  return props.available === true && vaeOk;
}

function status(): BackendLifecycleStatus {
  if (isEngineSuspended()) return 'suspended';
  if (!engineReady) return 'down';
  return yue2SynthReady(yue2PropsCached()) ? 'ready' : 'down';
}

async function capabilities(): Promise<BackendCapabilities> {
  const { props, stale } = await yue2Props();
  // No selection replay here any more (#204): every job carries its own pick
  // and the engine applies it when the job starts, so the engine's resident
  // pick is whatever the last job used. Replaying the picker's default between
  // queued jobs would tear the model down only for the next job to reload its
  // own. restoreYue2Selection still replays once at engine start.
  const synthReady = yue2SynthReady(props ?? null);
  const up = engineReady && !isEngineSuspended() && synthReady;

  // modelsMissing: honest, narrower than `!up` — true only when the engine
  // is reachable but the weight files themselves weren't found. Fail open
  // (false) on a stale/never-fetched manifest, same contract as MM3's own.
  const modelsMissing = !stale && props != null && !synthReady &&
    (props.files?.lm?.found === false
      || (props.files?.vae_standard?.found === false && props.files?.vae_legacy?.found === false));

  // Checkpoint sampler defaults for the LM tab (absent on older engines).
  const sd = (stage: 'plan' | 'semantic', field: keyof NonNullable<NonNullable<Yue2Props['sampling']>['plan']>, fallback: number): number => {
    const v = props?.sampling?.[stage]?.[field];
    return typeof v === 'number' && Number.isFinite(v) ? Math.round(v * 1000) / 1000 : fallback;
  };

  return {
    backend: 'yue2',
    up,
    core: {
      // auto: the AR plan/semantic stages end on their own terminator; a
      // requested length has no wire slot at all (see generate.ts's duration
      // note), so `editable: false` hides the UI control the same way MM3's
      // does.
      duration: { max: YUE2_MAX_DURATION_SEC, auto: true, editable: false },
      // No wire field, but not absent either: both are composed into the
      // style sentence's trained "<genre>, <bpm> BPM, key of <key>." tail
      // (generate.ts, yue2StyleForAdapter). Reported true because the values
      // reach the model.
      bpm: true,
      keyscale: true,
      negativePrompt: false,
      // Songs per request; the engine decodes them in lockstep (doc 30 #6).
      // Older engines never report the cap and render one track.
      batch: { max: Math.max(1, Number(props?.max_lm_batch) || 1) },
      seed: true,
      captionFormat: 'freeform',
      captionSource: 'yue2-dataset',
      timeSignature: false,
      languageMeans: 'lyrics',
      modelsMissing,
      modelsMissingHint: 'yue2-lm + yue2-vae GGUFs (~8 GB)',
      propsStale: stale,
    },
    features: {
      models: true,
      lm: false,
      plugins: false,
      samplerPlugins: false,
      adapters: false,
      // AR and NAR LoRAs trained by the Training Studio, merged at load. Not
      // ACE's DiT stack (no masking, no runtime mode, no per-request delta) —
      // hence lmAdapters and not `adapters`. There ARE group scales now, one
      // set per half.
      lmAdapters: true,
      // ...and held as ENGINE STATE: the delta is baked into the resident
      // weights, so the pick is a POST that evicts the model rather than a
      // field on the next generation request.
      lmAdapterSelectable: true,
      postProcess: true,
      stableStep: true,
      whisper: true,
      // YuE2's DiT (the NAR/flow stack) has no lyric cross-attention or
      // decode-alignment head — no route to per-line timestamps DURING a
      // render, the way ACE reads its own attention.
      lyricTimestamps: false,
      // It gets them afterwards instead, from the MMS_FA forced aligner that
      // upstream itself uses for lyric-cursor prep (POST /yue2/align). Needs
      // mms-fa-f32.gguf from the Model Manager; the engine says so by name
      // when it is missing.
      forcedAlignment: true,
      cover: true,
      repaint: false,
      lego: false,
      extract: false,
      streaming: true,
      training: false,
      midi: false,
      stems: false,
      understand: false,
      conceptSteering: false,
      captionDatasetSource: false,
      timbreReference: false,
    },
    license: YUE2_LICENSE_NOTICE,
    extensions: [
      // ── LM tab (group 'lm') ─────────────────────────────────────────────
      // Defaults are the checkpoint's own (props.sampling); the UI sends
      // nothing for an untouched control, so the engine keeps its GGUF value.
      {
        key: 'yue2PlanTemperature', group: 'lm', section: 'Planner (lead sheet)',
        section_hint: "The first stage: writes the song's lead sheet (structure, chords, melody) as ABC notation before any audio exists. Only runs with Chain of Thought melody or full. These knobs shape how adventurous or conservative that score is.",
        type: 'slider', label: 'Plan Temperature',
        hint: 'Sampling temperature for the lead-sheet (ABC) planner. The checkpoint ships '
            + `${sd('plan', 'temperature', 0.7)}. Lower = safer, more conventional scores.`,
        default: sd('plan', 'temperature', 0.7), min: 0.1, max: 2, step: 0.05,
      },
      {
        key: 'yue2PlanTopP', group: 'lm', section: 'Planner (lead sheet)', type: 'slider', label: 'Plan Top-P',
        hint: `Nucleus mass kept when sampling the score. Checkpoint: ${sd('plan', 'top_p', 0.9)}.`,
        default: sd('plan', 'top_p', 0.9), min: 0.5, max: 1, step: 0.01,
      },
      {
        key: 'yue2PlanTopK', group: 'lm', section: 'Planner (lead sheet)', type: 'slider', label: 'Plan Top-K',
        hint: `Candidates kept per score token. Checkpoint: ${sd('plan', 'top_k', 30)}.`,
        default: sd('plan', 'top_k', 30), min: 1, max: 500, step: 1,
      },
      {
        key: 'yue2PlanRepPenalty', group: 'lm', section: 'Planner (lead sheet)', type: 'slider', label: 'Plan Repetition Penalty',
        hint: 'Frequency penalty over the recent score window; breaks bars that repeat verbatim. '
            + `1.0 = off. Checkpoint: ${sd('plan', 'repetition_penalty', 1.005)}.`,
        default: sd('plan', 'repetition_penalty', 1.005), min: 1, max: 1.5, step: 0.005,
      },
      {
        key: 'yue2PlanRepWindow', group: 'lm', section: 'Planner (lead sheet)', type: 'slider', label: 'Plan Repetition Window',
        hint: `How many recent score tokens the penalty counts. Checkpoint: ${sd('plan', 'penalty_window', 100)}.`,
        default: sd('plan', 'penalty_window', 100), min: 0, max: 2000, step: 10,
      },
      {
        key: 'yue2PlanMaxTokens', group: 'lm', section: 'Planner (lead sheet)', type: 'slider', label: 'Plan Max Tokens',
        hint: 'Cap on the lead sheet\'s length in tokens; a plan that hits it reports limit_hit. '
            + `Checkpoint: ${sd('plan', 'max_tokens', 4096)}.`,
        default: sd('plan', 'max_tokens', 4096), min: 256, max: 4096, step: 64,
      },
      {
        key: 'yue2SemTemperature', group: 'lm', section: 'Composer (song)',
        section_hint: 'The second stage: turns the lead sheet, style and lyrics into the codec frames the song is rendered from (25 per second) and decides where it ends. Sampling knobs plus the ending controls live here.', type: 'slider', label: 'Composer Temperature',
        hint: 'Sampling temperature for the codec (semantic) stage that writes the song itself. '
            + `Checkpoint: ${sd('semantic', 'temperature', 1.0)}.`,
        default: sd('semantic', 'temperature', 1.0), min: 0.1, max: 2, step: 0.05,
      },
      {
        key: 'yue2SemTopP', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Top-P',
        hint: `Nucleus mass kept per codec frame. Checkpoint: ${sd('semantic', 'top_p', 0.95)}.`,
        default: sd('semantic', 'top_p', 0.95), min: 0.5, max: 1, step: 0.01,
      },
      {
        key: 'yue2SemTopK', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Top-K',
        hint: `Candidates kept per codec frame. 0 = unlimited. Checkpoint: ${sd('semantic', 'top_k', 100)}. `
            + 'Unlimited with Composer Temperature above 1.0 breaks the song; the server clamps temperature to 1.0 in that case.',
        default: sd('semantic', 'top_k', 100), min: 0, max: 500, step: 1,
      },
      {
        key: 'yue2SemRepPenalty', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Repetition Penalty',
        hint: 'Frequency penalty over recent codec frames — the "same bar forever" guard. '
            + `1.0 = off. Checkpoint: ${sd('semantic', 'repetition_penalty', 1.2)}.`,
        default: sd('semantic', 'repetition_penalty', 1.2), min: 1, max: 2, step: 0.005,
      },
      {
        key: 'yue2SemRepWindow', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Repetition Window',
        hint: `Recent codec frames the penalty counts (25 per second). Checkpoint: ${sd('semantic', 'penalty_window', 50)}.`,
        default: sd('semantic', 'penalty_window', 50), min: 0, max: 2000, step: 10,
      },
      {
        key: 'yue2SemMinTokens', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Min Frames',
        hint: `END is blocked before this many codec frames (25 per second). Checkpoint: ${sd('semantic', 'min_tokens', 200)}.`,
        default: sd('semantic', 'min_tokens', 200), min: 0, max: 3000, step: 25,
      },
      {
        key: 'yue2SemMinP', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'Composer Min-P',
        hint: 'After Top-P, drop every codec frame candidate whose probability is under this fraction of the '
            + 'top candidate\'s. Trims the long tail that produces stray noises without flattening the '
            + 'choice the way a lower Top-K does. 0 = off (the checkpoint has no min-p).',
        default: 0, min: 0, max: 0.5, step: 0.01,
      },
      {
        key: 'yue2CfgMinP', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'CFG Plausibility',
        hint: 'Apply CFG only to candidates the conditioned pass itself gives at least this fraction of its '
            + 'top probability; the rest keep their unguided value, so guidance cannot promote tokens the model '
            + 'thinks are implausible. 0 = off. Only matters when CFG is not 1 (Chain of Thought off, or a set CFG Scale).',
        default: 0, min: 0, max: 0.5, step: 0.01,
      },
      {
        key: 'yue2CfgLogprob', group: 'lm', section: 'Composer (song)', type: 'toggle', label: 'CFG in Log-Probabilities',
        hint: 'Blend the conditioned and unconditioned passes after normalising each to log-probabilities, '
            + 'instead of on raw logits. Off = the reference blend.',
        default: false,
      },
      {
        key: 'yue2CfgRescale', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'CFG Rescale',
        hint: 'Pull the guided distribution\'s spread back toward the conditioned pass\'s, so a high CFG Scale '
            + 'changes which frames win without sharpening or flattening the whole distribution. 0 = off.',
        default: 0, min: 0, max: 1, step: 0.05,
      },
      {
        key: 'yue2EndThreshold', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'End Threshold',
        hint: 'Stop the song once the sampler puts at least this much probability on END, instead of '
            + 'waiting for END to win the draw. 0 = off. Useful with adapters that reach their ending '
            + 'and then drone on (measured on the 2026-09-14 adapter ladders).',
        default: 0, min: 0, max: 1, step: 0.01,
      },
      {
        key: 'yue2EndBias', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'End Bias',
        hint: 'Added to END\'s logit before sampling, from End Bias From onwards, ramping to full '
            + 'strength over End Bias Ramp. 0 = off. Positive nudges songs to finish; negative holds them open.',
        default: 0, min: -20, max: 20, step: 0.5,
      },
      {
        key: 'yue2EndBiasFrom', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'End Bias From (s)',
        hint: 'Seconds of song before the bias starts applying.',
        default: 0, min: 0, max: YUE2_MAX_DURATION_SEC, step: 5,
        visible_when: { key: 'yue2EndBias', not_equals: '0' },
      },
      {
        key: 'yue2EndBiasRamp', group: 'lm', section: 'Composer (song)', type: 'slider', label: 'End Bias Ramp (s)',
        hint: 'Seconds over which the bias ramps from 0 to full strength.',
        default: 0, min: 0, max: 120, step: 5,
        visible_when: { key: 'yue2EndBias', not_equals: '0' },
      },
      {
        key: 'yue2MaxMinutes',
        type: 'slider',
        label: 'Max Song Length (min)',
        hint: 'The longest the composer may run before the song is cut off. The model still ends '
            + 'the song on its own when the lyrics and lead sheet are done, so this is a ceiling, not '
            + 'a target. 6 minutes is the checkpoint default. Up to 15 minutes fits the model context '
            + 'only with a short prompt: long lyrics or a dense lead sheet shorten the budget, and the '
            + 'log says by how much. Longer songs take longer and need more VRAM, most of all with '
            + 'several songs per batch.',
        default: Math.round(sd('semantic', 'max_tokens', 9000) / 25 / 60 * 2) / 2,
        min: 1,
        max: YUE2_MAX_DURATION_SEC / 60,
        step: 0.5,
      },
      {
        key: 'yue2Cot',
        type: 'select',
        label: 'Chain of Thought',
        hint: 'How much of the song structure the planner writes out before generating audio. '
            + '"full" is the reference default. "off" skips the lead sheet, but is NOT the fast '
            + 'option — its default CFG of 1.01 (vs 1.0 for the other two) doubles the semantic '
            + 'decode, so it is the slowest mode, not the fastest.',
        default: 'full',
        options: [
          { value: 'full', label: 'Full (lead sheet: structure + melody)' },
          { value: 'melody', label: 'Melody only (lead sheet without chords)' },
          { value: 'off', label: 'Off (no lead sheet; CFG on, slower)' },
        ],
      },
      {
        key: 'yue2CfgScale',
        type: 'text',
        label: 'CFG Scale',
        hint: 'Blank = the checkpoint\'s own default for the selected Chain of Thought mode '
            + '(1.0 for melody/full, 1.01 for off). Set a number to override it (useful range 0.5 to 3.0). '
            + 'Higher follows the style text harder but costs some high-end air.',
        default: '',
      },
      {
        key: 'yue2CfgLyrics',
        type: 'text',
        label: 'Lyrics CFG',
        hint: 'Blank = off. A number gives the lyrics their own guidance, and CFG Scale then '
            + 'guides only the style (dual guidance, a third stream: about a third more composer '
            + 'cache). YuE2-RS-FTW 4.6B was tuned at CFG Scale 2.4 with Lyrics CFG 1.6. '
            + 'Turns off Lyric Timing and the CFG refinements.',
        default: '',
      },
      {
        key: 'yue2OdeSteps',
        type: 'slider',
        label: 'ODE Steps',
        hint: 'Midpoint-solver steps per NAR chunk (the checkpoint default is 32; each step is '
            + 'two network evaluations). Lower is faster and less refined.',
        default: 32,
        min: 8,
        max: 64,
        step: 1,
      },
      {
        key: 'yue2NarSolver',
        type: 'select',
        label: 'NAR Solver',
        hint: 'Midpoint is the tested default (two model evaluations per step). Wasserstein uses one evaluation plus latent regularization; compare by listening. '
            + 'The composer supplies the song plan. NAR settings shape its rendering; experimental Plan Strength, Plan CFG, CADS and plan-aware schedulers can also change how closely it follows that plan.',
        default: 'stock',
        options: [
          { value: 'stock', label: 'Midpoint (stock)' },
          { value: 'wasserstein', label: 'Wasserstein Flow (experimental)' },
          { value: 'ancestral', label: 'Ancestral Euler (churn, experimental)' },
          { value: 'latent_eq', label: 'Latent Channel EQ (experimental)' },
          { value: 'tlie', label: 'Timestep Lie (experimental)' },
        ],
      },
      {
        key: 'yue2NarScheduler',
        type: 'select',
        label: 'NAR Scheduler',
        hint: 'Uniform is the tested default. HT V3 redistributes the same step count across the noise range.',
        default: 'stock',
        options: [
          { value: 'stock', label: 'Uniform (stock)' },
          { value: 'ht_v3', label: 'HT V3 (experimental)' },
          { value: 'plan_aware', label: 'Plan-Aware (section-targeted, experimental)' },
          { value: 'plan_loose', label: 'Plan-Loose (loose plan early, experimental)' },
          { value: 'plan_overdrive', label: 'Plan Overdrive (plan strength curve, experimental)' },
        ],
      },
      { key: 'yue2CadsStrength', type: 'slider', label: 'Plan Conditioning Noise (CADS)',
        hint: 'Adds seeded noise to the plan conditioning (the AR prefix the NAR decoder attends to) '
            + 'early in the NAR solve, fading out as the audio settles. More variety between renders '
            + 'of the same plan at some cost to plan adherence. 0 = off (identical to before). Experimental.',
        default: 0, min: 0, max: 1, step: 0.05 },
      { key: 'yue2PlanWStart', type: 'slider', label: 'Plan Strength (start)',
        hint: 'Scales the plan conditioning (the AR prefix the NAR decoder attends to) at the first NAR step. '
            + 'Below 1 loosens the plan, above 1 leans on it harder. 1 and 1 = off (identical to before). Experimental.',
        default: 1, min: 0, max: 2, step: 0.05 },
      { key: 'yue2PlanWEnd', type: 'slider', label: 'Plan Strength (end)', default: 1, min: 0, max: 2, step: 0.05,
        hint: 'Plan conditioning scale at the last NAR step; interpolated between start and end.' },
      { key: 'yue2PlanWCurve', type: 'select', label: 'Plan Strength Curve', default: 'linear',
        options: [ { value: 'linear', label: 'Linear' }, { value: 'cosine', label: 'Cosine' } ],
        hint: 'Shape of the start-to-end interpolation. A scheduler plugin can override the whole curve.' },
      { key: 'yue2PlanCfg', type: 'slider', label: 'Plan CFG',
        hint: 'Classifier-free guidance on the plan: each NAR step also runs a pass with the plan removed and pushes '
            + 'the result away from it. 1 = off (identical to before, no extra cost). Above 1 doubles NAR time. Experimental.',
        default: 1, min: 1, max: 4, step: 0.1 },
      { key: 'yue2PlanCfgT1', type: 'slider', label: 'Plan CFG From t', default: 0, min: 0, max: 1, step: 0.05,
        hint: 't runs 1 (noise) to 0 (clean). CFG applies only while t is between this and the next value.',
        visible_when: { key: 'yue2PlanCfg', not_equals: '1' } },
      { key: 'yue2PlanCfgT2', type: 'slider', label: 'Plan CFG To t', default: 1, min: 0, max: 1, step: 0.05,
        hint: 'Upper end of the CFG window (1 = from the very first step).',
        visible_when: { key: 'yue2PlanCfg', not_equals: '1' } },
      { key: 'yue2PlanCfgRescale', type: 'slider', label: 'Plan CFG Rescale', default: 0.7, min: 0, max: 1, step: 0.05,
        hint: 'Pulls the guided result back toward the level of the plain one so higher CFG does not blow up loudness '
            + 'and clip. 0 = raw CFG, 0.7 = usual setting.',
        visible_when: { key: 'yue2PlanCfg', not_equals: '1' } },
      { key: 'yue2PlanCfgLevelMatch', type: 'toggle', label: 'Plan CFG Level Match', default: true,
        hint: 'Scales the guided latent back to the no-CFG level before decode, so raising CFG changes the music, '
            + 'not the loudness.',
        visible_when: { key: 'yue2PlanCfg', not_equals: '1' } },
      { key: 'yue2CadsT1', type: 'slider', label: 'CADS Clean Below t', default: 0.6, min: 0, max: 1, step: 0.05,
        hint: 't runs 1 (noise) to 0 (clean). Below this t the conditioning is untouched.',
        visible_when: { key: 'yue2CadsStrength', not_equals: '0' } },
      { key: 'yue2CadsT2', type: 'slider', label: 'CADS Full Noise Above t', default: 0.9, min: 0, max: 1, step: 0.05,
        hint: 'Above this t the conditioning gets the full noise; linear ramp between the two.',
        visible_when: { key: 'yue2CadsStrength', not_equals: '0' } },
      { key: 'yue2CadsRescale', type: 'toggle', label: 'CADS Rescale', default: true,
        hint: 'Restore the original conditioning mean and spread after adding noise (CADS rescale).',
        visible_when: { key: 'yue2CadsStrength', not_equals: '0' } },
      { key: 'yue2WassTau', type: 'slider', label: 'Proximal Scale', default: 1, min: 0.1, max: 5, step: 0.05,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassSpectral', type: 'slider', label: 'Element Energy Weight', default: 0.1, min: 0, max: 1, step: 0.01,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassRmsWeight', type: 'slider', label: 'RMS Weight', default: 0.05, min: 0, max: 1, step: 0.01,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassRmsTarget', type: 'slider', label: 'RMS Target (0 = Auto)', default: 0, min: 0, max: 3, step: 0.01,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassGate', type: 'slider', label: 'Sigma Gate', default: 0.3, min: 0, max: 0.99, step: 0.01,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassIterations', type: 'slider', label: 'Proximal Iterations', default: 1, min: 1, max: 4, step: 1,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassProject', type: 'toggle', label: 'Transverse Projection', default: true,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2WassLatentRms', type: 'slider', label: 'Auto Target RMS', default: 0.97, min: 0.1, max: 3, step: 0.01,
        section: 'Wasserstein Flow Controls', visible_when: { key: 'yue2NarSolver', equals: 'wasserstein' } },
      { key: 'yue2EqGroup', type: 'slider', label: 'Channel Group', default: 0, min: -1, max: 7, step: 1,
        hint: 'Which 8 of the 64 latent channels to scale: 0..7 = channels 8g..8g+7, -1 = all.',
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2EqGain', type: 'slider', label: 'Gain', default: 1.5, min: 0, max: 3, step: 0.01,
        hint: 'Velocity scale for the chosen group. 1 = plain Euler.',
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2EqT1', type: 'slider', label: 'EQ From t', default: 0, min: 0, max: 1, step: 0.01,
        hint: 't runs 1 (noise) to 0 (clean). The gain applies only while t is between this and the next value.',
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2EqT2', type: 'slider', label: 'EQ To t', default: 1, min: 0, max: 1, step: 0.01,
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2EqGains', type: 'text', label: 'Group Gains', default: '',
        hint: 'Overrides Channel Group and Gain with several groups, e.g. 0=1.2,3=0.7.',
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2EqSection', type: 'text', label: 'Section Only', default: '',
        hint: 'Only frames in plan sections whose name starts with this text (e.g. chorus). Blank = all frames.',
        section: 'Latent EQ Controls', visible_when: { key: 'yue2NarSolver', equals: 'latent_eq' } },
      { key: 'yue2LieAmount', type: 'slider', label: 'Lie (t offset)', default: 0.15, min: -0.5, max: 0.5, step: 0.01,
        hint: 'Added to t when asking the model for velocity. Positive invents more detail, negative refines '
            + 'conservatively. 0 = plain Euler.',
        section: 'Timestep Lie Controls', visible_when: { key: 'yue2NarSolver', equals: 'tlie' } },
      { key: 'yue2LieCurve', type: 'select', label: 'Lie Curve', default: 'constant',
        options: [
          { value: 'constant', label: 'Constant' },
          { value: 'early', label: 'Early (noisy end)' },
          { value: 'late', label: 'Late (clean end)' },
          { value: 'sections', label: 'Per section' },
        ],
        hint: 'Per section runs one model pass per distinct lie value in a chunk, so it can double NAR time.',
        section: 'Timestep Lie Controls', visible_when: { key: 'yue2NarSolver', equals: 'tlie' } },
      { key: 'yue2LieT1', type: 'slider', label: 'Lie Window t1', default: 0.3, min: 0, max: 1, step: 0.01,
        hint: 'Early and Late curves ramp the lie between t1 and t2.',
        section: 'Timestep Lie Controls', visible_when: { key: 'yue2NarSolver', equals: 'tlie' } },
      { key: 'yue2LieT2', type: 'slider', label: 'Lie Window t2', default: 0.7, min: 0, max: 1, step: 0.01,
        section: 'Timestep Lie Controls', visible_when: { key: 'yue2NarSolver', equals: 'tlie' } },
      { key: 'yue2LieSections', type: 'text', label: 'Section Lies', default: '',
        hint: 'Per section curve only, e.g. chorus=0.25,verse=-0.1. Unlisted sections use Lie.',
        section: 'Timestep Lie Controls', visible_when: { key: 'yue2NarSolver', equals: 'tlie' } },
      { key: 'yue2OdDrive', type: 'slider', label: 'Drive (peak plan strength)', default: 1.5, min: 0, max: 3, step: 0.05,
        section: 'Plan Overdrive Controls', visible_when: { key: 'yue2NarScheduler', equals: 'plan_overdrive' } },
      { key: 'yue2OdShape', type: 'select', label: 'Shape', default: 'late',
        options: [
          { value: 'flat', label: 'Flat' },
          { value: 'late', label: 'Late (rise)' },
          { value: 'early', label: 'Early (fall)' },
          { value: 'pulse', label: 'Pulse' },
        ],
        hint: 'How plan strength moves between Base and Drive across the NAR steps. Replaces the Plan Strength curve.',
        section: 'Plan Overdrive Controls', visible_when: { key: 'yue2NarScheduler', equals: 'plan_overdrive' } },
      { key: 'yue2OdBase', type: 'slider', label: 'Base Strength', default: 1, min: 0, max: 3, step: 0.05,
        section: 'Plan Overdrive Controls', visible_when: { key: 'yue2NarScheduler', equals: 'plan_overdrive' } },
      { key: 'yue2OdPeriod', type: 'slider', label: 'Pulse Period (steps)', default: 4, min: 2, max: 32, step: 1,
        section: 'Plan Overdrive Controls', visible_when: { key: 'yue2NarScheduler', equals: 'plan_overdrive' } },
      { key: 'yue2HtKinetic', type: 'slider', label: 'HT Kinetic Energy', default: 0.3, min: 0, max: 3, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtDamping', type: 'slider', label: 'HT Damping Friction', default: 2.2, min: 0, max: 6, step: 0.1,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtCritical', type: 'slider', label: 'HT Critical Sigma', default: 0.6, min: 0.05, max: 0.95, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtIntensity', type: 'slider', label: 'HT Phase Intensity', default: 1, min: 0, max: 3, step: 0.1,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtWell', type: 'slider', label: 'HT Well Width', default: 0.25, min: 0.05, max: 0.5, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtFloor', type: 'slider', label: 'HT Density Floor', default: 0.1, min: 0, max: 1, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtSnr', type: 'toggle', label: 'HT SNR Space', default: false,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtPoly', type: 'slider', label: 'HT Poly Slope', default: 1, min: 0.5, max: 2, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtBlend', type: 'slider', label: 'HT Uniform Blend', default: 0, min: 0, max: 1, step: 0.05,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtSmooth', type: 'slider', label: 'HT Smoothing Window', default: 0, min: 0, max: 7, step: 1,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtDense', type: 'slider', label: 'HT CDF Resolution', default: 1000, min: 200, max: 5000, step: 100,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      { key: 'yue2HtShift', type: 'slider', label: 'HT Shift Warp', default: 1, min: 0.5, max: 8, step: 0.1,
        section: 'HT V3 Controls', visible_when: { key: 'yue2NarScheduler', equals: 'ht_v3' } },
      {
        key: 'yue2Coalesce',
        type: 'toggle',
        label: 'Batch Queued Songs',
        hint: 'When several YuE2 songs are waiting with the same settings and adapters, render them '
            + 'together in one pass (up to the engine\'s batch ceiling). More songs per minute; each '
            + 'song finishes when its batch does. A song with Random seed off always renders alone, so '
            + 'its seed repeats exactly. Off renders every job on its own.',
        default: true,
      },
      {
        key: 'yue2BatchSize',
        type: 'slider',
        label: 'Batch Size',
        hint: 'Songs per render, each with its own plan, seed (seed + i) and lyrics take, composed '
            + 'together in one pass. Multiplies with Noise Variations: songs x variations tracks.',
        default: 1,
        min: 1,
        max: Math.max(1, Number(props?.max_lm_batch) || 1),
        step: 1,
      },
      {
        key: 'yue2Variations',
        type: 'slider',
        label: 'Noise Variations',
        hint: 'Renders of the same composed song from different NAR noise, solved together in one '
            + 'pass (cheaper than separate renders). Each comes back as its own track with the noise '
            + 'seed it used. Multiplies with Batch Size: songs x variations tracks.',
        default: 1,
        min: 1,
        max: Math.max(1, Number(props?.max_synth_batch) || 1),
        step: 1,
      },
      {
        key: 'yue2NarCacheRatio',
        type: 'slider',
        label: 'NAR Cache Ratio',
        hint: '0 = off (every NAR step computed for real, full reference quality). Above 0, a '
            + 'fraction of the middle midpoint-solver steps reuse the previous step\'s velocity '
            + 'instead of recomputing it -- first/last 2 steps are always computed. Never touches '
            + 'the AR/semantic stage or its RNG, so re-rendering the same seed at 0 reproduces the '
            + 'same composition at full quality. A/B-tested: 0.5 is the quality ceiling for '
            + 'full-quality renders; 0.7 and up is a good tradeoff for fast drafts.',
        default: 0,
        min: 0,
        max: 0.9,
        step: 0.05,
      },
      {
        key: 'yue2NarChunkSeconds',
        type: 'slider',
        label: 'NAR Chunk Length (s)',
        hint: '0 = the reference: the decoder renders the whole song in one pass. Above 0, it renders '
            + 'chunks of at most this many seconds, each seeing the prompt and its own codes, as it was '
            + 'trained (adapter decoders train on 60 s crops). Aimed at late-song timbre drift with '
            + 'adapters. Chunk joins are hard cuts; listen for seams. Untested by ear.',
        default: 0,
        min: 0,
        max: 300,
        step: 10,
      },
      {
        key: 'yue2AutoReplan', section: 'Re-planning',
        type: 'toggle',
        label: 'Re-plan runaway scores',
        hint: 'Plan the lead sheet first (seconds), and if it is a runaway — normal sections, then an '
            + 'outro that never ends — draw a new seed and plan again, up to the number of tries '
            + 'below, before any audio is rendered. Needs Chain of Thought melody or full. Off = '
            + 'render whatever the planner writes (an instrumental still plans once first, so its '
            + 'melody can move off the vocal line).',
        default: true,
      },
      {
        key: 'yue2ReplanFlags', section: 'Re-planning',
        type: 'toggle',
        label: 'Re-plan flagged scores',
        hint: 'Also redraw a plan that is not a runaway but is still illegible: one chord for the '
            + 'whole song, a riff looped for most of it, a vocal melody on one or two pitches, or '
            + 'far fewer sections than the lyric has. Uses the same number of tries. If none of '
            + 'them is clean, the least-flagged plan renders and the song\'s facts and the log say '
            + 'so. Off = only runaways are redrawn.',
        default: true,
      },
      {
        key: 'yue2ReplanAttempts', section: 'Re-planning',
        type: 'slider',
        label: 'Re-plan tries',
        hint: 'How many plans to draw (seconds each) before rendering the last one regardless. '
            + 'An adapter pushed far past its safe KL writes runaway plans on most seeds, so a '
            + 'higher number here buys more chances before a six-minute render is spent on one.',
        default: 3,
        min: 1,
        max: 10,
        step: 1,
      },
      {
        key: 'yue2ComposeRetries', section: 'Re-planning',
        type: 'slider',
        label: 'Recompose runaway songs',
        hint: 'A healthy lead sheet can still be composed into a runaway: the composer (semantic '
            + 'stage) runs well past the length the lead sheet asks for instead of ending the song. '
            + 'A song counts as a runaway once it passes 1.5x its lead sheet\'s length plus 20 s, or '
            + 'the Max Song Length. The engine then composes it again with new seeds, up to this many extra '
            + 'tries, several side by side, and keeps the first one that ends properly. This all '
            + 'happens before any audio is rendered. 0 = render whatever came out.',
        default: 2,
        min: 0,
        max: 10,
        step: 1,
      },
      {
        key: 'yue2CaptionBpmKey',
        type: 'toggle',
        label: 'Include BPM/key in caption',
        hint: 'On (the default) the style sentence ends with the trained "<bpm> BPM, key of <key>." '
            + 'tail, taken from Song Info or the dataset caption. Turn it off for an adapter trained '
            + 'without BPM and key: the tail is left out, any tail on the caption is removed, and the '
            + 'planner picks the tempo.',
        default: true,
      },
      {
        key: 'yue2PreviewScore',
        type: 'toggle',
        label: 'Preview the score first',
        hint: 'Plan the lead sheet only, show it (with playback) before any audio is rendered, '
            + 'and let you continue, re-plan with a new seed, or cancel. Needs Chain of Thought '
            + 'melody or full; a runaway plan is visible here in seconds instead of after a '
            + 'six-minute render.',
        default: false,
      },
      {
        // #181: the engine has always rendered a supplied score instead of
        // planning one (generate.ts, params.yue2Abc); this is the way in.
        key: 'yue2Abc',
        type: 'text',
        multiline: true,
        section: 'Lead sheet',
        section_hint: 'Render from your own ABC lead sheet instead of letting the planner write one.',
        label: 'Lead sheet (ABC)',
        hint: 'Optional. Paste ABC notation, or drop an .abc file on the box, and the song is '
            + 'rendered from this score instead of one the planner composes. It stays set for '
            + 'every generation until you clear it. Needs Chain of Thought melody or full, and '
            + 'it replaces the score preview, since there is nothing left to plan.',
        default: '',
        visible_when: { key: 'yue2Cot', not_equals: 'off' },
      },
      {
        key: 'yue2FollowLyricTags',
        type: 'toggle',
        section: 'Lead sheet',
        label: 'Follow lyric tags',
        hint: 'The planner writes one section for each [Tag] line in the lyrics, in the same order, '
            + 'labelled with the tag\'s own text, so the score pairs with the lyrics as you wrote them. '
            + 'Off = the planner picks its own structure, which can add an intro, interlude or outro, '
            + 'or split a block in two. Lyrics with no tags are planned freely either way.',
        default: true,
        visible_when: { key: 'yue2Cot', not_equals: 'off' },
      },
      {
        key: 'yue2TempoSource',
        type: 'select',
        section: 'Lead sheet',
        label: 'Tempo source',
        hint: 'Moves the bar grid and lyric timing. YuE2 may not follow tempo changes in the audio.',
        default: 'ui',
        options: [
          { value: 'ui', label: 'UI / preset BPM' },
          { value: 'score', label: 'Score Q:' },
        ],
        visible_when: { key: 'yue2Cot', not_equals: 'off' },
      },
      {
        // Off by default (2026-10-12: condition strength 1 with the old
        // soft-by-default ruined lyric adherence). Soft stays worth trying
        // by hand — an ear test went from 2/11 on-time sections to 11/11
        // with it (RESEARCH/YUE2_ALIGNMENT_GATE_SET.md:1064) — but never on
        // without asking for it.
        key: 'yue2LyricSchedule',
        type: 'select',
        section: 'Lead sheet',
        label: 'Lyric Timing (C6)',
        hint: 'Ties each lyric block to its score section\'s timing. Off by default. Soft nudges the '
            + 'composer toward that timing without hiding anything; Hard hides a section\'s lyrics '
            + '(and score lines, if enabled below) from the composer until its first Vocal note. '
            + 'Needs an approved score. A score the schedule cannot be built from (no tempo, '
            + 'unlabelled sections, ...) renders without it — check the log for why.',
        default: 'off',
        options: [
          { value: 'bias', label: 'Soft (bias toward the score\'s timing)' },
          { value: 'mask', label: 'Hard (hide lyrics until timed)' },
          { value: 'off', label: 'Off' },
        ],
        visible_when: { key: 'yue2Cot', not_equals: 'off' },
      },
      {
        // #401: an adapter's instrumental tracks trained with the lead on
        // Vocal (sheetsage puts it there), so moving it is off-distribution.
        key: 'yue2InstrumentalMelody',
        type: 'select',
        section: 'Lead sheet',
        label: 'Instrumental melody',
        hint: 'A render with no lyrics normally moves the planned Vocal melody onto the instrument '
            + 'line, so the base model does not hum it. An LM adapter learned its instrumental tracks '
            + 'with the melody on Vocal, so Auto moves it only when no LM adapter is loaded. Move and '
            + 'Keep force either way.',
        default: 'auto',
        options: [
          { value: 'auto', label: 'Auto (keep with an LM adapter)' },
          { value: 'move', label: 'Move to instruments' },
          { value: 'keep', label: 'Keep on Vocal' },
        ],
        visible_when: { key: 'yue2Cot', not_equals: 'off' },
      },
    ],
  };
}

/** Which half of the model an adapter trains. Not interchangeable: the engine
 *  gates the legal tensor-name family on the file's own `format`, so an AR
 *  adapter picked where a NAR one is wanted is REFUSED at load
 *  (yue2-adapter.h). A flat list of both halves is a pick the user cannot get
 *  right by reading it, which is why the kind travels with every entry. */
export type Yue2LmAdapterKind = 'ar' | 'nar';

/** A catalogue entry: the shared lmAdapterMeta shape plus the three things
 *  only this backend has to say. They are additive rather than pushed into
 *  BackendModels because no other backend has two halves or a style template
 *  to report; they reach the UI as JSON on the same object. */
export type Yue2LmAdapterEntry = NonNullable<BackendModels['lmAdapterMeta']>[string] & {
  kind: Yue2LmAdapterKind;
  /** The prompt shape this checkpoint was trained under — what generate.ts
   *  composes with. */
  styleTemplate?: string;
  captionDropout?: number;
  /** The YuE2 variant it was trained on, '' = the base model. When it differs
   *  from the loaded LM's, the engine re-bases it (yue2AdapterHome). */
  home: string;
};

/** What the catalogue needs from a run. Structural on purpose: the AR and NAR
 *  summaries are separate types from separate scanners (they share a directory
 *  layout and nothing else), and both satisfy this without either knowing the
 *  picker exists. */
interface Yue2CataloguedRun {
  runName: string;
  updatedAt: number;
  configuredSteps: number;
  datasetName?: string;
  trigger?: string;
  rank?: number;
  checkpoints: ReadonlyArray<{
    step: number; path: string; bytes: number; final: boolean;
    loss?: number; valLoss?: number; meta?: Yue2AdapterMeta;
  }>;
}

/** Picker entries for joint weight files. Each costs two safetensors header
 *  reads (~0.5 s for 830 files), so an entry is kept per file and the facts
 *  it is built from (`key`), built ahead by warmJointEntries whenever the
 *  joint catalogue changes, and only rebuilt on a request if the warm has not
 *  reached it yet. A typed trigger clears them. */
const jointEntries = new Map<string, { key: string; entry: Yue2LmAdapterEntry }>();
type JointPickerFile = { abs: string; key: string; build: () => Yue2LmAdapterEntry };

function jointEntry(f: JointPickerFile): Yue2LmAdapterEntry {
  let hit = jointEntries.get(f.abs);
  if (hit?.key !== f.key) jointEntries.set(f.abs, hit = { key: f.key, entry: f.build() });
  return hit.entry;
}

let warming = false;
let warmAgain = false;
let warmWaiters: Array<() => void> = [];

/** Resolves once no warm is running. models() waits here rather than build a
 *  whole catalogue inline: just after boot the warm (~1.3 s for ~2000 files)
 *  can still be under way when the reloaded UI asks for the picker. */
function jointEntriesWarm(): Promise<void> {
  return warming ? new Promise(resolve => warmWaiters.push(resolve)) : Promise.resolve();
}

/** Builds missing or stale entries in ~10 ms slices, so no tick holds the
 *  event loop for the whole catalogue. */
function warmJointEntries(): void {
  if (warming) { warmAgain = true; return; }
  let todo: JointPickerFile[];
  try {
    const files = jointPickerFiles(listAllYue2AitkRuns());
    const live = new Set(files.map(f => f.abs));
    for (const abs of jointEntries.keys()) if (!live.has(abs)) jointEntries.delete(abs);
    todo = files.filter(f => jointEntries.get(f.abs)?.key !== f.key);
  } catch { return; } // no database yet (tests, early boot): the picker builds on demand
  warming = true;
  let i = 0;
  const slice = (): void => {
    const until = performance.now() + 10;
    try { while (i < todo.length && performance.now() < until) jointEntry(todo[i++]); }
    catch (err) { i = todo.length; console.warn(`[YuE2] Adapter picker warm failed: ${String(err)}`); }
    if (i < todo.length) { setImmediate(slice); return; }
    warming = false;
    if (warmAgain) { warmAgain = false; warmJointEntries(); }
    if (!warming) { for (const resolve of warmWaiters) resolve(); warmWaiters = []; }
  };
  setImmediate(slice);
}
onYue2AitkSnapshotChange(warmJointEntries);

/** A joint AITK checkpoint is one training result with two loadable files.
 *  Trained checkpoints need complete pairs: selecting one half from an
 *  incomplete training result would make the global picker look ready while
 *  the other slot still has no matching result. Imports can hold one half.
 *  The combined adapter.safetensors is an output/inspection artifact and is
 *  intentionally not offered to either YuE2 slot. */
function jointPickerFiles(jointRuns: Yue2AitkRunRecord[]): JointPickerFile[] {
  const tags = new Map(listDatasets().map(ds => [ds.id, ds.customTag]));
  const files: JointPickerFile[] = [];
  for (const run of jointRuns) {
    for (const ckpt of run.checkpoints) {
      const imported = run.options.source === 'comfyui-import';
      if (imported ? !ckpt.arPath && !ckpt.narPath : !ckpt.arPath || !ckpt.narPath) continue;
      const configuredSteps = Number(run.options.steps);
      const final = Number.isFinite(configuredSteps) && configuredSteps > 0 && ckpt.step === configuredSteps;
      // Several runs of one dataset list the same steps: name the run by its
      // start time (the output folder's suffix), schedule and refinement.
      const started = /_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-\d{2}$/.exec(path.basename(run.output));
      const runName = [imported ? `Imported · ${String(run.options.name ?? run.jobId)}` : `AITK · ${run.datasetSlug || run.datasetId || run.jobId}`,
        started ? `${started[2]}-${started[3]} ${started[4]}:${started[5]}` : '',
        typeof run.options.lrSchedule === 'string' ? run.options.lrSchedule : '',
        run.options.refinePlanner === true || run.options.unfreezePlanner === true ? 'refine' : ''].filter(Boolean).join(' · ');
      // A frozen planner's AR logs no loss of its own: the checkpoint's mean
      // is the decoder's (or, at the freeze step, the pre-restore planner's).
      const frozenAr = (kind: Yue2LmAdapterKind) => kind === 'ar' && (ckpt.frozen === true || ckpt.decoderOnly === true);
      const add = (kind: Yue2LmAdapterKind, ref: string): void => {
        const abs = path.resolve(ref);
        const key = JSON.stringify([kind, runName, final, ckpt, yue2AitkWeightStamp(abs), run.jobId, run.datasetSlug, run.datasetId, tags.get(run.datasetId), run.options]);
        files.push({ abs, key, build: () => {
          const fileMeta = readSafetensorsMeta(abs);
          const { trigger, inferred, manual } = yue2AdapterTrigger(abs, jointRuns);
          const rank = fileMeta?.rank;
          const steps = fileMeta?.steps ?? ckpt.step;
          return {
            label: [kind.toUpperCase(), runName, `step ${ckpt.step}`, frozenAr(kind) ? 'planner frozen' : '', trigger ? `"${trigger}"` : '']
              .filter(Boolean).join(' · '),
            kind,
            runName,
            trigger: trigger || undefined,
            triggerInferred: inferred || undefined,
            triggerManual: manual || undefined,
            rank,
            steps: Number.isFinite(steps) && steps > 0 && steps < Number.MAX_SAFE_INTEGER ? steps : undefined,
            bytes: (() => { try { return fs.statSync(abs).size; } catch { return undefined; } })(),
            dataset: run.datasetSlug || run.datasetId || undefined,
            final,
            loss: frozenAr(kind) ? undefined : ckpt.loss,
            styleTemplate: fileMeta?.styleTemplate,
            captionDropout: fileMeta?.captionDropout,
            home: yue2AdapterHome(fileMeta?.baseSha),
          };
        } });
      };
      if (ckpt.arPath) add('ar', ckpt.arPath);
      if (ckpt.narPath) add('nar', ckpt.narPath);
    }
  }
  return files;
}

/** Every trained adapter on disk, both halves, newest run first, each
 *  checkpoint labelled with what its own safetensors header records.
 *
 *  The run directories are enumerated by training/yue2Runs.ts and
 *  training/yue2ArRuns.ts — the same scanners the Training Studio reads —
 *  rather than a third walk of the same tree that could disagree with them
 *  about what counts as a checkpoint. Paths are ABSOLUTE because that is what
 *  the engine needs (see Yue2Selection). */
function yue2LmAdapterCatalogue(): {
  paths: string[];
  meta: Record<string, Yue2LmAdapterEntry>;
} {
  const paths: string[] = [];
  const meta: Record<string, Yue2LmAdapterEntry> = {};
  const runs: Array<{ kind: Yue2LmAdapterKind; run: Yue2CataloguedRun }> = [
    ...listAllYue2ArRuns().map(run => ({ kind: 'ar' as const, run })),
    ...listAllYue2Runs().map(run => ({ kind: 'nar' as const, run })),
  ].sort((a, b) => b.run.updatedAt - a.run.updatedAt);

  for (const { kind, run } of runs) {
    // Newest checkpoint first within a run: the final export is what anyone
    // wants by default, and the snapshot ladder is the "it was better at 4000
    // steps" escape hatch below it.
    for (const ckpt of [...run.checkpoints].reverse()) {
      const trigger = ckpt.meta?.trigger || run.trigger || '';
      const rank = ckpt.meta?.rank ?? run.rank;
      const steps = ckpt.meta?.steps ?? (ckpt.final ? run.configuredSteps : ckpt.step);
      // Absolute, always: the adapter root is absolute by default but an
      // ACESTEPCPP_ADAPTERS override need not be, and a relative path would be
      // read by the ENGINE against ace-server's working directory.
      const abs = path.resolve(ckpt.path);
      paths.push(abs);
      meta[abs] = {
        // The half leads the label as well as riding on `kind`: a UI that has
        // not yet split the list still shows two adapters from one dataset as
        // the different things they are.
        label: [
          kind.toUpperCase(),
          run.runName,
          ckpt.final ? 'final' : `step ${ckpt.step}`,
          trigger ? `"${trigger}"` : '',
        ].filter(Boolean).join(' · '),
        kind,
        runName: run.runName,
        trigger: trigger || undefined,
        rank,
        steps: Number.isFinite(steps) && steps > 0 && steps < Number.MAX_SAFE_INTEGER ? steps : undefined,
        bytes: ckpt.bytes,
        dataset: run.datasetName,
        final: ckpt.final,
        loss: ckpt.loss,
        valLoss: ckpt.valLoss,
        styleTemplate: ckpt.meta?.styleTemplate,
        captionDropout: ckpt.meta?.captionDropout,
        home: yue2AdapterHome(ckpt.meta?.baseSha),
      };
    }
  }

  const jointRuns = listAllYue2AitkRuns();
  for (const f of jointPickerFiles(jointRuns)) { paths.push(f.abs); meta[f.abs] = { ...jointEntry(f) }; }

  // The user's adapter folder: anything the index above did not already list.
  // The half comes from the file's own `format`, the same field the engine
  // gates on, so a folder can hold any naming (last-checkpoint, renamed
  // exports) and a fused adapter.safetensors or optimizer state is skipped.
  const folder = getSetting(ADAPTER_FOLDER_SETTING, '');
  for (const abs of folder ? scanSafetensors(folder) : []) {
    if (meta[abs]) continue;
    const fileMeta = readSafetensorsMeta(abs);
    const kind: Yue2LmAdapterKind | null = /^yue2-ar-/.test(fileMeta?.format ?? '') ? 'ar'
      : /^yue2-nar-/.test(fileMeta?.format ?? '') ? 'nar' : null;
    if (!kind) continue;
    const { trigger, inferred, manual } = yue2AdapterTrigger(abs, jointRuns);
    const runName = path.relative(folder, path.dirname(abs)) || path.basename(folder);
    const steps = fileMeta?.steps;
    paths.push(abs);
    meta[abs] = {
      label: [kind.toUpperCase(), `Folder · ${runName}`, trigger ? `"${trigger}"` : ''].filter(Boolean).join(' · '),
      kind,
      runName,
      trigger: trigger || undefined,
      triggerInferred: inferred || undefined,
      triggerManual: manual || undefined,
      rank: fileMeta?.rank,
      steps: steps && Number.isFinite(steps) && steps > 0 ? steps : undefined,
      bytes: (() => { try { return fs.statSync(abs).size; } catch { return undefined; } })(),
      styleTemplate: fileMeta?.styleTemplate,
      captionDropout: fileMeta?.captionDropout,
      home: yue2AdapterHome(fileMeta?.baseSha),
    };
  }
  return { paths, meta };
}

/** Every .safetensors under `root`, absolute. ponytail: depth 4 / 2000 files,
 *  enough for <folder>/<run>/segments/<seg>/<checkpoint>; raise if someone
 *  points it at a whole drive and misses files. */
function scanSafetensors(root: string): string[] {
  const out: string[] = [];
  const walk = (dir: string, depth: number): void => {
    let entries: fs.Dirent[];
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      if (out.length >= 2000) return;
      const p = path.join(dir, e.name);
      if (e.isDirectory() && depth < 4) walk(p, depth + 1);
      else if (e.isFile() && /\.safetensors$/i.test(e.name)) out.push(path.resolve(p));
    }
  };
  walk(path.resolve(root), 0);
  return out;
}

async function models(): Promise<BackendModels> {
  const { props } = await yue2Props();
  const v = props?.variants;

  const meta: NonNullable<BackendModels['meta']> = {};
  meta.vae = {};
  for (const variant of YUE2_VAE_VARIANTS) {
    const file = yue2VaeFile(props, variant);
    meta.vae[variant] = { label: file?.name, bytes: file?.bytes, disabledReason: yue2AssetReason(props, file) };
  }
  if (v?.lm?.available?.length) {
    meta.lm = {};
    for (const f of v.lm.available) meta.lm[f.type] = { label: f.filename, bytes: f.bytes };
  }

  await jointEntriesWarm();
  const adapters = yue2LmAdapterCatalogue();
  const persisted = yue2PersistedSelection();

  return {
    buckets: {
      lm: (v?.lm?.available ?? []).map(f => f.type),
      // dec2x is a local fine-tune with no download: list it only when installed or
      // saved (then with a reason). The rest are always listed, greyed when missing.
      vae: YUE2_VAE_VARIANTS.filter(v => v !== 'dec2x' || props?.files?.vae_dec2x?.found || persisted.vae_variant === 'dec2x'),
    },
    adapters: [],
    lmAdapters: adapters.paths,
    lmAdapterMeta: adapters.meta,
    defaults: {
      ...yue2PickerLmVae(persisted, props ?? null),
      ...slotDefaults(persisted, props ?? null),
      // Aggregate, kept for anything that just wants to know whether the
      // resident model is adapted at all.
      lmAdapterMerged: props?.adapter?.merged ?? '',
      lmAdapterInForce: props?.adapter?.in_force === true,
      lmAdapterFolder: getSetting(ADAPTER_FOLDER_SETTING, ''),
      // The picked LM's variant, against which each adapter's `home` decides
      // whether it re-bases.
      lmVariant: yue2LmVariant(yue2PickerLmVae(persisted, props ?? null).lm),
    },
    meta,
  };
}

/** The picker's LM and VAE: the saved default for new jobs. Since saving no
 *  longer moves engine weights (#204), what is resident can differ from it, and
 *  reporting the resident one made the picker resend it over the saved choice.
 *  With nothing saved, what the engine resolves on its own. */
export function yue2PickerLmVae(
  persisted: Pick<Yue2PersistedSelection, 'lm' | 'vae_variant'>,
  props: Yue2Props | null,
): { lm: string; vae: string } {
  return {
    lm: persisted.lm || (props?.variants?.lm?.selected ?? ''),
    vae: persisted.vae_variant
      || (props?.files?.vae_standard?.found ? 'standard' : (props?.files?.vae_legacy?.found ? 'legacy' : '')),
  };
}

/** Per-slot picker state: the pick, its six dials, and whether that pick is
 *  actually merged into the resident weights right now.
 *
 *  The PICK is the persisted value, never props.adapter.merged: `merged` is
 *  empty for the whole window between a selection and the next warm, and a
 *  picker that blanked itself there would read as "the choice was lost". What
 *  is in force is a separate flag, per slot, because with two slots "adapted"
 *  stopped being one answer — one half can be merged while the other is still
 *  waiting for the next load.
 *
 *  In force means the file AND every dial. `merged` is the key of the stack
 *  last loaded (yue2AdapterKey), dials included, so a strength changed since
 *  then reads as pending; but it spells the whole REQUESTED stack, a half that
 *  matched nothing included, so which halves landed comes from `entries`. */
export function slotDefaults(
  persisted: Yue2PersistedSelection,
  props: Yue2Props | null,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const merged = (props?.adapter?.merged ?? '').split('; ').filter(Boolean);
  const entries = props?.adapter?.entries ?? [];
  const legacy = yue2EngineIsPreDials(props);
  // Path compared resolved, dials compared as the engine spells them.
  const sameKey = (a: string, b: string): boolean => {
    const i = a.lastIndexOf('@'), j = b.lastIndexOf('@');
    return i > 0 && a.slice(i) === b.slice(j) && path.resolve(a.slice(0, i)) === path.resolve(b.slice(0, j));
  };
  for (const kind of YUE2_ADAPTER_SLOTS) {
    const slot = persisted.adapters[kind];
    const Slot = kind === 'ar' ? 'Ar' : 'Nar';
    const want = slot.path ? yue2AdapterKey([{ path: slot.path, scales: slot.scales }], legacy) : '';
    // An engine too old to send `entries` says nothing per half; fall back to
    // the aggregate rather than claiming a half is unmerged when it may not be.
    const landed = entries.length > 0
      ? entries.some(e => e.family === kind && (!e.path || path.resolve(e.path) === path.resolve(slot.path)))
      : props?.adapter?.in_force === true;
    const inForce = !!want && landed && merged.some(m => sameKey(m, want));
    out[`lmAdapter${Slot}`] = slot.path;
    out[`lmAdapter${Slot}Scale`] = slot.scales.global;
    out[`lmAdapter${Slot}ScaleAttn`] = slot.scales.attn;
    out[`lmAdapter${Slot}ScaleMlp`] = slot.scales.mlp;
    out[`lmAdapter${Slot}ScaleEarly`] = slot.scales.early;
    out[`lmAdapter${Slot}ScaleMid`] = slot.scales.mid;
    out[`lmAdapter${Slot}ScaleLate`] = slot.scales.late;
    if (slot.scales.plan !== undefined) out[`lmAdapter${Slot}ScalePlan`] = slot.scales.plan;
    out[`lmAdapter${Slot}Rebase`] = slot.scales.rebase ?? YUE2_REBASE_DEFAULT;
    out[`lmAdapter${Slot}InForce`] = inForce;
  }
  return out;
}

/** Read one slot's buckets out of a selection body.
 *
 *  Three states per field, and the difference between the last two is the whole
 *  point: a key that is ABSENT leaves that slot alone, an EXPLICIT '' clears it,
 *  and a path picks it. A picker that posts only its own slot must not disturb
 *  the other one, and a caller that serialises its whole option struct must not
 *  clear an adapter it never meant to touch. */
function readSlotSelection(
  selection: Record<string, string>,
  kind: Yue2LmAdapterKind,
  persisted: Yue2PersistedSlot,
): { given: boolean; ref: string; scales: Yue2AdapterScales } {
  const Slot = kind === 'ar' ? 'Ar' : 'Nar';
  const pathKey = `lmAdapter${Slot}`;
  const given = typeof selection[pathKey] === 'string';
  const dial = (suffix: string, fallback: number) =>
    selection[`lmAdapter${Slot}Scale${suffix}`] === undefined
      ? fallback
      : yue2Dial(selection[`lmAdapter${Slot}Scale${suffix}`], fallback);
  // Planner strength: absent keeps the persisted one, '' clears it back to
  // "same as the master".
  const planRaw = selection[`lmAdapter${Slot}ScalePlan`];
  const plan = planRaw === undefined ? persisted.scales.plan
    : String(planRaw).trim() === '' ? undefined : yue2Dial(planRaw, persisted.scales.global);
  const rebaseRaw = selection[`lmAdapter${Slot}Rebase`];
  const rebase = rebaseRaw === undefined ? persisted.scales.rebase : yue2Rebase(rebaseRaw);
  return {
    given,
    ref: given ? selection[pathKey].trim() : persisted.path,
    scales: {
      global: selection[`lmAdapter${Slot}Scale`] === undefined
        ? persisted.scales.global
        : yue2Dial(selection[`lmAdapter${Slot}Scale`], persisted.scales.global),
      attn: dial('Attn', persisted.scales.attn),
      mlp: dial('Mlp', persisted.scales.mlp),
      early: dial('Early', persisted.scales.early),
      mid: dial('Mid', persisted.scales.mid),
      late: dial('Late', persisted.scales.late),
      ...(plan === undefined ? {} : { plan }),
      ...(rebase === undefined ? {} : { rebase }),
    },
  };
}

/** Both slots of a selection body against a base pick, with the picker's
 *  rules: an absent key keeps the base slot, '' clears it, a path picks it. An
 *  explicit pick that is unusable or sits in the wrong half throws; a base
 *  pick whose file has gone since is cleared. Shared by the picker and by a
 *  job's own pick, so the two can never disagree about what a body means. */
function resolveSlots(
  routed: Record<string, string>,
  base: Record<Yue2LmAdapterKind, Yue2PersistedSlot>,
): { next: Record<Yue2LmAdapterKind, Yue2PersistedSlot>; anyGiven: boolean } {
  const next: Record<Yue2LmAdapterKind, Yue2PersistedSlot> = {
    ar: { path: '', scales: base.ar.scales },
    nar: { path: '', scales: base.nar.scales },
  };
  let anyGiven = false;

  for (const kind of YUE2_ADAPTER_SLOTS) {
    const want = readSlotSelection(routed, kind, base[kind]);
    anyGiven = anyGiven || want.given;
    next[kind].scales = want.scales;
    if (!want.ref) continue;

    const resolved = resolveYue2Adapter(want.ref);
    if (!resolved) {
      if (want.given) {
        // Fail the pick loudly (the route answers 400). Merging nothing while
        // the UI shows an adapter is exactly the silent failure this whole path
        // exists to avoid.
        throw new Error(`YuE2 ${kind.toUpperCase()} adapter not usable: ${want.ref} `
          + '(needs an absolute path to an existing .safetensors)');
      }
      // A persisted pick whose file has since moved or been deleted: clear it
      // rather than wedge every later selection on a 400.
      console.warn(`[Backends] YuE2 ${kind.toUpperCase()} adapter gone, clearing persisted pick: ${want.ref}`);
      continue;
    }
    // Wrong-half guard. The engine refuses this at load anyway, on the file's
    // own __metadata__.format — but by then the model has already been torn
    // down, so the refusal costs a reload and reads as "generation broke".
    // Catch it while it is still only a failed click.
    const declared = yue2AdapterKindOf(resolved);
    if (want.given && declared && declared !== kind) {
      throw new Error(`That adapter trains the ${declared.toUpperCase()} half, `
        + `so it cannot go in the ${kind.toUpperCase()} slot (the engine would refuse it at load).`);
    }
    next[kind].path = resolved;
  }
  return { next, anyGiven };
}

/** A job's model pick (#204): the persisted default at submit time, overlaid
 *  with the job's own `yue2Pick` (the keys a picker POST uses: lm, vae,
 *  lmAdapterAr, lmAdapterArScale, lmAdapterArScaleAttn, ...). Resolved once,
 *  when the job is submitted; the job renders with it whatever the picker
 *  says by the time it runs. Throws on an unusable explicit adapter, so a bad
 *  pick fails the submit (400) rather than the render. */
export function yue2ResolvePick(
  submission: Readonly<Record<string, unknown>>,
  persisted: Yue2PersistedSelection = yue2PersistedSelection(),
): Yue2PersistedSelection {
  const raw = submission.yue2Pick;
  const own: Record<string, string> = {};
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
      if (typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v))) own[k] = String(v);
    }
  }
  return {
    lm: own.lm ?? persisted.lm,
    // The model picker is the only VAE control. A per-generation select used
    // to sit beside it and, being saved with the other generation settings
    // (and restored by reusing a song's), silently overrode the picker; a
    // stale yue2VaeVariant in old saved settings is ignored for that reason.
    vae_variant: own.vae ?? persisted.vae_variant,
    adapters: resolveSlots(own, persisted.adapters).next,
  };
}

/** Read a job's pick back out of envelope.models, where resolveRequest wrote
 *  it. The one source the render, its logs and its metadata use. */
export function yue2PickFromModels(models: Readonly<Record<string, string>>): Yue2PersistedSelection {
  const slot = (kind: Yue2LmAdapterKind): Yue2PersistedSlot => {
    const key = `lm_adapter_${kind}`;
    const adapterPath = models[key] ?? '';
    const d = yue2DefaultScales(adapterPath ? kind : undefined);
    const num = (k: string, fallback: number) => {
      const v = Number(models[k]);
      return models[k] !== undefined && Number.isFinite(v) ? v : fallback;
    };
    return {
      path: adapterPath,
      scales: {
        global: num(`${key}_scale`, d.global),
        attn: num(`${key}_scale_attn`, d.attn),
        mlp: num(`${key}_scale_mlp`, d.mlp),
        early: num(`${key}_scale_early`, d.early),
        mid: num(`${key}_scale_mid`, d.mid),
        late: num(`${key}_scale_late`, d.late),
        ...(models[`${key}_scale_plan`] === undefined ? {} : { plan: num(`${key}_scale_plan`, d.global) }),
        ...(models[`${key}_rebase`] === undefined ? {} : { rebase: yue2Rebase(models[`${key}_rebase`]) }),
      },
    };
  };
  return { lm: models.lm ?? '', vae_variant: models.vae_variant ?? '', adapters: { ar: slot('ar'), nar: slot('nar') } };
}

async function selectModel(selection: Record<string, string>) {
  // The scan folder is a picker setting, not a model pick: save it and, when
  // that is all the caller sent, leave the engine alone.
  if (typeof selection.lmAdapterFolder === 'string') {
    const folder = selection.lmAdapterFolder.trim();
    if (folder && !(path.isAbsolute(folder) && fs.existsSync(folder) && fs.statSync(folder).isDirectory())) {
      throw new Error(`YuE2 adapter folder not usable: ${folder} (needs an absolute path to an existing folder)`);
    }
    setSetting(ADAPTER_FOLDER_SETTING, folder);
    if (Object.keys(selection).length === 1) return { changed: false, lmAdapterFolder: folder };
  }
  // A typed trigger word for an adapter that carries none (the Adapters
  // dropdown): stored per file, not part of the pick.
  if (typeof selection.lmAdapterTriggerPath === 'string' && typeof selection.lmAdapterTrigger === 'string') {
    const ref = resolveYue2Adapter(selection.lmAdapterTriggerPath.trim());
    if (!ref) throw new Error(`YuE2 adapter not usable: ${selection.lmAdapterTriggerPath}`);
    setYue2ManualTrigger(ref, selection.lmAdapterTrigger);
    jointEntries.clear();
    warmJointEntries();
    if (Object.keys(selection).length === 2) return { changed: false };
  }
  const persisted = yue2PersistedSelection();
  const sel: Yue2Selection = {
    lm: selection.lm ?? persisted.lm,
    vae_variant: (selection.vae as Yue2Selection['vae_variant']) ?? (persisted.vae_variant as Yue2Selection['vae_variant']),
  };

  // A pre-two-slot caller sending the old flat `lmAdapter` still works: route
  // it to whichever half the catalogue says the file trains. An unknown file
  // goes to NAR, which is what the single-slot picker always meant.
  const routed: Record<string, string> = { ...selection };
  if (typeof selection.lmAdapter === 'string') {
    const ref = selection.lmAdapter.trim();
    const kind = ref ? (yue2AdapterKindOf(ref) ?? 'nar') : 'nar';
    const Slot = kind === 'ar' ? 'Ar' : 'Nar';
    if (routed[`lmAdapter${Slot}`] === undefined) routed[`lmAdapter${Slot}`] = ref;
    if (selection.lmAdapterScale !== undefined && routed[`lmAdapter${Slot}Scale`] === undefined) {
      routed[`lmAdapter${Slot}Scale`] = selection.lmAdapterScale;
    }
    // An explicit clear on the legacy key clears BOTH halves: the old picker
    // had one "None", and it meant no adapter at all.
    if (!ref) {
      for (const k of YUE2_ADAPTER_SLOTS) {
        const S = k === 'ar' ? 'Ar' : 'Nar';
        if (routed[`lmAdapter${S}`] === undefined) routed[`lmAdapter${S}`] = '';
      }
    }
  }

  const { next } = resolveSlots(routed, persisted.adapters);

  const wantStack = yue2StackFrom(next);
  const haveStack = yue2StackFrom(persisted.adapters);

  // EngineBackend's interface requires `changed`; derived from the persisted values.
  const changed = (sel.lm ?? '') !== persisted.lm
    || (sel.vae_variant ?? '') !== persisted.vae_variant
    || yue2AdapterKey(wantStack) !== yue2AdapterKey(haveStack);

  // The picker sets the DEFAULT for jobs submitted from now on and nothing
  // else (#204): queued jobs carry their own pick, and the engine applies a
  // job's pick when that job starts. Pushing this to the engine here would
  // tear down weights that queued renders still need.
  setSetting(LM_TYPE_SETTING, sel.lm ?? '');
  setSetting(VAE_VARIANT_SETTING, sel.vae_variant ?? '');
  // Only validated picks reach here: resolveSlots throws on a bad one.
  for (const kind of YUE2_ADAPTER_SLOTS) {
    setSetting(SLOT_PATH_SETTING[kind], next[kind].path);
    setSetting(SLOT_SCALES_SETTING[kind], JSON.stringify(next[kind].scales));
  }
  if (changed) {
    const named = wantStack.length
      ? wantStack.map(a => path.basename(a.path)).join(' + ')
      : '(none)';
    console.log(`[Backends] YuE2 default for new jobs: lm_type=${sel.lm || '(auto)'}`
      + ` vae_variant=${sel.vae_variant || '(auto)'} lm_adapter=${named}`);
  }
  return { selected: true, lm_type_want: sel.lm ?? '', vae_variant: sel.vae_variant ?? '', changed };
}

// ── Persisted selection replay ──────────────────────────────────────────────

/** Push the persisted selection back into the engine if it has drifted.
 *
 *  Same contract as MM3's reconcileSelection(), for the same reason: the
 *  engine's own `requested` fields reset to '' when ace-server restarts, which
 *  makes them an exact drift signal rather than a guess. Without this a
 *  restart silently drops the adapter pick and the next generation renders the
 *  base model while the picker still shows the adapter — the MM3 trap
 *  (project-mm3-selection-engine-only), one family over.
 *
 *  Idempotent, so it is safe on both a cold boot and a crash-respawn. */
async function reconcileSelection(props: Yue2Props | null, stale: boolean): Promise<void> {
  // A stale manifest means the props probe timed out, which nearly always
  // means a generation holds the engine mutex. Re-selecting then would block
  // and could evict weights out from under the running job.
  if (stale || !props) return;

  const want = yue2PersistedSelection();
  // Only slots whose file is still on disk. A pick that has been deleted since
  // must not be replayed: the engine would refuse the load, and the refusal
  // would land on the next generation rather than here.
  const stack: Yue2AdapterRef[] = [];
  for (const kind of YUE2_ADAPTER_SLOTS) {
    const slot = want.adapters[kind];
    if (!slot.path) continue;
    const resolved = resolveYue2Adapter(slot.path);
    if (resolved) stack.push({ path: resolved, scales: slot.scales });
  }
  if (!want.lm && !want.vae_variant && stack.length === 0) return;  // never chosen — the engine default is right

  // Only ask for an LM type the engine can actually see; a file deleted since
  // the choice was made must fall back, not wedge the poll on a 400.
  const lmSeen = !want.lm
    || (props.variants?.lm?.available?.some(f => f.type === want.lm) ?? false);
  const targetLm = lmSeen ? want.lm : '';

  const lmDrifted = targetLm !== (props.variants?.lm?.requested ?? '');
  const legacyKey = yue2EngineIsPreDials(props);
  const adapterDrifted = yue2AdapterKey(stack, legacyKey) !== (props.adapter?.requested ?? '');
  if (!lmDrifted && !adapterDrifted) return;

  const sel: Yue2Selection = { lm: targetLm };
  if (isYue2VaeVariant(want.vae_variant)) {
    sel.vae_variant = want.vae_variant;
  }
  // Only speak about the adapter when there is something to say: replaying the
  // stack we hold, or clearing one the engine has but we do not.
  if (stack.length > 0) {
    sel.lm_adapter = stack;
  } else if (props.adapter?.requested) {
    sel.lm_adapter = null;
  }

  try {
    await yue2SelectModel(sel);
    const named = stack.length ? stack.map(a => path.basename(a.path)).join(' + ') : '(none)';
    console.log('[Backends] YuE2 restored persisted models:'
      + ` lm_type=${targetLm || '(auto)'} lm_adapter=${named}`);
  } catch (err: any) {
    // Advisory: a failed restore leaves the engine on its defaults, which
    // still generate. Logging beats throwing out of a capability poll.
    console.warn('[Backends] YuE2 selection restore failed:', err?.message || err);
  }
}

/** Called once when the engine reports ready, and again after every engine
 *  restart (server/src/index.ts), so the persisted choice is in force before
 *  the first generation rather than after the UI happens to poll. */
export async function restoreYue2Selection(): Promise<void> {
  const { props, stale } = await yue2Props();
  await reconcileSelection(props, stale);
}

export const yue2Backend: EngineBackend = {
  id: 'yue2',
  displayName: 'YuE2',
  resourcePool: 'gpu',
  lifecycle: {
    // No process of its own — a model family inside ace-server, same as MM3.
    async start() { /* no separate process — ace-server owns the lifecycle */ },
    async stop() { await yue2Unload(); },
    status,
  },
  capabilities,
  models,
  selectModel,
  operations: YUE2_OPERATIONS,
  resolveRequest,
  async generate(job: GenerationJob, ctx: GenerationContext): Promise<GenerationOutcome> {
    if (!job.coalescedInto && job.status !== 'cancelled') {
      const pick = yue2PickFromModels(job.envelope.models);
      await yue2Preflight({ lm_type: pick.lm, vae_variant: pick.vae_variant });
      // An earlier attempt may have left its winning re-plan seed in params.
      if (ctx.attempt.attempt > 1 && !ctx.envelope.policy.retry.reseedOnRetry) job.params.seed = ctx.envelope.submission.seed;
    }
    // A job another job already rendered inside its batch comes back as it
    // is; runYue2Generation returns at once when coalescedInto is set.
    await runYue2Generation(job, {
      attempt: ctx.attempt,
      pollUntilDone: ctx.pollUntilDone,
      signal: ctx.signal,
      pendingJobs: ctx.pendingJobs,
      releaseLane: ctx.releaseLane,
      nextLaneFamily: ctx.nextLaneFamily,
      runOnLane: ctx.runOnLane,
      assignFollower: ctx.assignFollower,
    });
    return outcomeFromJob(job);
  },
  // v1 choice per docs/plans/yue2/06-engine-port-plan.md §7 Residency: YuE2
  // has no engine-side cross-family arbitration code (unlike MM3's
  // mm3_arbitrate_vram), so the shared Node eviction runner handles it —
  // same value and same reasoning as ACE's.
  arbitratesResidencyInEngine: false,
  /** Model-residency arbitration: frees YuE2's ~8 GB when the active backend
   *  switches away, so it never sits in VRAM next to another family. No
   *  keepCaches concept to preserve (no AR-cache analog in v1). */
  async releaseVram() {
    // The engine finishes every render already queued on the NAR lane before
    // it unloads (#204), so give it the drain timeout, and say so if it never
    // confirms: the next family must not load next to resident YuE2 weights.
    const r = await yue2Unload(TIMEOUT_DRAIN);
    if (!r?.unloaded) throw new Error('YuE2 unload was not confirmed by the engine');
    console.log(`[Backends] YuE2 unloaded (${(r.freed_mb ?? 0).toFixed(0)} MB freed)`);
  },
};
