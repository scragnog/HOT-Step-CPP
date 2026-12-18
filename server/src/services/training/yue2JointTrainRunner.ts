// Explicit AITK YuE2 joint trainer bridge. This is deliberately separate from
// the legacy NAR/AR runners: a missing prepared dataset must fail, never fall
// back to a legacy cache or silently change the requested training method.
import fs from 'fs';
import path from 'path';
import {
  emitProgress,
  finishJob,
  isCancelled,
  pushEvent,
  type TrainingJob,
} from './labelingQueue.js';
import type { TrainingStreamEvent } from './types.js';
import { buildGpuEnv, selectedGpuMemoryMB } from '../gpuDevices.js';

const PARALLEL_PREVIEW_MIN_VRAM_MB = 28 * 1024;
import { log, runYue2AceTrain, YUE2_IDLE_MS, type RelayState } from './yue2TrainRunner.js';
import {
  checkpointRecords,
  isCheckpointLadder,
  listYue2AitkRuns,
  recordYue2AitkRun,
  yue2JointWeight,
} from './yue2AitkRuns.js';
import { yue2JointStepLoss } from './yue2JointLoss.js';
import { runYue2PlanCheck, type Yue2PlanCheckOptions } from './yue2PlanCheck.js';
import {
  renderYue2JointPreview,
  listYue2JointPreviews,
  Yue2PreviewCleanupError,
  yue2PreviewTrack,
} from './yue2JointPreview.js';
import { yue2Unload } from '../backends/yue2/client.js';
import { yue2StyleNormsForRun } from '../backends/yue2/scoreHealth.js';
import { ensureYue2PreparedDataset } from './yue2AutoPrepare.js';
import { selectYue2Audio, yue2StagedNames } from './yue2AudioStaging.js';
import { YUE2_MANIFEST_MAX_BYTES, YUE2_MANIFEST_LIMIT_ERROR } from './yue2ManifestLimit.js';
import { FIXED_RECIPE_CAPTION_GRAMMAR } from './fixedRecipeCaption.js';
import { YUE2_JOINT_FIXED_RECIPE_DROPOUTS } from '../../contracts/trainingRecipes.js';
import { getDataset } from './datasetsRepo.js';
import { buildSamples } from './datasetScan.js';
import { getDb } from '../../db/database.js';
import { config } from '../../config.js';
import {
  availableYue2Bases,
  yue2AdapterHome,
  yue2LmTypeOfCheckpoint,
  yue2ModelDir,
  yue2TrainCompanion,
} from './yue2Train.js';
import { engineGpuBackend, type EngineGpuBackend } from './aceTrain.js';
import {
  CALIBRATION_REFERENCE_MINUTES,
  type Yue2Calibration,
  archiveYue2TrainLogs,
  listYue2TrainLogs,
  noteYue2TrainLog,
} from './datasetProfile.js';

// ── Base checkpoint: ConvRot or a trainer-compatible YuE2 GGUF ────────────
//
// The joint trainer takes either the raw ConvRot checkpoint (CUDA only: its
// linears are the CONVROT8 op) or a yue2-lm-*.gguf, on any backend. ConvRot
// is the default where it can run, the recipe was tuned on it; elsewhere the
// default is the proven GGUF (bf16), then the largest installed.

export const YUE2_JOINT_CONVROT = 'convrot';

export function yue2ConvRotCheckpoint(): string {
  return path.join(yue2ModelDir(), 'yue2_3b_int8_convrot.safetensors');
}

export interface Yue2JointBase {
  id: string;
  file: string;
  bytes: number;
  convrot: boolean;
  runnable: boolean;
}

/** Every installed yue2_<name>_int8_convrot.safetensors, with the engine's LM
 *  type as id: 'convrot' for the 3B, '<name>-convrot' (underscores as dashes)
 *  otherwise. Mirrors yue2_enumerate_convrot in engine/src/yue2/yue2-model.h. */
export function yue2ConvRotCheckpoints(): { id: string; file: string }[] {
  let names: string[] = [];
  try {
    names = fs.readdirSync(yue2ModelDir());
  } catch {
    return [];
  }
  return names
    .flatMap((n) => {
      if (!n.endsWith('_int8_convrot.safetensors')) return [];
      const id = yue2LmTypeOfCheckpoint(n);
      if (!id) return [];
      return [{ id, file: path.join(yue2ModelDir(), n) }];
    })
    .sort(
      (a, b) =>
        Number(b.id === YUE2_JOINT_CONVROT) - Number(a.id === YUE2_JOINT_CONVROT) ||
        a.id.localeCompare(b.id),
    );
}

export function yue2JointBases(backend: EngineGpuBackend = engineGpuBackend()): Yue2JointBase[] {
  const convrotRuns = backend === 'cuda' || backend === 'unknown';
  const out: Yue2JointBase[] = [];
  for (const c of yue2ConvRotCheckpoints()) {
    let bytes = 0;
    try {
      bytes = fs.statSync(c.file).size;
    } catch {
      continue;
    }
    out.push({ id: c.id, file: c.file, bytes, convrot: true, runnable: convrotRuns });
  }
  for (const { id, file, bytes } of availableYue2Bases()) {
    out.push({ id, file, bytes, convrot: false, runnable: true });
  }
  return out;
}

export function defaultYue2JointBase(bases: Yue2JointBase[] = yue2JointBases()): string {
  return bases.find((b) => b.runnable)?.id ?? YUE2_JOINT_CONVROT;
}

/** The checkpoint file for a base id ('' = the default), or an error. */
export function resolveYue2JointBase(asked: string): { checkpoint: string } | { error: string } {
  const bases = yue2JointBases();
  const id = asked || defaultYue2JointBase(bases);
  const base = bases.find((b) => b.id === id);
  if (!base) {
    return {
      error:
        id === YUE2_JOINT_CONVROT
          ? `raw ConvRot checkpoint is missing: ${yue2ConvRotCheckpoint()}. Install it, or pick a GGUF base.`
          : `YuE2 base "${id}" is not installed (no yue2-lm-${id}.gguf in ${yue2ModelDir()}).`,
    };
  }
  if (!base.runnable)
    return {
      error: 'The ConvRot checkpoint needs a CUDA build of the engine. Pick a GGUF base instead.',
    };
  return { checkpoint: base.file };
}

/** The ggml device this build trains on when the request names none. */
export function defaultYue2JointDevice(backend: EngineGpuBackend = engineGpuBackend()): string {
  return backend === 'vulkan'
    ? 'Vulkan0'
    : backend === 'metal'
      ? 'MTL0'
      : backend === 'cpu' || backend === 'hip'
        ? 'CPU'
        : 'CUDA0';
}
import { refreshYue2PresetsForJointCheckpoint } from './lyricStudioExport.js';

export interface ResolvedYue2JointTrainOptions {
  checkpoint: string;
  dataset: string;
  /** JSON style norms the trainer writes into both adapter headers. */
  styleNorms?: string;
  outDir: string;
  steps: number;
  saveEvery: number;
  seed: number;
  device: string;
  gpuUuid?: string;
  resume?: string;
  /** Verified continuation of an indexed run, rather than a new refinement. */
  continuation?: { jobId: string; createdAt: number };
  datasetSlug?: string;
  spawnEnv?: NodeJS.ProcessEnv;
  preview?: import('./types.js').Yue2JointPreviewOptions;
  alignment?: import('./types.js').Yue2AlignmentOptions;
  pauseAt?: number;
  /** Live interval edits the trainer re-reads between steps (GH #307), and
   *  the edit revision these arguments already carry. */
  paramsFile?: string;
  paramsRev?: number;
  preparation?: import('./yue2AitkPrepareRunner.js').ResolvedYue2AitkPrepareOptions;
  /** Optimizer: native CUDA AdamW8bit (default) or the shared LmOptim path
   *  ('adamw-lm' is AdamW on that path: fp32 moments, warmup+cosine). */
  optimizer?: 'adamw' | 'adamw-lm' | 'prodigy' | 'muon';
  /** Cautious update mask (LmOptim optimizers only; the engine refuses it
   *  under the native adamw). */
  cautious?: boolean;
  prodigyD0?: number;
  muonLrScale?: number;
  muonNsSteps?: number;
  /** LoRA rank / alpha; engine defaults are 32 / 32.0. Under adapterType
   *  'lokr', rank is unused and alpha is the LoKr alpha (engine default: the
   *  LoKr dim, i.e. scale 1). */
  rank?: number;
  alpha?: number;
  /** 'lora' (default), 'dora' (LoRA pairs plus a trained magnitude per output
   *  row; rank/alpha as LoRA) or 'lokr': kron-factor sites, dim/factor as in the DiT
   *  trainer. Engine defaults dim 32 / factor 8 (the DiT's 512/6 is larger
   *  than a rank-64 LoRA at YuE2's dims). */
  adapterType?: 'lora' | 'lokr' | 'dora';
  lokrDim?: number;
  lokrFactor?: number;
  /** 'loss' trains until the windowed composite loss <= targetLoss; 'kl' until
   *  the windowed AR KL to base >= targetKl. steps is the cap either way. */
  stopMode?: 'steps' | 'loss' | 'kl';
  targetLoss?: number;
  targetKl?: number;
  /** Advanced planner/optimizer knobs. Every one is optional and, when
   *  omitted, the engine's own default applies (lr 1e-4, weight decay 1e-4,
   *  KL 0.2, ABC dropout 0.5, planner scale 1.0). */
  lr?: number;
  weightDecay?: number;
  klWeight?: number;
  abcDropout?: number;
  /** Trigger-only style with this probability. Needs a dataset prepared after
   *  2026-09-20 (trigger-only prefixes); the engine refuses otherwise. */
  captionDropout?: number;
  plannerLrScale?: number;
  /** The decoder (NAR) half's lr multiple. LoKr ships 0.5: under Prodigy the
   *  NAR otherwise overcooks before the AR reaches its KL target. */
  narLrScale?: number;
  /** How the KL stop reads ar_kl: the engine's 20-step mean (default) or a
   *  30-step least-squares trend read at the current step (no lag). */
  targetKlMode?: 'mean' | 'trend';
  /** KL stop only: freeze the planner when it reaches targetKl and train the
   *  decoder alone for this many more steps (steps stays the cap). The KL
   *  checkpoint is still saved. 0/absent = end the run at the KL. */
  narExtraSteps?: number;
  /** Held-out planner gate (GH #316). Needs narExtraSteps (the decoder's
   *  budget once the planner freezes). holdoutIds name the songs by manifest
   *  id; holdoutItems are their indices in the prepared manifest, resolved
   *  when the run starts and kept in the record so a resume reuses the split. */
  plannerGate?: Yue2PlannerGate;
  /** false keeps the engine running during training (generation stays
   *  available and shares the GPU). Absent/true stops it, as before. */
  stopEngine?: boolean;
  /** Spike guard: skip updates above spikeFactor x the recent median gradient
   *  norm; spikeStop skips within spikeStopWindow steps end the run. */
  spikeFactor?: number;
  spikeStop?: number;
  spikeStopWindow?: number;
  /** Decoder stop: once the planner is frozen, end the run at a checkpoint
   *  where the reconstruction meter improved by less than reconStop (a
   *  fraction) over the last reconStopWindow checkpoints. 0/absent = off. */
  reconStop?: number;
  reconStopWindow?: number;
  /** Decoder stop by value: a checkpoint at or under this reconstruction ends the run. */
  reconTarget?: number;
  /** Decoder-only checkpoint thinning: once the planner is frozen, a routine
   *  (non-rung) checkpoint is deleted as soon as a later one lands unless its
   *  nar_recon improved on the best kept reading by at least this fraction.
   *  The newest checkpoint is never deleted (deletion is always deferred to
   *  the next checkpoint). 0/absent = keep every checkpoint, as before. */
  reconKeepDelta?: number;
  /** Refinement: resume with the reconstruction window empty (the run may
   *  have ended on the recon stop; its readings would fire it again). */
  reconReset?: boolean;
  /** Planner refinement (with resume): train the planner on past its freeze
   *  to the KL ceiling (targetKl), saving a rung checkpoint every
   *  klCheckpointEvery of KL for a listener to compare. */
  unfreezePlanner?: boolean;
  klCheckpointEvery?: number;
  /** Refinement pacing: warmup steps from the unfreeze; halve the rate when a rung is jumped. */
  refineWarmup?: number;
  rungAdaptiveLr?: boolean;
  /** Learning-rate schedule (LmOptim optimizers). Absent = the engine's
   *  cosine. wsd's tail is triggered by the KL/recon stops or the cap. */
  lrSchedule?: 'cosine' | 'cosine-floor' | 'constant' | 'linear' | 'wsd' | 'sgdr';
  lrFloor?: number;
  lrDecaySteps?: number;
  lrDecayShape?: 'linear' | 'cosine';
  /** wsd + KL stop: act at once if the KL passes the target by this during the tail (engine default 0.1; 0 = off). */
  klOvershootMargin?: number;
  lrCycleSteps?: number;
  lrCycleMult?: number;
  /** Multiplies the rate on every optimizer, Prodigy included (--lr is
   *  ignored under Prodigy). Refinements run at a fraction through this. */
  lrScale?: number;
  /** Decoder training window in frames (25/s). Absent/1500 = the reference
   *  60 s crop; 0 = whole song (clamped per song to the context). */
  narCropFrames?: number;
  /** Planner training window: the first N frames of each song. Absent/0 =
   *  whole song. Only bites while the decoder window is a crop. */
  arCropFrames?: number;
  /** The tokenizer's companion decoder adapter, resolved by the job runner
   *  where the engine looks for it; absent = the pristine decoder. Recorded
   *  in the run options so a resume can tell which decoder it started on. */
  companion?: string;
  /** Training method. 'tuned' (absent) is the recipe every run before
   *  2026-09-27 used; 'base-matched' trains the way the YuE2 report says the
   *  base was trained (docs/plans/yue2/31-base-matched-training.md), through
   *  the knobs below, applied by applyBaseMatchedRecipe. Recorded so the run
   *  index and the adapter card can say which. */
  method?: 'tuned' | 'base-matched' | 'fixed-recipe';
  /** Dataset-Calibrated Training (opt-in): how the album's profile resized
   *  steps and saveEvery. Absent on every run that did not opt in. */
  calibration?: Yue2Calibration;
  /** Linear warmup steps (LmOptim optimizers and the native AdamW). */
  warmup?: number;
  /** Planner CE weight against the flow loss (engine default 1.0; the base trained at 0.25). */
  arLossWeight?: number;
  /** Adam betas on every optimizer path (engine defaults 0.9 / 0.999; the base trained at 0.9 / 0.95). */
  beta1?: number;
  beta2?: number;
  /** 'base': CE only on tokens the model generates at inference (report eq. 5). Engine default 'tuned'. */
  arTargets?: 'tuned' | 'base';
  /** Songs per optimizer update (engine default 1). Needs cursorWeight 0 above 1. */
  gradAccum?: number;
  /** Condition dropout rates: text-dropped, lyric-dropped, unconditional
   *  prompt variants. Need a dataset prepared on or after 2026-09-27, no
   *  captionDropout, cursorWeight 0; sum at most 1. */
  textDropout?: number;
  lyricDropout?: number;
  bothDropout?: number;
  /** Plan-check planner stop: every `every` steps while the planner is live,
   *  pause, have the checkpoint's planner write `plans` plans, and freeze the
   *  planner at the LAST checkpoint whose failure rate stayed within `margin`
   *  of the base planner's. Needs narExtraSteps (the decoder's budget after
   *  the freeze). caption/lyrics default to a training song's. */
  planCheck?: { every: number } & Partial<Yue2PlanCheckOptions>;
  /** Segment-level: resume with the planner frozen at the resumed step. */
  freezePlannerNow?: boolean;
  /** After a successful main run: start a planner refinement of it with the
   *  Refine tab's defaults (the server posts to its own route, so it works
   *  with the browser closed). Never set on a refinement itself. */
  autoRefine?: boolean;
}

/** The base-matched recipe (docs/plans/yue2/31-base-matched-training.md,
 *  decisions of 2026-09-27). `forced` is what the method means and cannot be
 *  edited: no KL anchor, no KL/recon stops, no planner freeze, one rate for
 *  both halves, no lyric timing, plain AdamW with the report's betas.
 *  `defaults` are the knobs the card exposes for it, applied only where the
 *  request leaves them blank. Values with no base equivalent (adapter type,
 *  rank, alpha, seed, steps) come from the request untouched. */
/** Preview lyrics default to the dataset's newest Lyric Studio generation:
 *  new lyrics in the artist's voice test the adapter on a song it has not
 *  memorised. Resolved once per run so every rung sings the same words. The
 *  caption still comes from the dataset, since that is what training saw. An
 *  explicit lyrics override or lyricsSource 'dataset' skips this, and a dataset
 *  with no Lyric Studio set or no generations keeps its own lyrics. */
function withGeneratedPreviewLyrics<T extends { lyrics?: string; lyricsSource?: 'dataset' }>(
  job: TrainingJob,
  preview: T | undefined,
): T | undefined {
  if (!preview || preview.lyrics || preview.lyricsSource === 'dataset') return preview;
  const row = datasetGenerationLyrics(getDataset(job.datasetId));
  if (!row) return preview;
  log(
    job,
    'info',
    `Preview lyrics: Lyric Studio generation #${row.id}${row.title ? ` "${row.title}"` : ''} (caption from the dataset)`,
  );
  return { ...preview, lyrics: row.lyrics };
}

/** The newest Lyric Studio generation for a dataset's artist. A dataset pushed to a training worker has no
 *  Lyric Studio set here; the controlling machine resolved its generation and sent it alongside. HeartMuLa's
 *  checkpoint previews use the same lookup. */
export function datasetGenerationLyrics(
  ds: { lyricsSetId?: number; sourceDir?: string } | null | undefined,
): GenerationLyrics | undefined {
  return ds?.lyricsSetId
    ? latestGenerationLyrics(ds.lyricsSetId)
    : readPushedPreviewLyrics(ds?.sourceDir);
}

export const PUSHED_PREVIEW_LYRICS = '_hotstep-preview-lyrics.json';
export type GenerationLyrics = { id: number; title: string; lyrics: string };

/** The newest Lyric Studio generation with lyrics for a lyrics set. */
export function latestGenerationLyrics(setId: number): GenerationLyrics | undefined {
  try {
    return getDb()
      .prepare(
        `SELECT g.id AS id, g.title AS title, g.lyrics AS lyrics FROM generations g
      JOIN profiles p ON p.id = g.profile_id
      WHERE p.lyrics_set_id = ? AND trim(g.lyrics) <> '' ORDER BY g.created_at DESC, g.id DESC LIMIT 1`,
      )
      .get(setId) as GenerationLyrics | undefined;
  } catch {
    return undefined;
  }
}

function readPushedPreviewLyrics(sourceDir: string | undefined): GenerationLyrics | undefined {
  if (!sourceDir) return undefined;
  try {
    const row = JSON.parse(
      fs.readFileSync(path.join(sourceDir, PUSHED_PREVIEW_LYRICS), 'utf-8'),
    ) as GenerationLyrics;
    return typeof row?.lyrics === 'string' && row.lyrics.trim() ? row : undefined;
  } catch {
    return undefined;
  }
}

/** The held-out planner gate's settings (see ResolvedYue2JointTrainOptions). */
export interface Yue2PlannerGate {
  every: number;
  minEpochs: number;
  patience: number;
  epsilon: number;
  evalSeed: number;
  holdoutIds: string[];
  holdoutItems?: number[];
}
/** Starting settings, not validated ones. */
export const PLANNER_GATE_DEFAULTS = Object.freeze({
  every: 10,
  minEpochs: 5,
  patience: 3,
  epsilon: 0.001,
  evalSeed: 42,
  share: 0.2,
  minSongs: 3,
});

/** The default hold-out: 20% of the songs rounded up, at least 3, picked by a
 *  seeded shuffle of the sorted ids so the same songs come back for the same
 *  seed. Fails when no training song would be left. */
export function planPlannerGateHoldout(
  ids: string[],
  seed: number,
): { holdoutIds: string[] } | { error: string } {
  const sorted = [...new Set(ids)].sort();
  const count = Math.max(
    PLANNER_GATE_DEFAULTS.minSongs,
    Math.ceil(sorted.length * PLANNER_GATE_DEFAULTS.share),
  );
  if (sorted.length - count < 1)
    return {
      error: `The planner gate holds out ${count} songs and needs at least one more to train on; this dataset has ${sorted.length}.`,
    };
  let a = seed >>> 0;
  const rand = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (let i = sorted.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [sorted[i], sorted[j]] = [sorted[j], sorted[i]];
  }
  return { holdoutIds: sorted.slice(0, count).sort() };
}

/** The ids preprocessing will give the dataset's songs, read from the current
 *  source inventory and not from any cache, so the card can show the split
 *  before the first stage runs and a cache never hides a changed song. Staged
 *  names are the manifest source names, which become the prepared item ids;
 *  the engine skips the server's old `.engine.wav` conversions. */
export function yue2GateSongIds(samples: Parameters<typeof selectYue2Audio>[0]): string[] {
  const files = selectYue2Audio(samples).files;
  const names = yue2StagedNames(files);
  return files.map((s) => names.get(s.relPath)!).filter((name) => !/\.engine\.wav$/i.test(name));
}

/** What GET /datasets/:id/yue2-joint-holdout answers. */
export function yue2PlannerGatePreview(
  samples: Parameters<typeof selectYue2Audio>[0],
  seed: number,
): { songs: number; holdoutIds: string[]; training: number; error?: string } {
  const ids = yue2GateSongIds(samples);
  if (!ids.length)
    return {
      songs: 0,
      holdoutIds: [],
      training: 0,
      error: 'This dataset has no included audio files.',
    };
  const pick = planPlannerGateHoldout(ids, seed);
  if ('error' in pick) return { songs: ids.length, holdoutIds: [], training: 0, error: pick.error };
  return {
    songs: ids.length,
    holdoutIds: pick.holdoutIds,
    training: ids.length - pick.holdoutIds.length,
  };
}

/** Map held-out ids to indices in the prepared manifest. A saved split (resume)
 *  is only reused when the same ids still sit at the same indices. */
export function resolvePlannerGateItems(
  manifestIds: string[],
  gate: Yue2PlannerGate,
): number[] | { error: string } {
  const items = gate.holdoutIds.map((id) => manifestIds.indexOf(id));
  const missing = gate.holdoutIds.filter((_, i) => items[i] < 0);
  if (missing.length)
    return { error: `Held-out songs are not in the prepared dataset: ${missing.join(', ')}` };
  if (
    gate.holdoutItems &&
    (gate.holdoutItems.length !== items.length || gate.holdoutItems.some((v, i) => v !== items[i]))
  )
    return {
      error: 'The prepared dataset no longer matches the held-out split of the run being resumed.',
    };
  if (manifestIds.length - items.length < 1)
    return { error: 'The planner gate would leave no song to train on.' };
  return items;
}

export const BASE_MATCHED_FORCED = Object.freeze({
  method: 'base-matched',
  stopMode: 'steps',
  targetKl: undefined,
  targetLoss: undefined,
  targetKlMode: undefined,
  narExtraSteps: 0,
  klWeight: 0,
  captionDropout: 0,
  plannerLrScale: 1,
  narLrScale: 1,
  cursorWeight: 0,
  spikeFactor: 0,
  spikeStop: 0,
  reconStop: 0,
  reconTarget: 0,
  reconKeepDelta: undefined,
  klCheckpointEvery: undefined,
  planCheck: undefined,
  refine: undefined,
  refinePlanner: undefined,
  freezePlannerNow: undefined,
  unfreezePlanner: undefined,
  autoRefine: false,
  lrSchedule: 'cosine-floor',
  lrFloor: 0.1,
  arTargets: 'base',
} as const);
export const BASE_MATCHED_DEFAULTS = Object.freeze({
  // The optimizer is the card's choice since 2026-09-29; AdamW on the graph
  // optimizer (the cosine-floor schedule runs on it) is the presets' pick.
  optimizer: 'adamw-lm',
  lr: 1e-4,
  weightDecay: 0.1,
  beta1: 0.9,
  beta2: 0.95,
  abcDropout: 0.5,
  narCropFrames: 1500,
  arLossWeight: 0.25,
  gradAccum: 4,
  textDropout: 0.1,
  lyricDropout: 0.1,
  bothDropout: 0.1,
  /** Warmup as a share of the step count (the base's joint phase warmed up over ~3%). */
  warmupFraction: 0.03,
} as const);
export function applyBaseMatchedRecipe(body: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...body };
  const blank = (key: string) => out[key] === undefined || out[key] === null || out[key] === '';
  for (const [key, value] of Object.entries(BASE_MATCHED_DEFAULTS))
    if (key !== 'warmupFraction' && blank(key)) out[key] = value;
  if (blank('warmup')) {
    const steps = Number(out.steps);
    out.warmup =
      Number.isInteger(steps) && steps > 0
        ? Math.max(1, Math.round(steps * BASE_MATCHED_DEFAULTS.warmupFraction))
        : 1;
  }
  return { ...out, ...BASE_MATCHED_FORCED };
}

/** The retained NAR-only and AR-only endpoints train plain LoRA. DoRA exists
 *  only in the joint trainer, so a request for it there is refused, not dropped. */
export function legacyYue2DoraError(body: Record<string, unknown>): string | null {
  return body.adapterType === 'dora' || body.dora === true
    ? 'DoRA is only available in joint YuE2 training; this legacy endpoint trains LoRA.'
    : null;
}

/** Fixed joint-training recipe: bf16 base, rank-64 LoRA, one song per update. */
export function applyFixedRecipe(body: Record<string, unknown>): Record<string, unknown> {
  // bf16 is the default and the ear-tested base; a chosen GGUF or ConvRot base is kept.
  return {
    ...body,
    method: 'fixed-recipe',
    base: typeof body.base === 'string' && body.base ? body.base : 'bf16',
    steps: 1500,
    seed: 42,
    saveEvery: 200,
    adapterType: 'lora',
    rank: 64,
    alpha: 64,
    optimizer: 'adamw-lm',
    cautious: false,
    lr: 1e-4,
    weightDecay: 0.01,
    beta1: 0.9,
    beta2: 0.999,
    lrSchedule: 'constant',
    warmup: 0,
    plannerLrScale: 0.5,
    narLrScale: 1,
    stopMode: 'steps',
    targetLoss: undefined,
    targetKl: undefined,
    arLossWeight: 0.5,
    klWeight: 0.2,
    arTargets: 'tuned',
    gradAccum: 1,
    arCropFrames: 0,
    narCropFrames: 1500,
    ...YUE2_JOINT_FIXED_RECIPE_DROPOUTS,
    lyricTiming: false,
    alignmentEnabled: false,
    cursorWeight: 0,
    narExtraSteps: 0,
    spikeFactor: 0,
    reconStop: 0,
    reconTarget: 0,
    planCheck: undefined,
    autoRefine: false,
    lrScale: 1,
    refine: undefined,
    refinePlanner: undefined,
    freezePlannerNow: undefined,
    unfreezePlanner: undefined,
    klCheckpointEvery: undefined,
  };
}

/** The Refine tab's defaults, as one request body. Kept here so the
 *  automatic chain and the tab start the same job. */
export function autoRefineRequest(sourceJobId: string, lastStep: number): Record<string, unknown> {
  return {
    trainingMethod: 'aitk',
    refinePlanner: true,
    resumeRunId: sourceJobId,
    resumeStep: lastStep,
    steps: lastStep + 1000,
    stopMode: 'kl',
    targetKl: 2.0,
    klCheckpointEvery: 0.1,
    refineLrScale: 0.1,
    stopEngine: false,
    spikeFactor: 5,
    spikeStop: 3,
    spikeStopWindow: 20,
    autoPrepare: false,
    checkpoint: '',
    output: '',
    preview: {
      enabled: true,
      everySteps: 0,
      takes: 2,
      seconds: 300,
      seed: 424242,
      previewMaxFrames: 7500,
      baseline: false,
      control: false,
      parallel: true,
      sharedSheet: true,
      odeSteps: 12,
      narCacheRatio: 0,
    },
  };
}

/** Route and native runner share the public stop-mode contract. */
export function parseYue2JointStopMode(value: unknown): 'steps' | 'loss' | 'kl' | null {
  return value === undefined || value === 'steps'
    ? 'steps'
    : value === 'loss'
      ? 'loss'
      : value === 'kl'
        ? 'kl'
        : null;
}

export function buildYue2JointTrainArgs(o: ResolvedYue2JointTrainOptions): string[] {
  const args = [
    'yue2-joint-train',
    '--checkpoint',
    o.checkpoint,
    '--dataset',
    o.dataset,
    '--output',
    o.outDir,
    '--steps',
    String(o.steps),
    '--save-every',
    String(o.saveEvery),
    '--seed',
    String(o.seed),
    '--device',
    o.device,
  ];
  // Decoder drift and reconstruction meters at every checkpoint (meters.json),
  // ~5 s a reading. The flag also keeps the frozen-teacher forward running
  // for the planner's KL to base, about 7% of every update; base-matched
  // pays it too, for reference (2026-10-06).
  if (o.method !== 'fixed-recipe') args.push('--nar-drift');
  if (o.rank !== undefined) args.push('--rank', String(o.rank));
  if (o.alpha !== undefined) args.push('--alpha', String(o.alpha));
  if (o.adapterType === 'dora') args.push('--adapter-type', 'dora');
  if (o.adapterType === 'lokr') {
    args.push('--adapter-type', 'lokr');
    if (o.lokrDim !== undefined) args.push('--lokr-dim', String(o.lokrDim));
    if (o.lokrFactor !== undefined) args.push('--lokr-factor', String(o.lokrFactor));
  }
  const optimizer = o.optimizer ?? 'adamw';
  if (optimizer !== 'adamw') {
    args.push('--optimizer', optimizer);
    if (o.cautious) args.push('--cautious');
    if (optimizer === 'prodigy' && o.prodigyD0 !== undefined)
      args.push('--prodigy-d0', String(o.prodigyD0));
    if (optimizer === 'muon') {
      if (o.muonLrScale !== undefined) args.push('--muon-lr-scale', String(o.muonLrScale));
      if (o.muonNsSteps !== undefined) args.push('--muon-ns-steps', String(o.muonNsSteps));
    }
  }
  if (o.method === 'fixed-recipe') args.push('--adam-eps', '1e-6');
  if (o.stopMode === 'loss' && o.targetLoss !== undefined)
    args.push('--target-loss', String(o.targetLoss));
  if (o.stopMode === 'kl' && o.targetKl !== undefined) args.push('--target-kl', String(o.targetKl));
  if (o.stopMode === 'kl' && o.targetKlMode === 'trend') args.push('--target-kl-mode', 'trend');
  if (
    (o.stopMode === 'kl' || o.plannerGate) &&
    o.narExtraSteps !== undefined &&
    o.narExtraSteps > 0
  )
    args.push('--nar-extra-steps', String(o.narExtraSteps));
  // Same flags on every segment and resume: the engine refuses a mismatch.
  const gate = o.plannerGate;
  if (gate) {
    if (!gate.holdoutItems?.length)
      throw new Error(
        'planner gate: held-out songs were not resolved against the prepared dataset',
      );
    args.push(
      '--planner-gate-every',
      String(gate.every),
      '--planner-gate-min-epochs',
      String(gate.minEpochs),
      '--planner-gate-patience',
      String(gate.patience),
      '--planner-gate-epsilon',
      String(gate.epsilon),
      '--holdout-items',
      gate.holdoutItems.join(','),
      '--eval-seed',
      String(gate.evalSeed),
    );
  }
  if (o.lr !== undefined) args.push('--lr', String(o.lr));
  if (o.weightDecay !== undefined) args.push('--weight-decay', String(o.weightDecay));
  if (o.klWeight !== undefined) args.push('--kl-weight', String(o.klWeight));
  if (o.abcDropout !== undefined) args.push('--abc-dropout', String(o.abcDropout));
  if (o.captionDropout !== undefined) args.push('--caption-dropout', String(o.captionDropout));
  if (o.styleNorms) args.push('--style-norms', o.styleNorms);
  if (o.plannerLrScale !== undefined) args.push('--planner-lr-scale', String(o.plannerLrScale));
  if (o.narLrScale !== undefined && o.narLrScale !== 1 && optimizer !== 'muon')
    args.push('--nar-lr-scale', String(o.narLrScale));
  if (o.spikeFactor !== undefined && o.spikeFactor > 0) {
    args.push('--spike-factor', String(o.spikeFactor));
    if (o.spikeStop !== undefined && o.spikeStop > 0)
      args.push('--spike-stop', String(o.spikeStop));
    if (o.spikeStopWindow !== undefined)
      args.push('--spike-stop-window', String(o.spikeStopWindow));
  }
  if (o.reconStop !== undefined && o.reconStop > 0) {
    args.push('--recon-stop', String(o.reconStop));
    if (o.reconStopWindow !== undefined)
      args.push('--recon-stop-window', String(o.reconStopWindow));
  }
  if (o.reconTarget !== undefined && o.reconTarget > 0)
    args.push('--recon-target', String(o.reconTarget));
  if (o.resume && o.reconReset) args.push('--recon-reset');
  if (o.resume && o.unfreezePlanner) args.push('--unfreeze-planner');
  if (o.klCheckpointEvery !== undefined && o.klCheckpointEvery > 0) {
    args.push('--kl-checkpoint-every', String(o.klCheckpointEvery));
    if (o.preview?.enabled && !o.preview.parallel) args.push('--pause-on-kl-mark');
    if (o.refineWarmup !== undefined && o.refineWarmup > 0)
      args.push('--refine-warmup', String(o.refineWarmup));
    if (o.rungAdaptiveLr) args.push('--rung-adaptive-lr');
  }
  if (o.lrSchedule && o.lrSchedule !== 'cosine') {
    args.push('--lr-schedule', o.lrSchedule);
    if (o.lrSchedule === 'cosine-floor' && o.lrFloor !== undefined)
      args.push('--lr-floor', String(o.lrFloor));
    if (o.lrSchedule === 'wsd') {
      if (o.lrDecaySteps !== undefined) args.push('--lr-decay-steps', String(o.lrDecaySteps));
      if (o.lrDecayShape) args.push('--lr-decay-shape', o.lrDecayShape);
      if (o.klOvershootMargin !== undefined)
        args.push('--kl-overshoot-margin', String(o.klOvershootMargin));
    }
    if (o.lrSchedule === 'sgdr') {
      if (o.lrCycleSteps !== undefined) args.push('--lr-cycle-steps', String(o.lrCycleSteps));
      if (o.lrCycleMult !== undefined) args.push('--lr-cycle-mult', String(o.lrCycleMult));
    }
  }
  if (o.lrScale !== undefined && o.lrScale !== 1) args.push('--lr-scale', String(o.lrScale));
  if (o.narCropFrames !== undefined && o.narCropFrames !== 1500)
    args.push('--nar-crop-frames', String(o.narCropFrames));
  if (o.arCropFrames) args.push('--ar-crop-frames', String(o.arCropFrames));
  // Base-matched knobs. Each is only passed off its engine default, so a
  // request without them builds the argument list it always did.
  if (o.warmup !== undefined && o.warmup > 0) args.push('--warmup', String(o.warmup));
  if (o.arLossWeight !== undefined && o.arLossWeight !== 1)
    args.push('--ar-loss-weight', String(o.arLossWeight));
  if (o.beta1 !== undefined && o.beta1 !== 0.9) args.push('--beta1', String(o.beta1));
  if (o.beta2 !== undefined && o.beta2 !== 0.999) args.push('--beta2', String(o.beta2));
  if (o.arTargets === 'base') args.push('--ar-targets', 'base');
  if (o.gradAccum !== undefined && o.gradAccum > 1) args.push('--grad-accum', String(o.gradAccum));
  if (o.textDropout !== undefined && o.textDropout > 0)
    args.push('--text-dropout', String(o.textDropout));
  if (o.lyricDropout !== undefined && o.lyricDropout > 0)
    args.push('--lyric-dropout', String(o.lyricDropout));
  if (o.bothDropout !== undefined && o.bothDropout > 0)
    args.push('--both-dropout', String(o.bothDropout));
  // The tokenizer's companion decoder adapter is part of the decoder whenever
  // it is installed: the engine merges it under every generation, so the
  // adapter trains on the decoder it will render with (2026-09-25).
  if (o.companion) args.push('--companion', o.companion);
  if (o.resume) args.push('--resume', o.resume);
  if (o.resume && o.freezePlannerNow) args.push('--freeze-planner-now');
  if (o.alignment) {
    args.push('--cursor-weight', String(o.alignment.enabled ? o.alignment.cursorWeight : 0));
  }
  if (Number.isInteger(o.pauseAt) && (o.pauseAt as number) > 0) {
    args.push('--pause-at', String(o.pauseAt));
  }
  if (o.paramsFile)
    args.push('--params-file', o.paramsFile, '--params-rev', String(o.paramsRev ?? 0));
  return args;
}

function preparedManifest(pathname: string): string | null {
  if (!fs.existsSync(pathname) || !fs.statSync(pathname).isFile()) {
    return 'prepared schema1 dataset manifest is missing';
  }
  if (fs.statSync(pathname).size > YUE2_MANIFEST_MAX_BYTES) return YUE2_MANIFEST_LIMIT_ERROR;
  try {
    const value = JSON.parse(fs.readFileSync(pathname, 'utf8')) as Record<string, unknown>;
    if (
      value.schema_version !== 1 ||
      value.recipe_version !== 'aitk-yue2-2026-09-16' ||
      value.cot !== 'full' ||
      !Array.isArray(value.items) ||
      typeof value.base_sha256 !== 'string' ||
      typeof value.source_manifest_sha256 !== 'string'
    ) {
      return 'dataset is not a validated joint-training schema1 manifest (run native preparation first)';
    }
  } catch {
    return 'prepared schema1 dataset manifest is not valid JSON';
  }
  return null;
}

function validateOptions(o: ResolvedYue2JointTrainOptions): string | null {
  if (!o.checkpoint || !fs.existsSync(o.checkpoint) || !fs.statSync(o.checkpoint).isFile())
    return `base checkpoint is missing or is not a file: ${o.checkpoint || '(empty)'}`;
  const manifestError = preparedManifest(o.dataset);
  if (manifestError)
    return manifestError === YUE2_MANIFEST_LIMIT_ERROR
      ? manifestError
      : `${manifestError}: ${o.dataset || '(empty)'}`;
  if (o.method === 'fixed-recipe') {
    const prepared = JSON.parse(fs.readFileSync(o.dataset, 'utf8')) as Record<string, unknown>;
    if (prepared.caption_grammar !== FIXED_RECIPE_CAPTION_GRAMMAR)
      return 'Fixed recipe needs a dataset prepared with its caption grammar.';
  }
  if (!o.outDir) return 'Joint training requires a new output directory';
  if (fs.existsSync(o.outDir) && !isYue2JointContinuation(o))
    return `output directory already exists; choose a new directory: ${o.outDir}`;
  if (!fs.existsSync(path.dirname(o.outDir)))
    return `parent directory for joint-training output is missing: ${path.dirname(o.outDir)}`;
  if (!Number.isInteger(o.steps) || o.steps < 1) return 'steps must be a positive integer';
  if (!Number.isInteger(o.saveEvery) || o.saveEvery < 1 || o.saveEvery > o.steps)
    return 'saveEvery must be between 1 and steps';
  if (!Number.isInteger(o.seed) || o.seed < 0) return 'seed must be a non-negative integer';
  if (o.seed > 0xffffffff) return 'seed must fit uint32';
  if (o.steps > 0x7fffffff) return 'steps must fit int32';
  if (!/^((CUDA|Vulkan|MTL)[0-9]+|CPU)$/i.test(o.device))
    return 'device must be a ggml device such as CUDA0, Vulkan0, MTL0 or CPU';
  if (
    o.optimizer &&
    o.optimizer !== 'adamw' &&
    o.optimizer !== 'adamw-lm' &&
    o.optimizer !== 'prodigy' &&
    o.optimizer !== 'muon'
  )
    return 'optimizer must be adamw, adamw-lm, prodigy or muon';
  if (o.cautious && (o.optimizer ?? 'adamw') === 'adamw')
    return 'cautious needs optimizer adamw-lm, prodigy or muon';
  if (o.rank !== undefined && (!Number.isInteger(o.rank) || o.rank < 1 || o.rank > 65536))
    return 'rank must be an integer between 1 and 65536';
  if (o.alpha !== undefined && (!Number.isFinite(o.alpha) || o.alpha <= 0))
    return 'alpha must be a positive finite number';
  if (
    o.adapterType !== undefined &&
    o.adapterType !== 'lora' &&
    o.adapterType !== 'lokr' &&
    o.adapterType !== 'dora'
  )
    return 'adapterType must be lora, lokr or dora';
  if (
    o.lokrDim !== undefined &&
    (!Number.isInteger(o.lokrDim) || o.lokrDim < 1 || o.lokrDim > 65536)
  )
    return 'lokrDim must be an integer between 1 and 65536';
  if (
    o.lokrFactor !== undefined &&
    (!Number.isInteger(o.lokrFactor) || o.lokrFactor < 1 || o.lokrFactor > 65536)
  )
    return 'lokrFactor must be an integer between 1 and 65536';
  if (o.prodigyD0 !== undefined && (!Number.isFinite(o.prodigyD0) || o.prodigyD0 <= 0))
    return 'prodigyD0 must be a positive finite number';
  if (o.muonLrScale !== undefined && (!Number.isFinite(o.muonLrScale) || o.muonLrScale <= 0))
    return 'muonLrScale must be a positive finite number';
  if (
    o.muonNsSteps !== undefined &&
    (!Number.isInteger(o.muonNsSteps) || o.muonNsSteps < 1 || o.muonNsSteps > 20)
  )
    return 'muonNsSteps must be an integer between 1 and 20';
  if (o.stopMode && o.stopMode !== 'steps' && o.stopMode !== 'loss' && o.stopMode !== 'kl')
    return 'stopMode must be steps, loss or kl';
  if (
    o.stopMode === 'loss' &&
    (o.targetLoss === undefined || !Number.isFinite(o.targetLoss) || o.targetLoss < 0)
  )
    return 'targetLoss must be a non-negative finite number when stopMode is loss';
  if (
    o.stopMode === 'kl' &&
    (o.targetKl === undefined || !Number.isFinite(o.targetKl) || o.targetKl <= 0)
  )
    return 'targetKl must be a positive finite number when stopMode is kl';
  const g = o.plannerGate;
  if (g) {
    if (
      !Number.isInteger(g.every) ||
      g.every < 1 ||
      !Number.isInteger(g.minEpochs) ||
      g.minEpochs < 0 ||
      !Number.isInteger(g.patience) ||
      g.patience < 1
    )
      return 'planner gate: every and patience must be positive integers, minEpochs non-negative';
    if (!Number.isFinite(g.epsilon) || g.epsilon < 0)
      return 'planner gate: epsilon must be a finite number >= 0';
    if (!Number.isInteger(g.evalSeed) || g.evalSeed < 0 || g.evalSeed > 0xffffffff)
      return 'planner gate: evalSeed must fit uint32';
    if (!g.holdoutIds.length) return 'planner gate: no held-out songs chosen';
    if (!(o.narExtraSteps! > 0))
      return 'planner gate needs a decoder budget (narExtraSteps above 0)';
    if (o.lrSchedule === 'wsd') return 'planner gate does not support the wsd schedule';
  }
  if (
    o.reconKeepDelta !== undefined &&
    (!Number.isFinite(o.reconKeepDelta) || o.reconKeepDelta < 0 || o.reconKeepDelta > 1)
  )
    return 'reconKeepDelta must be between 0 and 1';
  if (
    o.method !== undefined &&
    o.method !== 'tuned' &&
    o.method !== 'base-matched' &&
    o.method !== 'fixed-recipe'
  )
    return 'method must be tuned, base-matched or fixed-recipe';
  if (o.warmup !== undefined && (!Number.isInteger(o.warmup) || o.warmup < 0 || o.warmup > o.steps))
    return 'warmup must be an integer between 0 and steps';
  if (
    o.arLossWeight !== undefined &&
    (!Number.isFinite(o.arLossWeight) || o.arLossWeight <= 0 || o.arLossWeight > 10)
  )
    return 'arLossWeight must be in (0, 10]';
  for (const [key, v] of [
    ['beta1', o.beta1],
    ['beta2', o.beta2],
  ] as const)
    if (v !== undefined && (!Number.isFinite(v) || v < 0 || v >= 1))
      return `${key} must be in [0, 1)`;
  if (o.arTargets !== undefined && o.arTargets !== 'tuned' && o.arTargets !== 'base')
    return 'arTargets must be tuned or base';
  if (
    o.gradAccum !== undefined &&
    (!Number.isInteger(o.gradAccum) || o.gradAccum < 1 || o.gradAccum > 256)
  )
    return 'gradAccum must be an integer between 1 and 256';
  if (o.gradAccum !== undefined && o.gradAccum > 1 && o.alignment?.enabled)
    return 'gradAccum above 1 needs lyric timing off (cursorWeight 0)';
  const dropouts = [o.textDropout ?? 0, o.lyricDropout ?? 0, o.bothDropout ?? 0];
  if (
    dropouts.some((v) => !Number.isFinite(v) || v < 0 || v > 1) ||
    dropouts.reduce((a, b) => a + b, 0) > 1
  )
    return 'textDropout, lyricDropout and bothDropout must be in [0, 1] and sum to at most 1';
  if (dropouts.some((v) => v > 0) && (o.captionDropout ?? 0) > 0)
    return 'the condition dropouts and captionDropout are two recipes for the same prompt slot; use one';
  if (dropouts.some((v) => v > 0) && o.alignment?.enabled)
    return 'the condition dropouts need lyric timing off (cursorWeight 0)';
  if (o.resume && (!fs.existsSync(o.resume) || !fs.statSync(o.resume).isFile()))
    return `resume record is missing: ${o.resume}`;
  if (!o.spawnEnv) o.spawnEnv = buildGpuEnv(process.env, o.gpuUuid).env;
  return null;
}

/** Pure training time for the run, carried across preview segments and
 *  resumes: the sum of the trainer's own step_ms, so model loads, checkpoint
 *  writes and preview renders never count. Keyed by step so a re-run step
 *  (resume from an earlier checkpoint) replaces rather than double counts. */
interface TrainClock {
  byStep: Map<number, number>;
}
function trainClockTotal(c: TrainClock): number {
  let t = 0;
  for (const v of c.byStep.values()) t += v;
  return t;
}

function resumeSource(resume: string) {
  const checkpoint = path.dirname(path.resolve(resume));
  const dir = path.dirname(checkpoint);
  const match =
    path.basename(path.dirname(dir)) === 'segments' && /^segment-(\d+)$/.exec(path.basename(dir));
  return {
    root: match ? path.dirname(path.dirname(dir)) : dir,
    segment: match ? Number(match[1]) : 0,
    step: Number(/^checkpoint-step(\d+)$/.exec(path.basename(checkpoint))?.[1] ?? 0),
  };
}

/** An absent field on an older or imported run is unknown. */
function recordedCompanion(resume: string): string | null | undefined {
  try {
    const record = JSON.parse(
      fs.readFileSync(path.join(resumeSource(resume).root, 'run.json'), 'utf8'),
    );
    const saved: unknown = record.options?.companion;
    if (saved === null || typeof saved === 'string') return saved;
  } catch {
    /* manual resumes can lack a run record */
  }
  return undefined;
}

type JointStepMetric = Extract<TrainingStreamEvent, { type: 'metric' }> & { step: number };

/** Replay up to the chosen checkpoint, excluding segments that came after it
 *  even when they retrained some of the same step numbers. */
export function yue2JointResumeHistory(
  resume: string,
  totalSteps: number,
  ts: number,
): JointStepMetric[] {
  const { root, segment, step: resumeStep } = resumeSource(resume);
  if (!resumeStep) return [];
  const byStep = new Map<number, JointStepMetric>();
  let logs: ReturnType<typeof listYue2TrainLogs>;
  try {
    logs = listYue2TrainLogs(root);
  } catch {
    return [];
  }
  let budget = 64 * 1024 * 1024;
  for (const { file, seg } of logs) {
    if (path.dirname(file) !== root) {
      const match = /^segment-(\d+)$/.exec(seg);
      if (!match || Number(match[1]) > segment) continue;
    }
    let text = '';
    try {
      const stat = fs.statSync(file);
      if (!stat.isFile() || stat.size > budget) continue;
      budget -= stat.size;
      text = fs.readFileSync(file, 'utf8');
    } catch {
      continue;
    }
    for (const line of text.split(/\r?\n/)) {
      const event = parseYue2JointEvent(line, totalSteps);
      if (event?.stage !== 'joint' || event.step === undefined || event.step > resumeStep) continue;
      const { stage: _stage, step, ...metrics } = event;
      byStep.set(step, { type: 'metric', metric: 'step', ts, step, ...metrics });
    }
  }
  let trainMs = 0;
  return [...byStep.values()]
    .sort((a, b) => a.step - b.step)
    .map((metric) => {
      trainMs += metric.stepMs ?? 0;
      return { ...metric, trainMs };
    });
}

/** Decoder-only checkpoint thinning (reconKeepDelta), tracked outside
 *  RelayState (owned by yue2TrainRunner.ts) in a closure the caller keeps
 *  across the whole run. Deletion of a checkpoint is always deferred to the
 *  next one, so the newest checkpoint on disk is never removed. */
interface ReconThinning {
  keepDelta: number;
  bestRecon?: number;
  /** A checkpoint judged not worth keeping; deleted when the next one lands. */
  disposable?: { step: number; dir: string; recon: number };
  /** The engine prints the meters line while the checkpoint is still a
   *  `.tmp` folder, so a step judged disposable waits here until its
   *  `checkpoint` event says the folder exists under its final name. */
  pendingDrop?: { step: number; recon: number };
}

/** Pure decision: does this checkpoint's reconstruction reading improve
 *  enough on the best one kept so far to be worth keeping itself? */
export function reconKeepDecision(
  bestRecon: number | undefined,
  recon: number,
  keepDelta: number,
): { keep: boolean; bestRecon: number } {
  if (bestRecon === undefined || recon <= bestRecon - keepDelta)
    return { keep: true, bestRecon: recon };
  return { keep: false, bestRecon };
}

export function relayJsonLine(
  job: TrainingJob,
  line: string,
  state: RelayState,
  clock?: TrainClock,
  thinning?: ReconThinning,
  segmentOut?: string,
): void {
  const event = parseYue2JointEvent(line, state.totalSteps);
  if (!event) {
    log(job, 'info', line);
    return;
  }
  const raw = JSON.parse(line) as Record<string, unknown>;
  state.onJsonl?.(raw);
  const { stage, step } = event;
  if (stage === 'paused' && step !== undefined) {
    state.pausedAt = step;
    if (typeof raw.resume === 'string') state.pauseResume = raw.resume;
  }
  const opts = job.opts as ResolvedYue2JointTrainOptions | undefined;
  const catalogueStage =
    stage === 'load' || stage === 'checkpoint' || stage === 'checkpoint_stage' || stage === 'done';
  if (catalogueStage && opts) persistAitkCatalogue(job, opts, 'running');
  if (step !== undefined) state.lastStep = step;
  if (stage === 'joint' && step !== undefined) {
    job.done = step;
    job.total = state.totalSteps;
    job.phase = 'training';
    // A frozen step has no planner objective but the decoder still trains, so
    // its loss is the decoder's own (yue2JointStepLoss) and must keep flowing.
    // Holding the last planner value here is what froze every label built from
    // `lastLoss` — milestones, the log — at the step the planner stopped.
    if (event.loss !== undefined) {
      state.lastLoss = event.loss;
      state.lastLossDecoderOnly = event.decoderOnly === true;
    }
    pushEvent(job, {
      type: 'metric',
      metric: 'step',
      ts: Date.now(),
      step,
      totalSteps: state.totalSteps,
      ...(event.loss === undefined ? {} : { loss: event.loss }),
      ...(event.arCe === undefined ? {} : { arCe: event.arCe }),
      ...(event.cursorCe === undefined ? {} : { cursorCe: event.cursorCe }),
      ...(event.arKl === undefined ? {} : { arKl: event.arKl }),
      ...(event.narMse === undefined ? {} : { narMse: event.narMse }),
      ...(event.plannerFrozen ? { plannerFrozen: true } : {}),
      ...(event.decoderOnly ? { decoderOnly: true } : {}),
      ...(event.gradNorm === undefined ? {} : { gradNorm: event.gradNorm }),
      ...(event.lr === undefined ? {} : { lr: event.lr }),
      ...(event.stepMs === undefined ? {} : { stepMs: event.stepMs }),
      ...(clock && event.stepMs !== undefined
        ? (clock.byStep.set(step, event.stepMs), { trainMs: trainClockTotal(clock) })
        : {}),
    });
    emitProgress(job);
    log(
      job,
      'info',
      `Joint training step ${step}${event.loss === undefined ? '' : ` loss ${event.loss}${event.decoderOnly ? ' (decoder)' : ''}`}`,
    );
  } else if (stage === 'checkpoint' || stage === 'checkpoint_stage') {
    if (stage === 'checkpoint' && step !== undefined && opts) {
      const saved = checkpointRecords(segmentOut ?? opts.outDir).find(
        (c) => c.step === step && c.arPath && c.narPath,
      );
      if (saved)
        pushEvent(job, {
          type: 'metric',
          metric: 'milestone',
          ts: Date.now(),
          step,
          loss: state.lastLoss,
          path: saved.dir,
          ...(state.lastLossDecoderOnly ? { decoderOnly: true } : {}),
        });
      // KL rungs preview on kl_mark; once the planner is frozen the KL stops
      // moving, so the decoder phase previews every step-cadence save.
      if (
        saved &&
        (isCheckpointLadder(opts) || !(opts.klCheckpointEvery! > 0) || state.frozenAt !== undefined)
      )
        state.onRung?.(step);
      if (thinning?.pendingDrop?.step === step) {
        // The folder exists under its final name now (see pendingDrop).
        if (saved)
          thinning.disposable = { step, dir: saved.dir, recon: thinning.pendingDrop.recon };
        thinning.pendingDrop = undefined;
      }
    }
    log(job, 'info', `Joint training ${stage}${step === undefined ? '' : ` at step ${step}`}`);
  } else if (stage === 'meters' && step !== undefined) {
    const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
    if (num(raw.nar_recon) !== undefined || num(raw.nar_drift) !== undefined) {
      pushEvent(job, {
        type: 'metric',
        metric: 'step',
        ts: Date.now(),
        step,
        totalSteps: state.totalSteps,
        ...(num(raw.nar_recon) !== undefined ? { narRecon: num(raw.nar_recon) } : {}),
        ...(num(raw.nar_drift) !== undefined ? { narDrift: num(raw.nar_drift) } : {}),
      });
    }
    log(
      job,
      'info',
      `Meters at step ${step}: decoder drift ${raw.nar_drift}${raw.nar_recon === undefined ? '' : `, reconstruction ${raw.nar_recon}`}${raw.ar_kl_mean20 === undefined ? '' : `, planner KL ${raw.ar_kl_mean20}`}`,
    );
    if (thinning && raw.planner_frozen === true && raw.kl_rung !== true) {
      if (thinning.disposable && thinning.disposable.step !== step) {
        const gone = thinning.disposable;
        try {
          fs.rmSync(gone.dir, { recursive: true, force: true });
        } catch {
          /* best effort */
        }
        log(
          job,
          'info',
          `Checkpoint step ${gone.step} dropped: reconstruction ${gone.recon} did not improve on ${thinning.bestRecon} by ${thinning.keepDelta}`,
        );
        thinning.disposable = undefined;
      }
      const recon = num(raw.nar_recon);
      if (recon !== undefined && opts) {
        const decision = reconKeepDecision(thinning.bestRecon, recon, thinning.keepDelta);
        if (decision.keep) thinning.bestRecon = decision.bestRecon;
        else thinning.pendingDrop = { step, recon };
      }
    }
  } else if (stage === 'kl_mark' && step !== undefined) {
    log(job, 'info', `KL rung reached at step ${step}; checkpoint saved`);
    state.onRung?.(step);
  } else if (stage === 'recon_stop' && step !== undefined) {
    log(
      job,
      'info',
      `Decoder reconstruction has flattened; decoder done, stopping at step ${step}`,
    );
  } else if (stage === 'spike_stop' && step !== undefined) {
    log(
      job,
      'info',
      `Repeated gradient spikes at step ${step}; stopping on the last pre-spike weights`,
    );
  } else if (stage === 'lr_decay' && step !== undefined) {
    log(job, 'info', `Learning-rate tail started at step ${step}; the stop acts when it ends`);
  } else if (stage === 'planner_frozen' && step !== undefined) {
    state.frozenAt = step;
    // The freeze checkpoint is the KL target itself: no kl_mark fires there
    // (rungs stop below the target), and its checkpoint event came first.
    if (opts && opts.klCheckpointEvery! > 0) state.onRung?.(step);
    log(
      job,
      'info',
      raw.reason === 'planner_ce'
        ? typeof raw.restored_from === 'number'
          ? `Planner held-out loss stopped improving at step ${step}; planner restored to its best reading (step ${raw.restored_from}) and frozen, decoder keeps training`
          : `Planner held-out loss stopped improving at step ${step}; frozen there, decoder keeps training`
        : raw.reason === 'manual'
          ? `Planner frozen at step ${step}; decoder keeps training`
          : `Planner reached its KL target at step ${step}; frozen there, decoder keeps training`,
    );
  } else if (stage === 'planner_gate' && step !== undefined) {
    // A reading, not a phase: job.phase stays as it is.
    const n = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
    const ce = n(raw.ce),
      best = n(raw.best),
      stale = n(raw.stale),
      patience = n(raw.patience);
    if (ce !== undefined && best !== undefined && stale !== undefined && patience !== undefined) {
      pushEvent(job, {
        type: 'metric',
        metric: 'eval',
        ts: Date.now(),
        step,
        totalSteps: state.totalSteps,
        loss: ce,
        plannerGate: {
          ce,
          best,
          bestStep: n(raw.best_step) ?? 0,
          stale,
          patience,
          armed: raw.armed === true,
          epoch: n(raw.epoch) ?? 0,
          items: n(raw.items) ?? 0,
        },
      });
    }
    log(
      job,
      'info',
      `Planner gate at step ${step}: held-out CE ${raw.ce}, best ${raw.best} (step ${raw.best_step}), ${raw.stale}/${raw.patience} stale${raw.armed === true ? '' : ' (not armed yet)'}`,
    );
  } else if (stage === 'target' && step !== undefined) {
    state.targetStopped = true;
    log(job, 'info', `Stop target reached at step ${step}; stopping early`);
  } else if (stage !== 'event') {
    if (stage === 'done') state.doneSeen = true;
    job.phase = stage;
    emitProgress(job);
    log(job, 'info', `Joint training ${stage}`);
  }
}

function persistAitkCatalogue(
  job: TrainingJob,
  opts: ResolvedYue2JointTrainOptions,
  status: 'running' | 'done' | 'failed' | 'cancelled',
): void {
  try {
    if (!fs.statSync(opts.outDir).isDirectory()) return;
    const { spawnEnv: _env, resume: _resume, ...persisted } = opts;
    recordYue2AitkRun({
      version: 1,
      jobId: opts.continuation?.jobId ?? job.id,
      datasetId: job.datasetId,
      datasetSlug: opts.datasetSlug ?? '',
      method: 'aitk',
      output: opts.outDir,
      options: { ...persisted, companion: opts.companion ?? null, latestJobId: job.id },
      status,
      createdAt: opts.continuation?.createdAt ?? job.startedAt ?? Date.now(),
      updatedAt: Date.now(),
      ...(job.error ? { error: job.error } : {}),
      checkpoints: [],
    });
  } catch {
    /* output may not exist yet; catalogue is advisory */
  }
}

/** Pure contract helper kept exportable for server-side event tests. */
export function parseYue2JointEvent(
  line: string,
  totalSteps: number,
): {
  stage: string;
  step?: number;
  loss?: number;
  decoderOnly?: boolean;
  arCe?: number;
  cursorCe?: number;
  arKl?: number;
  narMse?: number;
  plannerFrozen?: boolean;
  gradNorm?: number;
  lr?: number;
  stepMs?: number;
  totalSteps: number;
} | null {
  try {
    const event = JSON.parse(line) as Record<string, unknown>;
    if (!event || typeof event.stage !== 'string') return null;
    const step =
      typeof event.step === 'number' && Number.isInteger(event.step) && event.step >= 0
        ? event.step
        : undefined;
    const finite = (value: unknown): value is number =>
      typeof value === 'number' && Number.isFinite(value);
    // The frozen-planner path is deliberately included: a decoder step has a
    // loss even though it has no planner terms (yue2JointStepLoss).
    const composed = yue2JointStepLoss(event);
    const stepMs = finite(event.step_ms) && event.step_ms >= 0 ? event.step_ms : undefined;
    return {
      stage: event.stage,
      ...(step === undefined ? {} : { step }),
      ...(composed === undefined ? {} : { loss: composed.loss }),
      ...(composed?.decoderOnly ? { decoderOnly: true } : {}),
      ...(finite(event.ar_ce) ? { arCe: event.ar_ce } : {}),
      ...(finite(event.cursor_ce) ? { cursorCe: event.cursor_ce } : {}),
      ...(finite(event.ar_kl) ? { arKl: event.ar_kl } : {}),
      ...(finite(event.nar_mse) ? { narMse: event.nar_mse } : {}),
      ...(event.planner_frozen === true ? { plannerFrozen: true } : {}),
      ...(finite(event.gradient_norm) ? { gradNorm: event.gradient_norm } : {}),
      ...(finite(event.lr) ? { lr: event.lr } : {}),
      ...(stepMs === undefined ? {} : { stepMs }),
      totalSteps,
    };
  } catch {
    return null;
  }
}

/** The checkpoint a finished segment must have left: the engine's own pause
 *  or early stop, else the step cap. Never the requested pause: a live edit
 *  can move it after the trainer's last read of the params file. */
export function yue2JointExpectedStep(
  state: Pick<RelayState, 'pausedAt' | 'targetStopped' | 'lastStep'>,
  start: number,
  steps: number,
): number {
  return state.pausedAt && state.pausedAt < steps
    ? state.pausedAt
    : state.targetStopped && state.lastStep > start
      ? state.lastStep
      : steps;
}

/** Pacing of the joint runs training here, for live interval edits (GH #307):
 *  the segment's first step and pause, and the preview options in use. */
export interface LivePace {
  preview?: import('./types.js').Yue2JointPreviewOptions;
  start: number;
  pauseAt: number;
  previewPaced: boolean;
  rev: number;
}
export const yue2JointLivePace = new Map<string, LivePace>();

/** Change the checkpoint and preview interval of a running joint job. The
 *  options change for the segments still to come, and `.params.json` in the
 *  run folder carries them to the trainer running now, which re-reads it
 *  between steps. A shorter preview interval that is already behind the
 *  current step pauses at the next one. */
export function updateYue2JointParams(
  job: TrainingJob,
  body: { saveEvery?: unknown; previewEvery?: unknown },
): { saveEvery: number; previewEvery?: number } | { error: string; status: number } {
  const o = job.opts as ResolvedYue2JointTrainOptions | undefined;
  const pace = yue2JointLivePace.get(job.id);
  if (!o || !pace || job.status !== 'running')
    return { error: 'That run is not training on this machine', status: 409 };
  const whole = (v: unknown) =>
    typeof v === 'number' && Number.isInteger(v) && v >= 1 && v <= o.steps;
  if (body.saveEvery === undefined && body.previewEvery === undefined)
    return { error: 'Nothing to change: send saveEvery or previewEvery', status: 400 };
  if (body.saveEvery !== undefined && !whole(body.saveEvery))
    return { error: `saveEvery must be a whole number from 1 to ${o.steps}`, status: 400 };
  if (body.previewEvery !== undefined) {
    if (!(pace.preview && pace.preview.everySteps > 0))
      return { error: 'This run does not pause for previews every N steps', status: 400 };
    if (!whole(body.previewEvery))
      return { error: `previewEvery must be a whole number from 1 to ${o.steps}`, status: 400 };
  }
  if (!fs.existsSync(o.outDir))
    return { error: 'The trainer has not started yet; try again in a moment', status: 409 };
  if (body.saveEvery !== undefined) o.saveEvery = body.saveEvery as number;
  if (body.previewEvery !== undefined) {
    pace.preview!.everySteps = body.previewEvery as number;
    if (o.preview) o.preview.everySteps = body.previewEvery as number;
    if (pace.previewPaced)
      pace.pauseAt = Math.min(o.steps, pace.start + (body.previewEvery as number));
  }
  pace.rev++;
  fs.writeFileSync(
    path.join(o.outDir, '.params.json'),
    JSON.stringify({
      rev: pace.rev,
      save_every: o.saveEvery,
      ...(pace.previewPaced
        ? { pause_at: pace.pauseAt, preview_every: pace.preview!.everySteps }
        : {}),
    }),
  );
  log(
    job,
    'info',
    `Intervals changed: checkpoint every ${o.saveEvery}${pace.preview && pace.preview.everySteps > 0 ? `, preview every ${pace.preview.everySteps}` : ''}`,
  );
  return {
    saveEvery: o.saveEvery,
    ...(pace.preview && pace.preview.everySteps > 0
      ? { previewEvery: pace.preview.everySteps }
      : {}),
  };
}

/** A continuation may reuse only the indexed root containing its checkpoint. */
export function isYue2JointContinuation(o: ResolvedYue2JointTrainOptions): boolean {
  if (!o.continuation || !o.resume) return false;
  try {
    const record = JSON.parse(fs.readFileSync(path.join(o.outDir, 'run.json'), 'utf8'));
    const params = path.join(o.outDir, '.params.json');
    if (fs.existsSync(params)) {
      const live = JSON.parse(fs.readFileSync(params, 'utf8'));
      if (
        !Number.isInteger(live.rev) ||
        live.rev < 0 ||
        !Number.isInteger(live.save_every) ||
        live.save_every < 1 ||
        live.save_every > Number(record.options?.steps)
      )
        return false;
    }
    const relative = path.relative(fs.realpathSync(o.outDir), fs.realpathSync(o.resume));
    return (
      record.jobId === o.continuation.jobId &&
      record.createdAt === o.continuation.createdAt &&
      path.resolve(record.output) === path.resolve(o.outDir) &&
      record.options?.dataset === o.dataset &&
      /^(?:segments[\\/]segment-\d+[\\/])?checkpoint-step\d+[\\/]optimizer\.resume$/.test(relative)
    );
  } catch {
    return false;
  }
}

/** Native outputs stay fresh; a resumed run adds segments beside its old ones. */
export function nextYue2JointSegment(output: string): number {
  let highest = 0;
  try {
    for (const name of fs.readdirSync(path.join(output, 'segments'))) {
      const match = /^segment-(\d+)$/.exec(name);
      if (match) highest = Math.max(highest, Number(match[1]));
    }
  } catch {
    /* no earlier segments */
  }
  return highest + 1;
}

export function yue2JointRunIsLive(job: TrainingJob | null | undefined, runId: string): boolean {
  return (
    job?.kind === 'yue2-joint-train' &&
    (job.id === runId ||
      (job.opts as ResolvedYue2JointTrainOptions | undefined)?.continuation?.jobId === runId)
  );
}

/** The run record owns the calibrated budget; .params.json owns live pacing. */
export function restoreYue2JointSchedule(
  saved: Record<string, unknown>,
  requested: Record<string, unknown>,
  output: string,
): Record<string, unknown> {
  let live: Record<string, unknown> = {};
  try {
    const parsed = JSON.parse(fs.readFileSync(path.join(output, '.params.json'), 'utf8'));
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) live = parsed;
  } catch {
    /* no live edits */
  }
  const steps = Math.max(Number(saved.steps), Number(requested.steps) || 0);
  const saveEvery =
    Number.isInteger(live.save_every) &&
    Number(live.save_every) > 0 &&
    Number(live.save_every) <= steps
      ? live.save_every
      : saved.saveEvery;
  const preview = saved.preview ?? requested.preview;
  return {
    steps,
    saveEvery,
    calibration: saved.calibration,
    preview:
      preview &&
      typeof preview === 'object' &&
      Number.isInteger(live.preview_every) &&
      Number(live.preview_every) > 0
        ? { ...preview, everySteps: live.preview_every }
        : preview,
  };
}

export function yue2JointSegment(
  o: ResolvedYue2JointTrainOptions,
  step: number,
  segmentNo: number,
  cadence: number,
  segmented: boolean,
) {
  const pauseAt = cadence > 0 ? Math.min(o.steps, step + cadence) : 0;
  return {
    ...o,
    outDir: segmented
      ? path.join(o.outDir, 'segments', `segment-${String(segmentNo).padStart(6, '0')}`)
      : o.outDir,
    pauseAt: pauseAt > 0 && pauseAt < o.steps ? pauseAt : undefined,
  };
}

export async function runYue2JointTrainJob(job: TrainingJob): Promise<void> {
  const opts = job.opts as ResolvedYue2JointTrainOptions | undefined;
  if (isCancelled(job)) return;
  if (opts?.preparation && !opts.resume) {
    try {
      const manifest = await ensureYue2PreparedDataset(job, opts.preparation);
      if (!manifest || isCancelled(job)) return;
      opts.dataset = manifest;
      job.done = 0;
      job.total = opts.steps;
      job.phase = 'loading';
      emitProgress(job);
    } catch (err) {
      if (!isCancelled(job))
        finishJob(job, 'failed', err instanceof Error ? err.message : String(err));
      return;
    }
  }
  const error = opts ? validateOptions(opts) : 'job is missing joint-training options';
  if (error) {
    finishJob(job, 'failed', error);
    return;
  }
  const o = opts!;
  const companion = yue2TrainCompanion(o.checkpoint);
  const baseVariant = yue2AdapterHome(o.checkpoint);
  if (o.resume) {
    const previous = recordedCompanion(o.resume);
    if (previous !== undefined && previous !== (companion ?? null)) {
      log(
        job,
        'warn',
        `Companion decoder adapter differs from the run being resumed: was ${previous ?? 'not installed'}, now ${companion ?? 'not installed'}`,
      );
    }
  }
  o.companion = companion;
  if (o.plannerGate) {
    // Resolved against the manifest this run actually trains on. A resume
    // keeps its saved split and refuses a manifest that no longer matches it.
    let ids: string[];
    try {
      ids = (
        JSON.parse(fs.readFileSync(o.dataset, 'utf8')) as { items: Array<{ id?: unknown }> }
      ).items.map((item) => String(item?.id));
    } catch {
      finishJob(job, 'failed', 'planner gate: cannot read the prepared dataset manifest');
      return;
    }
    const items = resolvePlannerGateItems(ids, o.plannerGate);
    if ('error' in items) {
      finishJob(job, 'failed', items.error);
      return;
    }
    o.plannerGate.holdoutItems = items;
    log(
      job,
      'info',
      `Planner gate: ${items.length} of ${ids.length} songs held out (${o.plannerGate.holdoutIds.join(', ')}); ${ids.length - items.length} to train on`,
    );
  }
  log(
    job,
    'info',
    `Companion decoder adapter: ${
      companion ??
      (baseVariant
        ? `not used on the ${baseVariant} fine-tune (it renders without it)`
        : 'not installed (training on the pristine decoder)')
    }`,
  );
  // Training + a parallel render measured ~21 GB, before a 4-way recomposition
  // on top. On a 24 GB card WDDM spills into system RAM and both processes
  // stall until the hang watchdog kills the run (2026-10-01), so smaller or
  // unknown cards pause training for each preview instead.
  if (o.preview?.parallel) {
    const vramMB = selectedGpuMemoryMB(o.gpuUuid);
    if (vramMB === null || vramMB < PARALLEL_PREVIEW_MIN_VRAM_MB) {
      // No KL marks to pause on: pause at each save instead.
      const everySteps =
        !(o.klCheckpointEvery! > 0) && !(o.preview.everySteps > 0)
          ? o.saveEvery
          : o.preview.everySteps;
      o.preview = { ...o.preview, parallel: false, everySteps };
      log(
        job,
        'info',
        `Previews will pause training: rendering alongside it needs ${PARALLEL_PREVIEW_MIN_VRAM_MB / 1024} GB of VRAM, this card has ${vramMB === null ? 'an unknown amount' : `${(vramMB / 1024).toFixed(0)} GB`}`,
      );
    }
  }
  if (o.calibration) {
    const c = o.calibration;
    log(
      job,
      'info',
      `Dataset-Calibrated Training: ${c.minutes} min of audio, x${c.factor} against a ${CALIBRATION_REFERENCE_MINUTES}-minute album: ${c.requestedSteps} updates (save every ${c.requestedSaveEvery}) became ${c.steps} (save every ${c.saveEvery})`,
    );
  }
  let nativeAttempted = false;
  try {
    if (engineGpuBackend() === 'hip')
      log(
        job,
        'info',
        'ROCm cannot GPU-train YuE2 joint runs; use a Vulkan or CUDA build for GPU training.',
      );
    log(job, 'info', `Starting YuE2 joint training (${o.device})`);
    nativeAttempted = true;
    let resume = o.resume || '';
    const resumeStep = resume ? resumeSource(resume).step : 0;
    const clock: TrainClock = { byStep: new Map() };
    if (resume) {
      for (const metric of yue2JointResumeHistory(
        resume,
        o.steps,
        job.startedAt ?? job.createdAt,
      )) {
        if (metric.stepMs !== undefined) clock.byStep.set(metric.step, metric.stepMs);
        pushEvent(job, metric);
      }
    }
    // Previews pause the run every N steps, or render alongside it at every
    // rung: a KL rung of a planner refinement, or, for a run without KL rungs
    // (base-matched, or Legacy without a refinement), every saved checkpoint,
    // which the relay fires onRung for (2026-09-27, Legacy 2026-10-06).
    let preview =
      o.preview?.enabled &&
      (o.preview.everySteps > 0 ||
        o.preview.parallel ||
        (o.klCheckpointEvery ?? 0) > 0 ||
        isCheckpointLadder(o))
        ? o.preview
        : undefined;
    if (preview?.previewSampleId) {
      const ds = getDataset(job.datasetId);
      const track =
        ds && yue2PreviewTrack(o.dataset, await buildSamples(ds), preview.previewSampleId);
      if (!track)
        throw new Error(
          'The selected preview track is missing from the prepared YuE2 dataset. Pick another track or prepare the dataset again.',
        );
      preview = {
        ...preview,
        caption: preview.caption || track.caption,
        lyrics: preview.lyrics || track.lyrics,
      };
    } else {
      preview = withGeneratedPreviewLyrics(job, preview);
    }
    // Plan checks pause the run like previews do; the pause cadence is the
    // check's while the planner is live, the preview's once it is frozen.
    const planCheck =
      o.planCheck && o.planCheck.every > 0 && (o.narExtraSteps ?? 0) > 0 ? o.planCheck : undefined;
    const segmented = !!(preview || planCheck || o.continuation);
    if (segmented) fs.mkdirSync(path.join(o.outDir, 'segments'), { recursive: true });
    let plannerFrozen =
      !!o.resume &&
      /planner_frozen_at/.test(
        (() => {
          try {
            return fs.readFileSync(o.resume!, 'latin1').slice(0, 65536);
          } catch {
            return '';
          }
        })(),
      );
    let checkOpts: Yue2PlanCheckOptions | undefined;
    let baseFail = 0;
    let lastGood: { step: number; optimizerPath: string } | undefined;
    if (planCheck && !plannerFrozen) {
      let caption = planCheck.caption || '',
        lyrics = planCheck.lyrics || '';
      if (!caption || !lyrics) {
        try {
          const parsed = JSON.parse(fs.readFileSync(o.dataset, 'utf8')) as {
            items?: Array<Record<string, unknown>>;
          };
          const item = parsed.items?.find((x) => x && typeof x === 'object');
          if (!caption) caption = typeof item?.style === 'string' ? item.style : '';
          if (!lyrics) lyrics = typeof item?.lyrics === 'string' ? item.lyrics : '';
        } catch {
          /* a missing prompt fails the check below */
        }
      }
      if (!caption)
        throw new Error('Plan check needs a caption: none given and none in the dataset');
      checkOpts = {
        plans: planCheck.plans ?? 8,
        seed: planCheck.seed ?? 424242,
        margin: planCheck.margin ?? 0.3,
        caption,
        lyrics,
      };
      if (o.stopEngine !== false)
        throw new Error(
          'Plan checks need the engine running during training: untick "Stop the engine during training"',
        );
      job.phase = 'plan-check';
      emitProgress(job);
      const base = await runYue2PlanCheck('', 0, checkOpts, o.outDir, job.controller.signal);
      baseFail = base.failRate;
      log(
        job,
        'info',
        `Plan check: base planner fails ${base.failures}/${base.plans.length} plans on this prompt; stop when a checkpoint exceeds ${(baseFail + checkOpts.margin).toFixed(2)}`,
      );
    }
    let step = resumeStep;
    let segmentNo = nextYue2JointSegment(o.outDir);
    let previewChain: Promise<void> = Promise.resolve();
    let paramsRev = 0;
    try {
      const rev = JSON.parse(fs.readFileSync(path.join(o.outDir, '.params.json'), 'utf8')).rev;
      if (Number.isInteger(rev) && rev >= 0) paramsRev = rev;
    } catch {
      /* no live edits */
    }
    const pace: LivePace = {
      preview,
      start: step,
      pauseAt: 0,
      previewPaced: false,
      rev: paramsRev,
    };
    yue2JointLivePace.set(job.id, pace);
    // The first segment carries the caller's freeze (a resume from a chosen
    // checkpoint); later segments freeze only when a plan check says so.
    let freezeNext = !!(o.resume && o.freezePlannerNow);
    const thinning: ReconThinning | undefined =
      o.reconKeepDelta && o.reconKeepDelta > 0
        ? {
            keepDelta: o.reconKeepDelta,
            bestRecon: resume
              ? checkpointRecords(path.dirname(path.dirname(resume))).find(
                  (c) => c.step === resumeStep,
                )?.recon
              : undefined,
          }
        : undefined;
    for (;;) {
      if (isCancelled(job)) return;
      const cadence =
        planCheck && !plannerFrozen ? planCheck.every : preview ? preview.everySteps : 0;
      const pauseAt = cadence > 0 ? Math.min(o.steps, step + cadence) : 0;
      Object.assign(pace, {
        start: step,
        pauseAt,
        previewPaced: !!preview && cadence > 0 && !(planCheck && !plannerFrozen),
      });
      const segment = {
        ...yue2JointSegment(o, step, segmentNo, cadence, segmented),
        resume: resume || undefined,
        freezePlannerNow: freezeNext,
        paramsFile: path.join(o.outDir, '.params.json'),
        paramsRev: pace.rev,
      };
      const segmentOut = segment.outDir;
      freezeNext = false;
      const state: RelayState = {
        fatalMessage: '',
        doneSeen: false,
        lastStep: step,
        targetStopped: false,
        totalSteps: o.steps,
      };
      if (preview?.parallel) {
        // Parallel rung previews: render each rung's takes while training
        // goes on, one render at a time, and settle the chain before the job ends.
        state.onRung = (rungStep) => {
          previewChain = previewChain.then(async () => {
            if (isCancelled(job)) return;
            if (o.continuation && listYue2JointPreviews(o.outDir).some((p) => p.step === rungStep))
              return;
            const ck = checkpointRecords(segmentOut).find((c) => c.step === rungStep);
            if (!ck?.arPath || !ck.narPath) {
              log(job, 'warn', `Rung ${rungStep}: checkpoint incomplete, no preview`);
              return;
            }
            try {
              await renderYue2JointPreview(
                {
                  output: o.outDir,
                  step: rungStep,
                  options: preview,
                  arAdapter: ck.arPath,
                  narAdapter: ck.narPath,
                  checkpoint: o.checkpoint,
                  dataset: o.dataset,
                  signal: job.controller.signal,
                },
                { training: true },
              );
            } catch (err: any) {
              log(
                job,
                'warn',
                `Preview at rung ${rungStep} failed; training continues: ${err?.message || err}`,
              );
            }
          });
        };
      }
      // A target-loss stop ends the run early: the engine checkpoints the
      // last completed step, so the validator must accept that step, not o.steps.
      // An engine-initiated pause (a KL rung) checkpoints wherever it lands.
      const wanted = () => yue2JointExpectedStep(state, step, o.steps);
      nativeAttempted = true;
      // The engine refuses an output folder that already exists, so a run
      // trained straight into outDir saves its norms only once it has made it.
      const intoOutDir = segmentOut === o.outDir;
      const norms = yue2StyleNormsForRun(o.outDir, o.dataset, !intoOutDir);
      await runYue2AceTrain(
        job,
        'yue2-joint-train',
        buildYue2JointTrainArgs({
          ...segment,
          ...(norms ? { styleNorms: JSON.stringify(norms) } : {}),
        }),
        YUE2_IDLE_MS,
        () => {
          if (!fs.existsSync(segmentOut))
            return 'Joint trainer exited without creating its output directory';
          const expect = wanted();
          const checkpoint = path.join(segmentOut, `checkpoint-step${expect}`);
          if (!fs.existsSync(checkpoint))
            return `Joint-training checkpoint-step${expect} is missing`;
          if (
            ['adapter.safetensors', 'optimizer.resume'].some(
              (name) => !fs.existsSync(path.join(checkpoint, name)),
            ) ||
            !yue2JointWeight(checkpoint, 'ar') ||
            !yue2JointWeight(checkpoint, 'nar')
          )
            return `Joint-training checkpoint-step${expect} is incomplete`;
          return null;
        },
        (line, current) => relayJsonLine(job, line, current, clock, thinning, segmentOut),
        state,
        o.spawnEnv,
        o.stopEngine !== false,
      );
      if (intoOutDir) yue2StyleNormsForRun(o.outDir, o.dataset);
      if (isCancelled(job)) return;
      if (state.frozenAt !== undefined) plannerFrozen = true;
      if (!state.pausedAt || !segmented || state.pausedAt >= o.steps) break;
      const ckpt = checkpointRecords(segmentOut).find((c) => c.step === state.pausedAt);
      if (!ckpt?.optimizerPath || !ckpt.arPath || !ckpt.narPath)
        throw new Error(
          `Joint-training pause at step ${state.pausedAt} has no complete paired checkpoint`,
        );
      if (checkOpts && !plannerFrozen) {
        job.phase = 'plan-check';
        emitProgress(job);
        const check = await runYue2PlanCheck(
          ckpt.arPath,
          state.pausedAt,
          checkOpts,
          o.outDir,
          job.controller.signal,
        );
        if (isCancelled(job)) return;
        const over = check.failRate > baseFail + checkOpts.margin;
        log(
          job,
          'info',
          `Plan check at step ${state.pausedAt}: ${check.failures}/${check.plans.length} plans fail (base ${(baseFail * 100).toFixed(0)}%)${over ? ' — over the line' : ''}`,
        );
        pushEvent(job, {
          type: 'metric',
          metric: 'planCheck',
          ts: Date.now(),
          step: state.pausedAt,
          failRate: check.failRate,
          baseFail,
        } as any);
        if (over) {
          // Freeze at the last checkpoint that passed. If the first check
          // fails, there is no earlier planner worth keeping: freeze here.
          const keep = lastGood ?? { step: state.pausedAt, optimizerPath: ckpt.optimizerPath };
          log(
            job,
            'info',
            `Planner stop: freezing at step ${keep.step}; the decoder trains alone from there`,
          );
          resume = keep.optimizerPath;
          step = keep.step;
          segmentNo++;
          freezeNext = true;
          plannerFrozen = true;
          continue;
        }
        lastGood = { step: state.pausedAt, optimizerPath: ckpt.optimizerPath };
      }
      if (
        !preview ||
        (o.continuation && listYue2JointPreviews(o.outDir).some((p) => p.step === state.pausedAt))
      ) {
        resume = ckpt.optimizerPath;
        step = state.pausedAt;
        segmentNo++;
        continue;
      }
      job.phase = 'preview';
      emitProgress(job);
      try {
        await renderYue2JointPreview(
          {
            output: o.outDir,
            step: state.pausedAt,
            options: preview,
            arAdapter: ckpt.arPath,
            narAdapter: ckpt.narPath,
            checkpoint: o.checkpoint,
            dataset: o.dataset,
            signal: job.controller.signal,
          },
          { training: true },
        );
      } catch (err: any) {
        if (err instanceof Yue2PreviewCleanupError) throw err;
        log(
          job,
          'warn',
          `Preview at step ${state.pausedAt} failed; training will continue: ${err?.message || err}`,
        );
      }
      if (isCancelled(job)) return;
      // renderYue2JointPreview owns the unload/restore transaction.  Do not
      // issue a second unload here: a failed cleanup is already surfaced as a
      // Yue2PreviewCleanupError and must abort before the next segment.
      resume = ckpt.optimizerPath;
      step = state.pausedAt;
      segmentNo++;
    }
    // Parallel rung previews may still be rendering after the trainer ended.
    if (preview?.parallel) {
      job.phase = 'preview';
      emitProgress(job);
      await previewChain;
    }
    if (preview && !isCancelled(job)) {
      // The highest complete checkpoint of the WHOLE run, not segment.steps:
      // a KL-ceiling stop checkpoints past the last kl_mark rung and the
      // engine exits without a matching pause, so o.steps never lands there.
      const final = checkpointRecords(o.outDir).find((c) => c.arPath && c.narPath);
      if (
        final?.arPath &&
        final.narPath &&
        !listYue2JointPreviews(o.outDir).some((p) => p.step === final.step)
      ) {
        job.phase = 'preview';
        emitProgress(job);
        log(
          job,
          'info',
          `Rendering final preview at step ${final.step} (no preview recorded at that step yet)`,
        );
        try {
          await renderYue2JointPreview(
            {
              output: o.outDir,
              step: final.step,
              options: preview,
              arAdapter: final.arPath,
              narAdapter: final.narPath,
              checkpoint: o.checkpoint,
              dataset: o.dataset,
              signal: job.controller.signal,
            },
            { training: true },
          );
        } catch (err: any) {
          if (err instanceof Yue2PreviewCleanupError) throw err;
          log(job, 'warn', `Final preview failed; checkpoint is intact: ${err?.message || err}`);
        }
      }
    }
    /* runYue2AceTrain can fail early and marks the job failed itself. */
    if (!isCancelled(job) && job.status === 'running') {
      // Link only a complete, paired checkpoint after a successful run. This
      // also covers target-loss early stops and preview segmented runs: the
      // scanner walks every segment and the highest completed step wins.
      const final = checkpointRecords(o.outDir).find((c) => c.arPath && c.narPath);
      if (final?.arPath && final.narPath) {
        const ds = getDataset(job.datasetId);
        if (ds) {
          const known = listYue2AitkRuns(job.datasetId, ds.slug).flatMap((run) =>
            run.checkpoints.flatMap((c) => [c.arPath, c.narPath].filter((p): p is string => !!p)),
          );
          refreshYue2PresetsForJointCheckpoint(ds, final.arPath, final.narPath, known);
        }
      }
      finishJob(job, 'done');
      if (o.autoRefine && !o.unfreezePlanner && !o.reconReset) {
        // Chain the planner refinement through the public route, exactly as
        // the Refine tab would, after this job has been marked done.
        const last = checkpointRecords(o.outDir).find(
          (c) => !!c.optimizerPath && c.arPath && c.narPath,
        );
        if (last) {
          const body = autoRefineRequest(job.id, last.step);
          const url = `http://127.0.0.1:${config.server.port}/api/training/datasets/${encodeURIComponent(job.datasetId)}/yue2-joint-train`;
          setTimeout(() => {
            fetch(url, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(body),
            })
              .then(async (r) => {
                const t = await r.text();
                log(
                  job,
                  r.ok ? 'info' : 'warn',
                  r.ok
                    ? `Refinement started automatically from step ${last.step}`
                    : `Automatic refinement did not start: ${t.slice(0, 200)}`,
                );
              })
              .catch((err) =>
                log(job, 'warn', `Automatic refinement did not start: ${err?.message || err}`),
              );
          }, 1500);
        } else log(job, 'warn', 'Automatic refinement skipped: no resumable checkpoint');
      }
    }
    return;
  } catch (err: unknown) {
    if (!isCancelled(job))
      finishJob(job, 'failed', err instanceof Error ? err.message : String(err));
  } finally {
    yue2JointLivePace.delete(job.id);
    // The output directory is created by ace-train. Record only after that
    // boundary, including failed/cancelled partial runs, and never before it.
    let outputExists = false;
    try {
      outputExists = nativeAttempted && fs.statSync(o.outDir).isDirectory();
    } catch {
      /* child may have failed before creating output */
    }
    if (outputExists) {
      const endStatus =
        job.status === 'done' ? 'done' : job.status === 'cancelled' ? 'cancelled' : 'failed';
      persistAitkCatalogue(job, o, endStatus);
      if (o.datasetSlug) {
        let archivedSegs: string[] = [];
        try {
          archivedSegs = archiveYue2TrainLogs(o.datasetSlug, job.id, o.outDir);
        } catch (err: any) {
          console.warn(
            `[Training] Could not archive the loss log of run ${job.id}: ${err?.message || err}`,
          );
        }
        try {
          noteYue2TrainLog(o.datasetSlug, job.id, {
            output: o.outDir,
            segments: archivedSegs,
            status: endStatus,
          });
        } catch (err: any) {
          console.warn(
            `[Training] Could not note the loss log of run ${job.id}: ${err?.message || err}`,
          );
        }
      }
    }
  }
}
