// training/flashRuns.ts — Flash LM runs on disk: `<adapters>/flash-lm-adapters/<run>/`.
//
// A run is its folder. The trainer owns most of it (`adapter-stepN.safetensors`,
// `state-stepN.bin`, `songs.json`, `train_log.jsonl`); the runner adds
// `hotstep-run.json` (below), `previews/` and `train-console.log`. The folder is claimed by
// the trainer's own create_directory on a fresh run, so nothing here may create it first.
// Every adapter file is already in the generation picker, which lists the folder.

import fs from 'node:fs';
import path from 'node:path';
import type {
  FlashDitMode, FlashDitTarget, FlashLossPoint, FlashScoreStopBlock, FlashTargetResult, FlashPlanMeterPoint, FlashPreviewOptions, FlashRecipe, FlashRungAdapters, FlashRunState, FlashRunSummary,
} from '../../contracts/flashTraining.js';
import { flashAdapterRoot, flashRunDir, flashDitRunDir, flashAdapterFile } from './flashTrain.js';
import type { FlashFollowRecord } from './flashFollow.js';
import { withBlindLabels } from './yue2AitkRuns.js';

/** The prompt every take of a run sings, resolved once so Render more stays comparable. */
/** songId is the track the caption came from; generationId is set when the lyrics are a Lyric Studio generation. */
export interface FlashPreviewPrompt { songId: string; title: string; caption: string; lyrics: string; language?: string; generationId?: number }

export type FlashOutcome = 'finished' | 'stopped' | 'failed';

export interface FlashPlanMeterPrompt { caption: string; lyrics: string; songId: string }

export interface FlashPlanPhase {
  recipe: FlashRecipe;
  /** Step 0 in target mode keeps the base plan without an adapter. */
  checkpointStep?: number;
  target?: {
    curve: FlashPlanMeterPoint[];
    reference: { signature: string; prompts: FlashPlanMeterPrompt[]; base: number[] };
  };
}

export interface FlashRunManifest {
  version: 1;
  run: string;
  datasetId: string;
  datasetSlug: string;
  datasetName: string;
  createdAt: number;
  recipe: FlashRecipe;
  preview: FlashPreviewOptions;
  previewMode: 'parallel' | 'pause' | 'off';
  phases?: {
    plan: FlashPlanPhase;
    music: { steps: number };
  };
  /** `alone`: the step it finished at by itself, after the score test had stopped the LM. Every LM step is then heard with it.
   *  `withLm`: the step it stopped at with the LM (`ditScoreStop`), short of its own stop. */
  dit?: { encoderId: string; mode?: FlashDitMode; state: 'pending' | 'running' | 'finished'; target?: FlashDitTarget; alone?: number; withLm?: number };
  /** The save the score test stopped the LM at. A resume finishes the DiT; once that is done, the next one trains the LM on.
   *  A DiT that stopped with the LM trains on beside it instead, unless the resume turns `ditScoreStop` off. */
  lmStop?: number;
  /** Why the score test could not judge the run. */
  scoreStopBlocked?: FlashScoreStopBlock;
  previewPrompt?: FlashPreviewPrompt;
  /** The LM file the run trained on. */
  lm: string;
  blindLabels?: Record<string, string>;
  /** The score check's songs and readings (flashFollowCheck.ts). */
  follow?: FlashFollowRecord;
  /** How the last job on this run ended; absent while one is live or after a crash. */
  outcome?: FlashOutcome;
  error?: string;
}

export const flashManifestPath = (dir: string) => path.join(dir, 'hotstep-run.json');

/** The manifest, or null. A reader that arrives while a writer is swapping the file in (Windows replaces
 *  by delete and rename) gets one more try, so a run never drops out of a listing for a moment. */
export function readFlashManifest(dir: string): FlashRunManifest | null {
  return readFlashManifestSnapshot(dir)?.manifest ?? null;
}

/** The worker inventories and serves this same buffer. The runner may replace the path at any time. */
export function readFlashManifestSnapshot(dir: string) {
  const file = flashManifestPath(dir);
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      if (!fs.lstatSync(dir).isDirectory()) return null;
      const listed = fs.lstatSync(file);
      if (!listed.isFile() || listed.nlink !== 1) return null;
      const fd = fs.openSync(file, fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW ?? 0));
      try {
        const st = fs.fstatSync(fd);
        if (st.dev !== listed.dev || st.ino !== listed.ino || st.nlink !== 1) continue;
        const bytes = fs.readFileSync(fd);
        const manifest = JSON.parse(bytes.toString('utf8')) as FlashRunManifest;
        return manifest?.version === 1 && manifest.recipe ? { manifest, bytes, mtimeMs: Math.round(st.mtimeMs) } : null;
      } finally { fs.closeSync(fd); }
    } catch (err: any) {
      if (attempt === 0 && (err?.code === 'ENOENT' || err?.code === 'EBUSY' || err?.code === 'EPERM')) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 40);
      else return null;
    }
  }
  return null;
}

export function writeFlashManifest(dir: string, manifest: FlashRunManifest): void {
  const file = flashManifestPath(dir);
  fs.writeFileSync(`${file}.part`, JSON.stringify(manifest, null, 2), 'utf8');
  fs.renameSync(`${file}.part`, file);
}

/** Merge a patch into the stored manifest (the run folder must exist). */
export function patchFlashManifest(dir: string, patch: Partial<FlashRunManifest>): FlashRunManifest | null {
  const m = readFlashManifest(dir);
  if (!m) return null;
  const next = { ...m, ...patch };
  writeFlashManifest(dir, next);
  return next;
}

// ── checkpoints ──────────────────────────────────────────────────────────

const ADAPTER_RE = /^adapter-step(\d{6,})\.safetensors$/;
const STATE_RE = /^state-step(\d{6,})\.bin$/;

function stepsOf(dir: string, re: RegExp): number[] {
  let names: string[];
  try { names = fs.readdirSync(dir); } catch { return []; }
  return names.flatMap(n => { const m = re.exec(n); return m ? [Number(m[1])] : []; }).sort((a, b) => a - b);
}
export const flashAdapterSteps = (dir: string): number[] => stepsOf(dir, ADAPTER_RE);
export const flashStateSteps = (dir: string): number[] => stepsOf(dir, STATE_RE);

/** The DiT adapter heard with LM step `step`: its own, or the last it saved before it stopped. Undefined before its first save. */
export function flashDitAdapterAt(ditDir: string, step: number): string | undefined {
  const at = flashAdapterSteps(ditDir).filter(s => s <= step).at(-1);
  return at === undefined ? undefined : flashAdapterFile(ditDir, at);
}

/** The DiT adapter an LM step is used with: the finished one when the DiT trained on after the LM stopped, else as above. */
export const flashPairedDit = (run: string, dit: NonNullable<FlashRunManifest['dit']>, step: number): string | undefined =>
  flashDitAdapterAt(flashDitRunDir(run), Math.max(step, dit.alone ?? 0));

/** Move the adapter and state files saved after `from` into `<dir>/orphaned-<tag>`, and return how many moved. The DiT
 *  saves before the LM, so an interruption can leave a DiT rung the LM never reached; a resume that stops the DiT
 *  sooner would otherwise pick it up as its newest state once the LM catches up. */
export function quarantineFlashFutureSteps(dir: string, from: number, tag: string): number {
  let moved = 0;
  for (const name of fs.readdirSync(dir)) {
    const m = ADAPTER_RE.exec(name) ?? STATE_RE.exec(name);
    if (!m || Number(m[1]) <= from) continue;
    const to = path.join(dir, `orphaned-${tag}`);
    fs.mkdirSync(to, { recursive: true });
    fs.renameSync(path.join(dir, name), path.join(to, name));
    moved++;
  }
  return moved;
}
// ── the trainer's log ────────────────────────────────────────────────────

export interface FlashLog { loss: FlashLossPoint[]; holdout: FlashLossPoint[] }

/** `train_log.jsonl`: `{step, loss, ...}` per step and `{step, holdout_loss, ...}` per held-out pass.
 *  A resume that re-ran steps after a stop keeps the later line for a step. */
export function readFlashLog(dir: string): FlashLog {
  const loss = new Map<number, number>(), holdout = new Map<number, number>();
  let text = '';
  try { text = fs.readFileSync(path.join(dir, 'train_log.jsonl'), 'utf8'); } catch { /* none yet */ }
  for (const line of text.split('\n')) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line) as { step?: number; loss?: number; holdout_loss?: number };
      if (typeof row.step !== 'number') continue;
      if (typeof row.loss === 'number') loss.set(row.step, row.loss);
      if (typeof row.holdout_loss === 'number') holdout.set(row.step, row.holdout_loss);
    } catch { /* torn line */ }
  }
  const sorted = (m: Map<number, number>): FlashLossPoint[] => [...m].sort((a, b) => a[0] - b[0]).map(([step, v]) => ({ step, loss: v }));
  return { loss: sorted(loss), holdout: sorted(holdout) };
}

/** At most `max` points, always keeping the first and the last. */
export function thin<T>(points: T[], max: number): T[] {
  if (points.length <= max) return points;
  const out: T[] = [];
  for (let i = 0; i < max; i++) out.push(points[Math.round(i * (points.length - 1) / (max - 1))]);
  return out;
}

/** Mean of the last `window` step losses up to and including `step`; one window is noisy on its own. */
export function lossAt(loss: FlashLossPoint[], step: number, window = 20): number | undefined {
  const upTo = loss.filter(p => p.step <= step).slice(-window);
  return upTo.length ? upTo.reduce((s, p) => s + p.loss, 0) / upTo.length : undefined;
}

// ── blind labels ─────────────────────────────────────────────────────────

/** The run's blind letter per checkpoint step. New checkpoints get theirs here and the manifest
 *  keeps them, so a letter never moves. */
export function flashBlindLabels(dir: string, run: string, steps: number[]): Record<string, string> {
  const manifest = readFlashManifest(dir);
  const added = withBlindLabels(run, manifest?.blindLabels, steps);
  if (!added) return manifest?.blindLabels ?? {};
  if (manifest) {
    try { writeFlashManifest(dir, { ...manifest, blindLabels: added }); }
    catch (err: any) { console.warn(`[Training] Flash blind labels for ${run} not saved: ${err?.message || err}`); }
  }
  return added;
}

// ── listing ──────────────────────────────────────────────────────────────

export function flashMusicDir(dir: string, twoPhase: boolean): string {
  return twoPhase ? path.join(dir, 'music') : dir;
}

export function flashPlanAdapter(dir: string, manifest: Pick<FlashRunManifest, 'phases'>): string | undefined {
  const plan = manifest.phases?.plan;
  const step = plan?.checkpointStep;
  if (!plan?.recipe || step === undefined || !Number.isSafeInteger(step) || step < 1 || step > plan.recipe.steps) return undefined;
  if (plan.recipe.stopOn !== 'target' && step !== plan.recipe.steps) return undefined;
  const file = flashAdapterFile(path.join(dir, 'plan'), step);
  return fs.statSync(file, { throwIfNoEntry: false })?.isFile() ? file : undefined;
}

/** The adapter stack used to audition a music checkpoint. */
export function flashRungAdapters(run: string, dir: string, manifest: FlashRunManifest, step: number): FlashRungAdapters {
  return {
    flashLmAdapter: flashAdapterFile(flashMusicDir(dir, !!manifest.phases), step),
    flashPlanAdapter: flashPlanAdapter(dir, manifest) ?? '',
    flashDitAdapter: manifest.dit ? flashPairedDit(run, manifest.dit, step) ?? '' : '',
  };
}

export function flashMusicAdapterStep(dir: string, ref: string): number | undefined {
  const match = ADAPTER_RE.exec(path.basename(ref));
  if (!match || path.relative(dir, path.dirname(ref)) !== '') return undefined;
  const step = Number(match[1]);
  return Number.isSafeInteger(step) && step > 0 ? step : undefined;
}

export interface FlashRunInfo {
  run: string;
  dir: string;
  musicDir: string;
  manifest: FlashRunManifest;
  steps: number[];
  stateSteps: number[];
  updatedAt: number;
}

export function readFlashRun(run: string): FlashRunInfo | null {
  let dir: string;
  try { dir = flashRunDir(run); } catch { return null; }
  const manifest = readFlashManifest(dir);
  if (!manifest) return null;
  let updatedAt = manifest.createdAt;
  try { updatedAt = Math.max(updatedAt, fs.statSync(dir).mtimeMs); } catch { /* keep */ }
  const musicDir = flashMusicDir(dir, !!manifest.phases);
  try { updatedAt = Math.max(updatedAt, fs.statSync(musicDir).mtimeMs); } catch { /* no music yet */ }
  return { run, dir, musicDir, manifest, steps: flashAdapterSteps(musicDir), stateSteps: flashStateSteps(musicDir), updatedAt };
}

function readAllFlashRuns(): FlashRunInfo[] {
  let names: string[];
  try { names = fs.readdirSync(flashAdapterRoot(), { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name); } catch { return []; }
  return names.flatMap(n => { const r = readFlashRun(n); return r ? [r] : []; })
    .sort((a, b) => b.manifest.createdAt - a.manifest.createdAt);
}

/** The dataset's runs, newest first. */
export function listFlashRuns(datasetId: string): FlashRunInfo[] {
  return readAllFlashRuns().filter(r => r.manifest.datasetId === datasetId);
}

/** One scan of the shared run root for all rows in the dataset grid. */
export function listFlashRunsByDataset(): Map<string, FlashRunInfo[]> {
  const byDataset = new Map<string, FlashRunInfo[]>();
  for (const run of readAllFlashRuns()) {
    const id = run.manifest.datasetId;
    const group = byDataset.get(id);
    if (group) group.push(run);
    else byDataset.set(id, [run]);
  }
  return byDataset;
}

/** Per training worker, as its last mirror pass saw it (yue2Mirror.ts): the runs it is
 *  training, and the datasets still queued, training or copying back. A mirrored
 *  run has no job here, so without this it reads stopped or failed. */
export const flashMirrorLive = new Map<string, { runs: Set<string>; datasets: Set<string> }>();
export const flashRunLiveOnWorker = (run: string) => [...flashMirrorLive.values()].some(s => s.runs.has(run));
export const flashDatasetOnWorker = (datasetId: string) => [...flashMirrorLive.values()].some(s => s.datasets.has(datasetId));

export function flashRunState(r: FlashRunInfo, live: boolean): FlashRunState {
  if (live) return 'running';
  const last = r.steps[r.steps.length - 1] ?? 0;
  if (r.manifest.outcome === 'failed') return 'failed';
  if ((last >= r.manifest.recipe.steps || r.manifest.lmStop !== undefined) && (!r.manifest.dit || r.manifest.dit.state === 'finished')) return 'finished';
  return r.manifest.outcome === 'stopped' || last > 0 ? 'stopped' : 'failed';
}

/** The readings and stops of a target-mode run; undefined for a fixed-budget run. */
export function flashTargetResult(m: Pick<FlashRunManifest, 'recipe' | 'phases' | 'dit' | 'lmStop' | 'scoreStopBlocked'>, done: boolean, lmSteps: readonly number[]): FlashTargetResult | undefined {
  if (m.recipe.stopOn !== 'target') return undefined;
  const plan = m.phases?.plan;
  return {
    steps: m.recipe.steps, musicDone: m.lmStop !== undefined || (lmSteps.at(-1) ?? 0) >= m.recipe.steps, done,
    ...(m.recipe.scoreStop ? { scoreStop: true } : {}), ...(m.lmStop !== undefined ? { musicStop: m.lmStop } : {}),
    ...(m.scoreStopBlocked ? { scoreStopBlocked: m.scoreStopBlocked } : {}),
    ...(plan?.recipe.stopOn === 'target' ? { plan: { curve: plan.target?.curve ?? [], ...(plan.checkpointStep !== undefined ? { step: plan.checkpointStep } : {}) } } : {}),
    ...(m.dit ? { dit: { budget: Math.min(m.recipe.steps, m.recipe.ditSteps ?? m.recipe.steps), curve: m.dit.target?.curve ?? [], ...(m.dit.target?.stop !== undefined ? { stop: m.dit.target.stop } : {}), ...(m.dit.withLm !== undefined ? { withLm: m.dit.withLm } : {}) } } : {}),
  };
}

export function flashRunSummary(r: FlashRunInfo, live: boolean): FlashRunSummary {
  const state = flashRunState(r, live);
  const step = r.steps[r.steps.length - 1] ?? 0;
  return {
    run: r.run, lm: r.manifest.lm, state, startedAt: r.manifest.createdAt, updatedAt: r.updatedAt, steps: r.manifest.recipe.steps, step,
    ...(flashTargetResult(r.manifest, state === 'finished', r.steps) ? { target: flashTargetResult(r.manifest, state === 'finished', r.steps) } : {}),
    // A run the score test stopped is finished, and its LM can still train on.
    resumable: !live && (state !== 'finished' || r.manifest.lmStop !== undefined) && (r.stateSteps.length > 0 || !!r.manifest.phases && !step), checkpoints: r.steps.length, recipe: r.manifest.recipe, preview: r.manifest.preview,
    ...(r.manifest.dit ? { dit: { ...r.manifest.dit, checkpoints: flashAdapterSteps(flashDitRunDir(r.run)).map(step => {
      const dir = flashDitRunDir(r.run);
      const file = `step${String(step).padStart(6, '0')}.wav`;
      return { step, ref: flashAdapterFile(dir, step), ...(fs.existsSync(path.join(dir, 'previews', file))
        ? { previewUrl: `/api/training/flash/preview?run=${encodeURIComponent(r.run)}&file=${encodeURIComponent(file)}&stage=dit` } : {}) };
    }) } } : {}),
  };
}
