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
  FlashLossPoint, FlashPreviewOptions, FlashRecipe, FlashRunState, FlashRunSummary,
} from '../../contracts/flashTraining.js';
import { flashAdapterRoot, flashRunDir, flashDitRunDir, flashAdapterFile } from './flashTrain.js';
import { withBlindLabels } from './yue2AitkRuns.js';

/** The prompt every take of a run sings, resolved once so Render more stays comparable. */
export interface FlashPreviewPrompt { songId: string; title: string; caption: string; lyrics: string }

export type FlashOutcome = 'finished' | 'stopped' | 'failed';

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
  dit?: { encoderId: string; state: 'pending' | 'running' | 'finished' };
  previewPrompt?: FlashPreviewPrompt;
  /** The LM file the run trained on. */
  lm: string;
  blindLabels?: Record<string, string>;
  /** How the last job on this run ended; absent while one is live or after a crash. */
  outcome?: FlashOutcome;
  error?: string;
}

export const flashManifestPath = (dir: string) => path.join(dir, 'hotstep-run.json');

/** The manifest, or null. A reader that arrives while a writer is swapping the file in (Windows replaces
 *  by delete and rename) gets one more try, so a run never drops out of a listing for a moment. */
export function readFlashManifest(dir: string): FlashRunManifest | null {
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const m = JSON.parse(fs.readFileSync(flashManifestPath(dir), 'utf8')) as FlashRunManifest;
      return m && m.version === 1 && m.recipe ? m : null;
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

export interface FlashRunInfo {
  run: string;
  dir: string;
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
  return { run, dir, manifest, steps: flashAdapterSteps(dir), stateSteps: flashStateSteps(dir), updatedAt };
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
 *  training, and the datasets its Flash batch is still preparing or training. A mirrored
 *  run has no job here, so without this it reads stopped or failed. */
export const flashMirrorLive = new Map<string, { runs: Set<string>; datasets: Set<string> }>();
export const flashRunLiveOnWorker = (run: string) => [...flashMirrorLive.values()].some(s => s.runs.has(run));
export const flashDatasetOnWorker = (datasetId: string) => [...flashMirrorLive.values()].some(s => s.datasets.has(datasetId));

export function flashRunState(r: FlashRunInfo, live: boolean): FlashRunState {
  if (live) return 'running';
  const last = r.steps[r.steps.length - 1] ?? 0;
  if (r.manifest.outcome === 'failed') return 'failed';
  if (last >= r.manifest.recipe.steps && (!r.manifest.dit || r.manifest.dit.state === 'finished')) return 'finished';
  return r.manifest.outcome === 'stopped' || last > 0 ? 'stopped' : 'failed';
}

export function flashRunSummary(r: FlashRunInfo, live: boolean): FlashRunSummary {
  const state = flashRunState(r, live);
  const step = r.steps[r.steps.length - 1] ?? 0;
  return {
    run: r.run, state, startedAt: r.manifest.createdAt, updatedAt: r.updatedAt, steps: r.manifest.recipe.steps, step,
    resumable: !live && state !== 'finished' && r.stateSteps.length > 0, checkpoints: r.steps.length, recipe: r.manifest.recipe, preview: r.manifest.preview,
    ...(r.manifest.dit ? { dit: { ...r.manifest.dit, checkpoints: flashAdapterSteps(flashDitRunDir(r.run)).map(step => {
      const dir = flashDitRunDir(r.run);
      const file = `step${String(step).padStart(6, '0')}.wav`;
      return { step, ref: flashAdapterFile(dir, step), ...(fs.existsSync(path.join(dir, 'previews', file))
        ? { previewUrl: `/api/training/flash/preview?run=${encodeURIComponent(r.run)}&file=${encodeURIComponent(file)}&stage=dit` } : {}) };
    }) } } : {}),
  };
}
