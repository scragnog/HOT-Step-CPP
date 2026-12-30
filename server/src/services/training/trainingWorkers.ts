// training/trainingWorkers.ts — YuE2 training on another PC's GPU
//
// A worker is an ordinary HOT-Step server on another machine, started with
// WORKER_TOKEN set. The controlling machine (TRAINING_WORKERS) captions each
// dataset here, pushes its files to the worker under the same dataset id and
// slug, and queues it on the worker's own YuE2 batch. Every path the pipeline
// passes to ace-train, the engine and the run catalogue stays local to the
// machine that trains; nothing is path-mapped.
//
// The worker only trains and renders previews. Everything else — review,
// scoring, blind labels, linking — runs on this machine against its own index
// (ui/src/services/trainingApi.ts's LOCAL_BASE): yue2Mirror.ts copies each
// worker run here as its checkpoints and previews land, after which it is an
// ordinary local run tagged `origin`. pullLinked brings back a pair a ladder
// finish linked on the worker itself.
import fs from 'fs';
import path from 'path';
import { randomUUID, timingSafeEqual, createHash } from 'crypto';
import { Readable } from 'stream';
import { pipeline } from 'stream/promises';
import type { NextFunction, Request, Response } from 'express';
import { APP_VERSION, config } from '../../config.js';
import * as repo from './datasetsRepo.js';
import * as queue from './labelingQueue.js';
import { isInside, labelsDir, slugify, trainingBaseDir } from './paths.js';
import { detailFor, syncCounters } from './datasetDetail.js';
import { readYue2Linked, refreshYue2PresetsForJointCheckpoint, type Yue2LinkedPair } from './lyricStudioExport.js';
import { getAllPresets } from '../../db/lireekDb.js';
import { latestGenerationLyrics, PUSHED_PREVIEW_LYRICS } from './yue2JointTrainRunner.js';
import { samplesMissingYue2Caption } from './yue2CaptionJob.js';
import { countMm3Captions } from './mm3Train.js';
import { mm3AdapterRoot, readMm3RunManifest } from './mm3Runs.js';
import { buildSamples } from './datasetScan.js';
import { flashPrepared, flashTransferManifest } from './flashPrepare.js';
import { flashAdapterRoot, flashCorpusDir, flashDitRunDir, flashRunDir } from './flashTrain.js';
import { flashManifestPath, readFlashManifestSnapshot } from './flashRuns.js';
import { flashLatentEncoderFor, flashPreparationNeeded, type FlashStatusResponse } from '../../contracts/flashTraining.js';
import type { TrainingDatasetRow } from './types.js';
import { deleteYue2AitkRun, jointRunForAdapter, listAllYue2AitkRuns, yue2RunFinished, type Yue2AitkRunRecord } from './yue2AitkRuns.js';
import { listYue2JointPreviews, resolveYue2JointPreview, type Yue2JointPreviewRecord } from './yue2JointPreview.js';
import { listYue2TrainLogs, noteYue2TrainLog, trainLogArchiveDir } from './datasetProfile.js';
import { classifyCommit, currentCommit } from './workerUpdate.js';
import { hasActiveBatch } from './yue2BatchRunner.js';
import { gpuLaneBusy, gpuLaneDepth } from '../generation/gpuLane.js';

export const TOKEN_HEADER = 'x-hotstep-worker-token';
const LABELS_PREFIX = '__labels/';

type FileStamp = { size: number; mtimeMs: number };

// ── Shared: a dataset's files, keyed by forward-slash relative path ─────────

/** Audio and sidecars under the dataset folder (the scanner's own skip rules:
 *  dotted folders and node_modules), plus the label files under __labels/.
 *  Backups (.bak, .prev) never train, so they never travel. */
function datasetFiles(root: string, recursive: boolean, slug: string, flash: boolean): Record<string, FileStamp> {
  const out: Record<string, FileStamp> = {};
  const walk = (dir: string, prefix: string, deep: boolean) => {
    let entries: fs.Dirent[];
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      const rel = prefix + e.name;
      if (e.isDirectory()) {
        if (deep && !e.name.startsWith('.') && e.name !== 'node_modules') walk(path.join(dir, e.name), `${rel}/`, true);
        continue;
      }
      if (!e.isFile() || /\.(bak|prev|part)$/i.test(e.name) || e.name.startsWith('.hotstep-')) continue;
      const st = fs.statSync(path.join(dir, e.name));
      // Flash floors to whole seconds. Rounding 999.8 ms would change the second.
      out[rel] = { size: st.size, mtimeMs: flash ? Math.floor(st.mtimeMs) : Math.round(st.mtimeMs) };
    }
  };
  walk(root, '', recursive);
  walk(labelsDir(slug), LABELS_PREFIX, false);
  return out;
}

/** Where a relative dataset path lives on this machine. Refuses anything
 *  that climbs out of the dataset folder or its labels folder. */
export function resolveDatasetFile(root: string, slug: string, rel: string): string {
  const labels = rel.startsWith(LABELS_PREFIX);
  const base = labels ? labelsDir(slug) : root;
  const out = path.resolve(base, labels ? rel.slice(LABELS_PREFIX.length) : rel);
  if (out === path.resolve(base) || !isInside(base, out)) throw new Error(`Refused path: ${rel}`);
  return out;
}

// ── Worker side ─────────────────────────────────────────────────────────────

const LOOPBACK = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1']);

function tokenMatches(given: string | undefined, expected: string): boolean {
  const a = Buffer.from(given ?? ''); const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

/** Loopback socket, and every hop the dev proxy (Vite, `xfwd`) forwarded
 *  for is loopback too: a LAN browser on :3000 reaches us over loopback. */
function isLocal(req: Request): boolean {
  const hops = req.get('x-forwarded-for')?.split(',').map(h => h.trim()) ?? [];
  return [req.socket.remoteAddress ?? '', ...hops].every(a => LOOPBACK.has(a));
}

/** WORKER_TOKEN set: API calls from other machines must carry it. The
 *  worker's own batch runner calls itself over loopback, as does a browser
 *  on the worker itself. */
export function workerTokenGate(req: Request, res: Response, next: NextFunction): void {
  const token = config.workers.acceptToken;
  if (!token || isLocal(req) || tokenMatches(req.get(TOKEN_HEADER), token)) { next(); return; }
  res.status(401).json({ error: 'This HOT-Step is a training worker: the request needs its WORKER_TOKEN' });
}

export const workerDatasetsDir = () => path.join(trainingBaseDir, 'worker-datasets');
const workerDatasetRoot = (slug: string) => path.join(workerDatasetsDir(), slugify(slug));

export function workerDatasetFiles(slug: string, flash = false): Record<string, FileStamp> {
  return datasetFiles(workerDatasetRoot(slug), true, slugify(slug), flash);
}

function requireIdleDataset(datasetId: string) {
  if (queue.activeJobForDataset(datasetId)) throw Object.assign(new Error('A job is running for this dataset on the worker'), { status: 409 });
}

export async function receiveDatasetFile(datasetId: string, slug: string, rel: string, mtimeMs: number, body: NodeJS.ReadableStream): Promise<void> {
  requireIdleDataset(datasetId);
  const dest = resolveDatasetFile(workerDatasetRoot(slug), slugify(slug), rel);
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const part = `${dest}.part`;
  await pipeline(body, fs.createWriteStream(part));
  fs.renameSync(part, dest);
  if (Number.isFinite(mtimeMs) && mtimeMs > 0) { const t = new Date(mtimeMs); fs.utimesSync(dest, t, t); }
}

/** The dataset row, under the controller's id and slug, pointing at the
 *  pushed folder. A new row, or the settings of an existing one refreshed. */
export async function upsertPushedDataset(id: string, row: TrainingDatasetRow, flash = false) {
  if (flash) requireIdleDataset(id);
  const slug = slugify(row.slug);
  const sourceDir = workerDatasetRoot(slug);
  if (!fs.existsSync(sourceDir)) throw Object.assign(new Error('Push the dataset files first'), { status: 400 });
  const datasetJson = path.join(sourceDir, 'dataset.json');
  const settings = {
    name: row.name, recursive: true, customTag: row.customTag, tagPosition: row.tagPosition, genreRatio: row.genreRatio,
    defaultArtist: row.defaultArtist, defaultAlbum: row.defaultAlbum, defaultGenre: row.defaultGenre, defaultLanguage: row.defaultLanguage,
    status: row.status, builtAt: row.builtAt, datasetJsonPath: fs.existsSync(datasetJson) ? datasetJson : '', albumName: row.albumName,
  };
  const existing = repo.getDataset(id);
  if (!existing) {
    const clash = repo.listDatasets().find(d => d.slug === slug || path.resolve(d.sourceDir) === path.resolve(sourceDir));
    if (clash) throw Object.assign(new Error(`The worker already has a different dataset "${clash.name}" at ${slug}`), { status: 409 });
    const now = new Date().toISOString();
    repo.insertDataset({ ...settings, id, slug, sourceDir, sampleCount: 0, labeledCount: 0, excludedCount: 0, lyricsSetId: 0, createdAt: now, updatedAt: now });
  } else {
    repo.updateDataset(id, settings);
  }
  const ds = repo.getDataset(id)!;
  const { samples } = await detailFor(ds);
  syncCounters(ds, samples);
  if (flash) return flashPrepared(ds.slug, samples, ds.customTag)?.stale !== false;
}

// A continuation token belongs to one dataset and one request. A dropped
// connection between requests leaves only an unpublished staging folder.
type FlashUpload = { id: string; slug: string; stage: string; remaining: Set<string>; timer: NodeJS.Timeout };
type FlashReceipt = { upload: string } | { installed: boolean };
const flashUploads = new Map<string, FlashUpload>();

function continueFlashUpload(id: string, slug: string, stage: string, remaining: Set<string>): FlashReceipt {
  const upload = randomUUID();
  const timer = setTimeout(() => {
    flashUploads.delete(upload);
    fs.rm(stage, { recursive: true, force: true }, err => {
      if (err) console.warn(`[Workers] Could not clear expired Flash upload: ${err.message}`);
    });
  }, 5 * 60_000).unref();
  flashUploads.set(upload, { id, slug, stage, remaining, timer });
  return { upload };
}

/** Check the manifest and source before accepting the arrays. Recheck the
 *  worker's own files after the last batch, just before swapping directories. */
export async function receiveFlashCorpus(id: string, slug: string, token: string,
  upload: (dir: string) => Promise<Express.Multer.File[]>): Promise<FlashReceipt> {
  const pushed = () => {
    requireIdleDataset(id);
    const ds = repo.getDataset(id);
    if (!ds || ds.slug !== slug || ds.sourceDir !== workerDatasetRoot(slug)) {
      throw Object.assign(new Error('Push this dataset to the worker first'), { status: 409 });
    }
    return ds;
  };
  const pending = flashUploads.get(token);
  if (token && (!pending || pending.id !== id || pending.slug !== slug)) {
    throw Object.assign(new Error('Unknown or expired Flash upload'), { status: 409 });
  }
  const dir = flashCorpusDir(slug);
  if (pending) {
    flashUploads.delete(token);
    clearTimeout(pending.timer);
  } else {
    pushed();
    fs.mkdirSync(path.dirname(dir), { recursive: true });
  }
  const stage = pending?.stage ?? fs.mkdtempSync(dir + '-upload-');
  let keep = false;
  try {
    if (pending) pushed();
    const parts = await upload(stage);
    const ds = pushed();
    let remaining: Set<string>;
    if (!pending) {
      const manifest = parts.find(f => f.fieldname === 'manifest.jsonl');
      const source = parts.find(f => f.fieldname === 'source.json');
      if (!manifest || !source || parts.length !== 2) return { installed: false };
      const samples = await buildSamples(ds);
      if (flashPrepared(slug, samples, ds.customTag)?.stale === false) return { installed: false };
      const transfer = flashTransferManifest(fs.readFileSync(manifest.path, 'utf8'), samples, 'receive');
      if (!transfer) return { installed: false };
      fs.unlinkSync(manifest.path);
      fs.writeFileSync(path.join(stage, 'manifest.jsonl'), transfer.manifest);
      fs.renameSync(source.path, path.join(stage, 'source.json'));
      if (flashPrepared(slug, samples, ds.customTag, stage)?.stale !== false) return { installed: false };
      remaining = new Set(transfer.files);
    } else {
      // Multer assigns random filenames. Accept each validated manifest path once.
      remaining = pending.remaining;
      if (!parts.length) return { installed: false };
      for (const file of parts) {
        if (!file.size || !remaining.delete(file.fieldname)) return { installed: false };
        const dest = resolveDatasetFile(stage, slug, file.fieldname);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        fs.renameSync(file.path, dest);
      }
    }
    if (remaining.size) {
      const receipt = continueFlashUpload(id, slug, stage, remaining);
      keep = true;
      return receipt;
    }
    const samples = await buildSamples(ds);
    if (flashPrepared(slug, samples, ds.customTag)?.stale === false ||
        flashPrepared(slug, samples, ds.customTag, stage)?.stale !== false) return { installed: false };
    requireIdleDataset(id);
    const previous = dir + '-previous-' + randomUUID();
    const replacing = fs.existsSync(dir);
    if (replacing) fs.renameSync(dir, previous);
    try { fs.renameSync(stage, dir); }
    catch (err) {
      if (replacing) fs.renameSync(previous, dir);
      throw err;
    }
    if (replacing) fs.rmSync(previous, { recursive: true, force: true });
    return { installed: true };
  } finally {
    if (!keep) fs.rmSync(stage, { recursive: true, force: true });
  }
}

export interface WorkerLinkedLog { seg: string; rel: string; size: number; mtimeMs: number }
export interface WorkerLinkedPair {
  slug: string; at: string; ar: FileStamp & { rel: string }; nar: FileStamp & { rel: string };
  jobId?: string; keptStep?: number; logs?: WorkerLinkedLog[];
}

/** Linked AR/NAR pairs under the adapters folder, relative to it, plus (when
 *  the run that produced the pair is still in this worker's durable index)
 *  the jobId, the kept checkpoint's own step, and its train.jsonl file(s) —
 *  so the controller can pull the loss curve back through the same route
 *  that serves the two safetensors. */
export function workerLinkedPairs(): WorkerLinkedPair[] {
  const root = config.aceServer.adapters;
  const stamp = (p: string) => {
    if (!isInside(root, p)) return null;
    try { const st = fs.statSync(p); return { rel: path.relative(root, p).split(path.sep).join('/'), size: st.size, mtimeMs: Math.round(st.mtimeMs) }; } catch { return null; }
  };
  const out: WorkerLinkedPair[] = [];
  for (const [slug, pair] of Object.entries(readYue2Linked())) {
    const ar = stamp(pair.arPath); const nar = stamp(pair.narPath);
    if (!ar || !nar) continue;
    const entry: WorkerLinkedPair = { slug, at: pair.at, ar, nar };
    const run = jointRunForAdapter(pair.arPath);
    if (run) {
      entry.jobId = run.jobId;
      // The checkpoint directory itself, not a substring match anywhere in the
      // path — a run folder's own name can legally contain "checkpoint-stepN"
      // too (yue2JointOutputDirectory sanitizes a trigger into the folder name
      // without forbidding that), which would misreport an ancestor's step.
      const step = /^checkpoint-step(\d+)$/.exec(path.basename(path.dirname(pair.arPath)))?.[1];
      if (step) entry.keptStep = Number(step);
      const logs = listYue2TrainLogs(run.output)
        .map(({ seg, file }) => { try { const st = fs.statSync(file); return { seg, rel: path.relative(root, file).split(path.sep).join('/'), size: st.size, mtimeMs: Math.round(st.mtimeMs) }; } catch { return null; } })
        .filter((l): l is WorkerLinkedLog => !!l);
      if (logs.length) entry.logs = logs;
    }
    out.push(entry);
  }
  return out;
}

export function workerAdapterFile(rel: string): string {
  const root = config.aceServer.adapters;
  const abs = path.resolve(root, rel);
  if (!isInside(root, abs) || !/\.(safetensors|jsonl)$/i.test(abs)) throw Object.assign(new Error('Refused path'), { status: 400 });
  return abs;
}

// The mirror (yue2Mirror.ts on the controller) copies each run down here file
// by file as it lands: the manifest says what exists, the file route serves
// one entry of it, the delete route drops the worker's copy once mirrored.

export interface MirrorFile { rel: string; size: number; mtimeMs: number; sha256?: string }
export interface MirrorRun {
  jobId: string; datasetId: string; datasetSlug: string;
  /** Basename of the run's output folder on the worker. */
  folder: string;
  status: Yue2AitkRunRecord['status'];
  createdAt: number; updatedAt: number;
  options: Record<string, unknown>; blindLabels?: Record<string, string>;
  /** A preview of this run is still rendering on the worker right now. */
  previewsBusy: boolean;
  /** Forward-slash paths relative to the run folder. */
  files: MirrorFile[];
  previews: Yue2JointPreviewRecord[];
}

/** What the controller needs of a run: its loss logs, style norms, every
 *  complete checkpoint's weights and meters, and every rendered preview. Never
 *  optimizer.resume or adapter.safetensors: nothing on the controller reads
 *  them. ace-train writes a checkpoint into a temp folder and renames it into
 *  place (yue2-aitk-runtime.cpp, save_checkpoint), so a checkpoint folder
 *  holding both weight files is complete. */
function mirrorFiles(run: Yue2AitkRunRecord, previews: Yue2JointPreviewRecord[]): MirrorFile[] {
  const out: MirrorFile[] = [];
  const add = (abs: string) => {
    try {
      const st = fs.statSync(abs);
      if (st.isFile()) out.push({ rel: path.relative(run.output, abs).split(path.sep).join('/'), size: st.size, mtimeMs: Math.round(st.mtimeMs) });
    } catch { /* not there (yet) */ }
  };
  for (const log of listYue2TrainLogs(run.output)) add(log.file);
  add(path.join(run.output, 'style-norms.json'));
  for (const c of run.checkpoints) {
    if (!c.arPath || !c.narPath) continue;
    for (const file of [c.arPath, c.narPath, path.join(c.dir, 'meters.json')]) add(file);
  }
  for (const p of previews) {
    const wav = p.status === 'done' && p.file ? resolveYue2JointPreview(run.output, p.file) : null;
    if (!wav) continue;
    add(wav);
    add(wav.replace(/\.wav$/i, '.score.abc'));
  }
  return out;
}

/** Every run still in play on this worker. A run already finished here (a
 *  `finished` marker, or a NAR-further run under refined/) is left out: the
 *  controller would land it as an ordinary unfinished ladder, which its next
 *  cleanup sweeps away, and the worker would drop its own copy. Such a pair
 *  reaches the controller through pullLinked instead. */
export function workerMirrorManifest(): MirrorRun[] {
  return listAllYue2AitkRuns().filter(run => !yue2RunFinished(run.output)).map(run => {
    // Previews render inside the run's training job or on the GPU lane. A
    // 'rendering' record with neither alive was cut off by a restart or crash
    // and will never finish: report it failed, so it neither shows as
    // rendering forever on the controller nor keeps the run from retiring.
    const live = !!queue.activeJobForDataset(run.datasetId) || gpuLaneBusy() || gpuLaneDepth() > 0;
    const previews = listYue2JointPreviews(run.output).map(p => p.status === 'rendering' && !live
      ? { ...p, status: 'failed' as const, error: p.error ?? 'Render interrupted on the worker' } : p);
    return {
      jobId: run.jobId, datasetId: run.datasetId, datasetSlug: run.datasetSlug, folder: path.basename(run.output),
      status: run.status, createdAt: run.createdAt, updatedAt: run.updatedAt, options: run.options, blindLabels: run.blindLabels,
      previewsBusy: previews.some(p => p.status === 'rendering'), files: mirrorFiles(run, previews), previews,
    };
  });
}

const mirrorHashes = new Map<string, string>();

/** sha256 of the first `size` bytes, streamed so a large file never blocks
 *  the event loop, and cached per file state: hashed once per worker process. A log
 *  still growing is served (and hashed) only up to the size it had when asked. */
async function mirrorHash(abs: string, size: number, mtimeMs: number): Promise<string> {
  const key = `${abs}|${size}|${mtimeMs}`;
  const known = mirrorHashes.get(key);
  if (known) return known;
  const hash = createHash('sha256');
  if (size > 0) for await (const chunk of fs.createReadStream(abs, { start: 0, end: size - 1 })) hash.update(chunk as Buffer);
  const hex = hash.digest('hex');
  mirrorHashes.set(key, hex);
  return hex;
}

/** One manifest entry of one run, re-derived from the worker's own index:
 *  `rel` is matched against the list, never joined onto a path. */
export async function workerMirrorFile(jobId: string, rel: string): Promise<{ abs: string; size: number; mtimeMs: number; sha256: string }> {
  const run = listAllYue2AitkRuns().find(r => r.jobId === jobId);
  if (!run) throw Object.assign(new Error('Run not found'), { status: 404 });
  const entry = mirrorFiles(run, listYue2JointPreviews(run.output)).find(f => f.rel === rel);
  if (!entry) throw Object.assign(new Error('Not a mirrored file of this run'), { status: 404 });
  return servedFile(path.join(run.output, ...entry.rel.split('/')));
}

async function servedFile(abs: string): Promise<{ abs: string; size: number; mtimeMs: number; sha256: string }> {
  const st = fs.statSync(abs);
  const mtimeMs = Math.round(st.mtimeMs);
  return { abs, size: st.size, mtimeMs, sha256: await mirrorHash(abs, st.size, mtimeMs) };
}

// MM3 runs are self-describing folders under mm3-lm-adapters/<run> (their
// hotstep-run.json names the dataset), so the controller lands each one as
// is. Only runs of datasets pushed here are offered. The worker keeps its copy.

export interface Mm3MirrorRun { run: string; datasetId: string; live: boolean; files: MirrorFile[] }

const MM3_CKPT = /^ckpt-\d+$/;
const MM3_FILE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

/** The manifest, logs, every finished checkpoint and every preview. Never
 *  resume-state.*: the optimizer state is gigabytes and resuming stays here.
 *  The engine writes ckpt-N/ in place and its weights' .json sidecar last,
 *  so a checkpoint is offered once that sidecar exists. */
function mm3MirrorFiles(dir: string): MirrorFile[] {
  const out: MirrorFile[] = [];
  const add = (rel: string) => {
    try {
      const st = fs.statSync(path.join(dir, ...rel.split('/')));
      if (st.isFile()) out.push({ rel, size: st.size, mtimeMs: Math.round(st.mtimeMs) });
    } catch { /* not there (yet) */ }
  };
  const names = (sub: string) => { try { return fs.readdirSync(path.join(dir, sub)).filter(n => MM3_FILE.test(n)); } catch { return []; } };
  for (const f of ['hotstep-run.json', 'train-log.jsonl', 'train-console.log']) add(f);
  for (const ck of names('').filter(n => MM3_CKPT.test(n))) {
    const files = names(ck);
    if (files.some(n => n === 'adapter_model.safetensors.json' || n === 'lokr_weights.safetensors.json')) for (const n of files) add(`${ck}/${n}`);
  }
  for (const n of names('previews')) if (/\.(?:wav|json)$/i.test(n)) add(`previews/${n}`);
  return out;
}

function pushedMm3RunDir(run: string): { dir: string; datasetId: string } | null {
  if (!MM3_FILE.test(run)) return null;
  const dir = path.join(mm3AdapterRoot(), run);
  const datasetId = readMm3RunManifest(dir)?.datasetId;
  const ds = datasetId ? repo.getDataset(datasetId) : undefined;
  return ds && isInside(workerDatasetsDir(), ds.sourceDir) ? { dir, datasetId: ds.id } : null;
}

export function workerMm3MirrorManifest(): Mm3MirrorRun[] {
  let runs: string[] = [];
  try { runs = fs.readdirSync(mm3AdapterRoot(), { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name); } catch { /* none yet */ }
  const lane = gpuLaneBusy() || gpuLaneDepth() > 0;
  return runs.flatMap(run => {
    const found = pushedMm3RunDir(run);
    // Live: training, or a preview may still be rendering into it.
    return found ? [{ run, datasetId: found.datasetId, live: lane || !!queue.activeJobForDataset(found.datasetId), files: mm3MirrorFiles(found.dir) }] : [];
  });
}

/** One manifest entry of one MM3 run; `rel` is matched against the list. */
export async function workerMm3MirrorFile(run: string, rel: string): Promise<{ abs: string; size: number; mtimeMs: number; sha256: string }> {
  const found = pushedMm3RunDir(run);
  if (!found) throw Object.assign(new Error('Run not found'), { status: 404 });
  if (!mm3MirrorFiles(found.dir).some(f => f.rel === rel)) throw Object.assign(new Error('Not a mirrored file of this run'), { status: 404 });
  return servedFile(path.join(found.dir, ...rel.split('/')));
}

// Flash runs are flash-lm-adapters/<run> (its hotstep-run.json names the
// dataset) plus flash-dit-adapters/<run>, which has no manifest of its own and
// travels as `dit/<rel>`. Same terms as MM3: pushed datasets only, and the
// worker keeps its copy and every resume state.

export interface FlashMirrorRun { run: string; datasetId: string; live: boolean; files: MirrorFile[] }

const FLASH_ADAPTER = /^adapter-step(\d{6,})\.safetensors$/;

/** Logs, songs, the manifest, each adapter whose state file has landed (the
 *  trainer writes the adapter in place, then renames its state in) and each
 *  take whose record has landed (the WAV is written first). Never
 *  state-step*.bin: its device hash refuses a resume on another GPU. */
function flashMirrorFiles(lmDir: string, ditDir: string, manifest: MirrorFile): MirrorFile[] {
  const out: MirrorFile[] = [manifest];
  // Links are never followed: a run folder, its previews folder or a file that is a symlink or
  // junction is left out, so nothing outside the run folders can be listed or served.
  const isLink = (p: string) => { try { return fs.lstatSync(p).isSymbolicLink(); } catch { return false; } };
  const scan = (dir: string, prefix: string) => {
    if (isLink(dir)) return;
    const add = (rel: string) => {
      try {
        const st = fs.lstatSync(path.join(dir, ...rel.split('/')));
        if (st.isFile() && st.nlink === 1) out.push({ rel: prefix + rel, size: st.size, mtimeMs: Math.round(st.mtimeMs) });
      } catch { /* gone meanwhile */ }
    };
    const names = (sub: string) => {
      if (sub && isLink(path.join(dir, sub))) return [];
      try { return fs.readdirSync(path.join(dir, sub)).filter(n => MM3_FILE.test(n)); } catch { return []; }
    };
    const top = names('');
    for (const n of ['songs.json', 'training-scores.json', 'train_log.jsonl', 'train-console.log']) if (top.includes(n)) add(n);
    for (const n of top) { const m = FLASH_ADAPTER.exec(n); if (m && top.includes(`state-step${m[1]}.bin`)) add(n); }
    const previews = names('previews');
    for (const n of previews) if (n.endsWith('.wav.json') && previews.includes(n.slice(0, -5))) { add(`previews/${n.slice(0, -5)}`); add(`previews/${n}`); }
  };
  // The manifest is read before any folder is listed: the runner marks a run finished only after
  // its last rung and take are written, so a listed manifest is never newer than the listed rungs.
  scan(lmDir, '');
  scan(path.join(lmDir, 'plan'), 'plan/');
  scan(path.join(lmDir, 'music'), 'music/');
  scan(ditDir, 'dit/');
  return out;
}

function pushedFlashRun(run: string) {
  // A DiT stage that restarted without a state keeps the old folder as <run>.interrupted-<uuid>.
  if (!MM3_FILE.test(run) || run.includes('.interrupted-')) return null;
  let lmDir: string, ditDir: string;
  try { lmDir = flashRunDir(run); ditDir = flashDitRunDir(run); } catch { return null; }
  const snapshot = readFlashManifestSnapshot(lmDir);
  if (!snapshot?.manifest.datasetId) return null;
  const ds = repo.getDataset(snapshot.manifest.datasetId);
  if (!ds || !isInside(workerDatasetsDir(), ds.sourceDir)) return null;
  const { bytes, mtimeMs } = snapshot;
  const manifest = { rel: 'hotstep-run.json', size: bytes.length, mtimeMs, sha256: createHash('sha256').update(bytes).digest('hex') };
  return { lmDir, ditDir, datasetId: ds.id, manifest, bytes };
}

export function workerFlashMirrorManifest(): FlashMirrorRun[] {
  let runs: string[] = [];
  try { runs = fs.readdirSync(flashAdapterRoot(), { withFileTypes: true }).filter(e => e.isDirectory()).map(e => e.name); } catch { /* none yet */ }
  return runs.flatMap(run => {
    const found = pushedFlashRun(run);
    if (!found) return [];
    // Live: its flash-train job (LM, then DiT, with their takes) is queued or running.
    const job = queue.activeJobForDataset(found.datasetId);
    const live = job?.kind === 'flash-train' && (job.opts as { run?: string } | undefined)?.run === run;
    return [{ run, datasetId: found.datasetId, live, files: flashMirrorFiles(found.lmDir, found.ditDir, found.manifest) }];
  });
}

/** One manifest entry of one Flash run; `rel` is matched against the list. */
export async function workerFlashMirrorFile(run: string, rel: string) {
  const found = pushedFlashRun(run);
  if (!found) throw Object.assign(new Error('Run not found'), { status: 404 });
  if (rel === found.manifest.rel) return { ...found.manifest, abs: flashManifestPath(found.lmDir), bytes: found.bytes };
  if (!flashMirrorFiles(found.lmDir, found.ditDir, found.manifest).some(f => f.rel === rel)) throw Object.assign(new Error('Not a mirrored file of this run'), { status: 404 });
  const base = rel.startsWith('dit/') ? found.ditDir : found.lmDir;
  const abs = path.join(base, ...(rel.startsWith('dit/') ? rel.slice(4) : rel).split('/'));
  // The listing skips links; this re-checks the resolved path in case one appeared since.
  if (!isInside(fs.realpathSync(base), fs.realpathSync(abs))) throw Object.assign(new Error('Not a mirrored file of this run'), { status: 404 });
  return servedFile(abs);
}

/** A run that just ended may be about to seed a chained stage: a batch's
 *  refine stage, or the training runner's automatic refinement (posted 1.5 s
 *  after the job ends). Both resume from its optimizer.resume. */
const CHAIN_GRACE_MS = 2 * 60_000;

/** Drop a run's folder and index entry on this worker once the controller
 *  has mirrored it (or discarded it). Refuses while the run is still
 *  training, while a batch is active or the run ended moments ago (the next
 *  chained stage may resume from it), or while any other job for its dataset
 *  is queued or running —
 *  a NAR follow-up or GPU preview job can read this run's checkpoint/output
 *  while the run record itself already shows 'done'; dataset-scoped because
 *  the reading job's own record rarely points back at this folder. Also
 *  refuses a run whose `output` resolves outside the worker's own ladder
 *  tree, guarding against a corrupted index entry. */
export function deleteWorkerMirrorRun(jobId: string): void {
  const run = listAllYue2AitkRuns().find(r => r.jobId === jobId);
  if (!run) throw Object.assign(new Error('Run not found'), { status: 404 });
  if (run.status === 'running') throw Object.assign(new Error('Run is still training'), { status: 409 });
  if (hasActiveBatch() || Date.now() - run.updatedAt < CHAIN_GRACE_MS) throw Object.assign(new Error('A chained training stage may still resume from this run'), { status: 409 });
  if (queue.activeJobForDataset(run.datasetId)) throw Object.assign(new Error('A job is running for this dataset on the worker'), { status: 409 });
  // A manual preview render (training.ts's yue2-joint-previews/render) runs on
  // the GPU lane directly, not through the labeling queue, so
  // activeJobForDataset above never sees it. The lane has no per-dataset
  // tag, so any current or queued reader blocks any delete.
  if (gpuLaneBusy() || gpuLaneDepth() > 0) throw Object.assign(new Error('The GPU is busy rendering on this worker'), { status: 409 });
  const ladderRoot = path.resolve(path.join(config.aceServer.adapters, 'yue2-joint-adapters'));
  const output = path.resolve(run.output);
  // Strict descendant only — isInside treats the root itself as "inside", which
  // would let a corrupted record whose output IS the root delete every ladder.
  if (output === ladderRoot || !isInside(ladderRoot, output)) {
    throw Object.assign(new Error(`Refusing to delete outside the joint adapters folder: ${output}`), { status: 400 });
  }
  deleteYue2AitkRun(jobId);
}

// ── Controller side ─────────────────────────────────────────────────────────

export interface WorkerInfo { name: string; url: string }

/** TRAINING_WORKERS: `LivingRoom=http://192.168.50.50:3001, Other=http://...`. */
export function listWorkers(): WorkerInfo[] {
  const out: WorkerInfo[] = [];
  for (const entry of config.workers.list.split(/[,;\n]/)) {
    const i = entry.indexOf('=');
    if (i <= 0) continue;
    const name = entry.slice(0, i).trim(); const url = entry.slice(i + 1).trim().replace(/\/+$/, '');
    if (name && /^https?:\/\//i.test(url)) out.push({ name, url });
  }
  return out;
}

export const getWorker = (name: string) => listWorkers().find(w => w.name === name);

/** The worker's own entry in TRAINING_WORKER_TOKENS, else the shared TRAINING_WORKER_TOKEN. */
export function workerToken(name: string): string {
  for (const entry of config.workers.tokens.split(/[,;\n]/)) {
    const i = entry.indexOf('='); // the first one: a token can end in `=`
    if (i > 0 && entry.slice(0, i).trim() === name) return entry.slice(i + 1).trim() || config.workers.token;
  }
  return config.workers.token;
}

export function workerFetch(w: WorkerInfo, pathAndQuery: string, init: RequestInit & { duplex?: 'half' } = {}): Promise<globalThis.Response> {
  const headers = new Headers(init.headers);
  const token = workerToken(w.name);
  if (token) headers.set(TOKEN_HEADER, token);
  // Manual: fetch carries a custom header such as the token along to whatever origin a redirect names.
  return fetch(`${w.url}${pathAndQuery}`, { ...init, headers, redirect: 'manual' });
}

export async function workerJson<T>(w: WorkerInfo, pathAndQuery: string, init?: RequestInit): Promise<T> {
  const r = await workerFetch(w, pathAndQuery, init);
  const body = await r.json().catch(() => ({})) as T & { error?: string };
  if (!r.ok) throw Object.assign(new Error(`${w.name}: ${body.error || `HTTP ${r.status}`}`), { status: r.status });
  return body;
}

const jsonInit = (method: string, body: unknown): RequestInit => ({ method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

export async function workerStatus(w: WorkerInfo): Promise<{ name: string; url: string; online: boolean; version?: string; versionMatch?: boolean; engine?: string; error?: string; commit?: string; dirty?: boolean; relation?: string; behind?: number; engineVersion?: string; engineBuiltAt?: string | null; gpu?: { memoryUsedMiB: number; utilization: number } | null; tensorCoreUnlock?: 'on' | 'off' | 'unknown'; job?: { kind: string; dataset: string; done: number; total: number; status: string } | null; idle?: boolean }> {
  try {
    const h = await workerJson<{ version?: string; aceServer?: { status?: string; version?: string }; commit?: string; dirty?: boolean; engineBuiltAt?: string | null; gpu?: { memoryUsedMiB: number; utilization: number } | null; tensorCoreUnlock?: 'on' | 'off' | 'unknown'; job?: { kind: string; dataset: string; done: number; total: number; status: string } | null; idle?: boolean }>(w, '/api/training/worker/status', { signal: AbortSignal.timeout(6000) });
    const relation = h.commit ? classifyCommit(h.commit, currentCommit()) : undefined;
    return { name: w.name, url: w.url, online: true, version: h.version, versionMatch: h.version === APP_VERSION, engine: h.aceServer?.status, engineVersion: h.aceServer?.version, engineBuiltAt: h.engineBuiltAt, commit: h.commit, dirty: h.dirty, relation: relation?.relation, behind: relation?.commits, gpu: h.gpu, tensorCoreUnlock: h.tensorCoreUnlock, job: h.job, idle: h.idle };
  } catch (err: any) {
    if (err?.status === 404) {
      try {
        const old = await workerJson<{ version?: string; aceServer?: { status?: string; version?: string } }>(w, '/api/health', { signal: AbortSignal.timeout(4000) });
        return { name: w.name, url: w.url, online: true, version: old.version, versionMatch: old.version === APP_VERSION, engine: old.aceServer?.status, engineVersion: old.aceServer?.version, error: 'Worker update API unavailable; this worker needs a one-time bootstrap' };
      } catch { /* report the original status failure below */ }
    }
    return { name: w.name, url: w.url, online: false, error: err?.cause?.code || err?.message || String(err) };
  }
}

// Node limits the time for a whole request, even while bytes are arriving.
// Group small files to save round trips. A larger array travels on its own.
const FLASH_UPLOAD_BATCH_BYTES = 8 * 1024 * 1024;

async function pushFlashCorpus(w: WorkerInfo, url: string, ds: TrainingDatasetRow) {
  const samples = await buildSamples(ds);
  if (flashPrepared(ds.slug, samples, ds.customTag)?.stale !== false) return;
  const dir = flashCorpusDir(ds.slug);
  const transfer = flashTransferManifest(fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8'), samples, 'send');
  if (!transfer) return;
  const manifest = new Blob([transfer.manifest]);
  const batches = [new FormData()];
  batches[0].append('manifest.jsonl', manifest, 'manifest.jsonl');
  let bytes = manifest.size;
  let batchBytes = 0;
  for (const rel of ['source.json', ...transfer.files]) {
    const file = resolveDatasetFile(dir, ds.slug, rel);
    if (!fs.lstatSync(path.dirname(file), { throwIfNoEntry: false })?.isDirectory() ||
        !fs.lstatSync(file, { throwIfNoEntry: false })?.isFile()) return;
    const blob = await fs.openAsBlob(file);
    if (!blob.size) return;
    if (rel !== 'source.json' && (!batchBytes || batchBytes + blob.size > FLASH_UPLOAD_BATCH_BYTES)) {
      batches.push(new FormData());
      batchBytes = 0;
    }
    batches.at(-1)!.append(rel, blob, path.basename(rel));
    if (rel !== 'source.json') batchBytes += blob.size;
    bytes += blob.size;
  }
  let endpoint = url;
  for (const body of batches) {
    let receipt: FlashReceipt;
    try {
      receipt = await workerJson<FlashReceipt>(w, endpoint, { method: 'POST', body });
    } catch (err: any) {
      // A slow individual file or a proxy deadline can still cut the upload.
      // Let the normal worker status check decide if Prepare can run there.
      if (err.status !== 408 && !(err instanceof TypeError)) throw err;
      console.warn(`[Workers] ${w.name}: Flash upload for ${ds.slug} interrupted: ${err.message}`);
      return;
    }
    if ('upload' in receipt) {
      endpoint = `${url}&upload=${encodeURIComponent(receipt.upload)}`;
    } else if (receipt.installed) {
      return { sent: transfer.files.length + 2, bytes };
    } else {
      console.warn(`[Workers] ${w.name} declined the prepared Flash set for ${ds.slug}. Checking its own preparation needs.`);
      return;
    }
  }
}

/** Send whatever the worker's copy lacks (by size and mtime), the preview
 *  lyrics this machine's Lyric Studio would have picked, then the row. */
export async function pushDataset(w: WorkerInfo, ds: TrainingDatasetRow, family: DispatchFamily = 'yue2'): Promise<{ sent: number; skipped: number; bytes: number }> {
  const base = `/api/training/worker/datasets/${encodeURIComponent(ds.id)}`;
  const flash = family === 'flash';
  const q = `slug=${encodeURIComponent(ds.slug)}${flash ? '&flash=1' : ''}`;
  const { files: theirs } = await workerJson<{ files: Record<string, FileStamp> }>(w, `${base}/files?${q}`);
  const put = async (rel: string, body: BodyInit, mtimeMs: number, size?: number) => {
    const r = await workerFetch(w, `${base}/file?${q}&rel=${encodeURIComponent(rel)}&mtime=${mtimeMs}`, {
      method: 'PUT', body, duplex: 'half',
      headers: { 'content-type': 'application/octet-stream', ...(size !== undefined ? { 'content-length': String(size) } : {}) },
    });
    if (!r.ok) throw new Error(`${w.name}: sending ${rel} failed: ${((await r.json().catch(() => ({}))) as { error?: string }).error || `HTTP ${r.status}`}`);
  };
  let sent = 0, skipped = 0, bytes = 0;
  for (const [rel, st] of Object.entries(datasetFiles(ds.sourceDir, ds.recursive, ds.slug, flash))) {
    const t = theirs[rel];
    if (t && t.size === st.size && (flash ? t.mtimeMs === st.mtimeMs : Math.abs(t.mtimeMs - st.mtimeMs) < 2000)) { skipped++; continue; }
    const abs = resolveDatasetFile(ds.sourceDir, ds.slug, rel);
    await put(rel, Readable.toWeb(fs.createReadStream(abs)) as ReadableStream, st.mtimeMs, st.size);
    sent++; bytes += st.size;
  }
  const gen = ds.lyricsSetId ? latestGenerationLyrics(ds.lyricsSetId) : undefined;
  if (gen) await put(PUSHED_PREVIEW_LYRICS, JSON.stringify(gen), Date.now());
  const { needsFlashCorpus } = await workerJson<{ needsFlashCorpus?: boolean }>(w, base, jsonInit('POST', { row: ds, flash: flash || undefined }));
  if (flash && needsFlashCorpus) {
    const corpus = await pushFlashCorpus(w, `${base}?${q}`, ds);
    if (corpus) { sent += corpus.sent; bytes += corpus.bytes; }
  }
  return { sent, skipped, bytes };
}

// Dispatch: caption here → push → queue on the worker's batch, per dataset,
// so the worker starts training the first while the rest are still captioning.
// MM3 skips the captioning: its `.mm3.txt` captions are made in the Enhance
// panel beforehand and travel with the audio. Flash checks the worker's
// status after the dataset and any current prepared set arrive.

export type DispatchFamily = 'yue2' | 'mm3' | 'flash';
export type DispatchItemStatus = 'pending' | 'captioning' | 'pushing' | 'queued' | 'failed';
export interface DispatchItem { datasetId: string; name: string; status: DispatchItemStatus; error: string | null; sent?: number; bytes?: number }
export interface DispatchState { worker: string; family: DispatchFamily; batchId: string | null; items: DispatchItem[]; running: boolean; startedAt: number }
export interface DispatchInput { family?: DispatchFamily; datasetIds: string[]; lyricTiming: boolean; clearCache?: boolean; recipe: Record<string, unknown> }

// ponytail: in memory; a restart mid-dispatch loses the queue line (not the
// worker's batch) and the user dispatches the rest again, which re-sends nothing.
const dispatches = new Map<string, DispatchState & { input: DispatchInput }>();
const sleep = (ms: number) => new Promise<void>(r => setTimeout(r, ms));
const CAPTION_ATTEMPTS = 3;
const CAPTION_RETRY_WAIT_MS = 5 * 60_000;

export function getDispatch(worker: string): DispatchState | null {
  const d = dispatches.get(worker);
  if (!d) return null;
  const { input, ...state } = d;
  return state;
}

export function startDispatch(w: WorkerInfo, input: DispatchInput): DispatchState | { error: string } {
  const items: DispatchItem[] = [];
  for (const id of input.datasetIds) {
    const ds = repo.getDataset(id);
    if (!ds) return { error: `Dataset not found: ${id}` };
    items.push({ datasetId: id, name: ds.name || ds.slug, status: 'pending', error: null });
  }
  if (!items.length) return { error: 'Select at least one dataset' };
  const family = input.family ?? 'yue2';
  const live = dispatches.get(w.name);
  if (live?.running) {
    // Joined items take the live dispatch's recipe and batch, so a family mix would train with the wrong one.
    if (live.family !== family) return { error: `A ${familyName(live.family)} dispatch to ${w.name} is still sending; start this one when it finishes` };
    if (family === 'flash' && !sameFlashRecipe(flashBatchRecipe(live.input.recipe), input.recipe)) {
      return { error: `A Flash dispatch to ${w.name} is still sending with another recipe. Use that recipe or wait for the batch to finish.` };
    }
    for (const item of items) if (!live.items.some(i => i.datasetId === item.datasetId && i.status !== 'failed')) live.items.push(item);
    return getDispatch(w.name)!;
  }
  const state = { worker: w.name, family, batchId: null, items, running: true, startedAt: Date.now(), input };
  dispatches.set(w.name, state);
  void runDispatch(w, state);
  return getDispatch(w.name)!;
}

async function runDispatch(w: WorkerInfo, state: DispatchState & { input: DispatchInput }): Promise<void> {
  for (let i = 0; i < state.items.length; i++) {
    const item = state.items[i];
    if (item.status !== 'pending') continue;
    try {
      const ds = repo.getDataset(item.datasetId);
      if (!ds) throw new Error('Dataset not found');
      if (state.family === 'mm3') checkMm3Sendable(ds);
      else if (state.family === 'yue2' && state.input.recipe.autoCaption) { item.status = 'captioning'; await captionHere(ds, state.input.recipe.autoCaption as { provider?: string; model?: string }); }
      item.status = 'pushing';
      const pushed = await pushDataset(w, ds, state.family);
      item.sent = pushed.sent; item.bytes = pushed.bytes;
      if (state.family === 'flash') await checkFlashOnWorker(w, ds.id, state.input.recipe);
      await queueOnWorker(w, state, item.datasetId);
      item.status = 'queued';
    } catch (err: any) {
      item.status = 'failed'; item.error = err?.message || String(err);
      console.warn(`[Workers] ${w.name}: ${item.name} not dispatched: ${item.error}`);
    }
  }
  state.running = false;
}

/** YuE2 captions for the tracks that have none, written here with Gemini (never
 *  MOSS) so the worker needs no API keys. Retried like the batch's own stage,
 *  since one network blip fails every call at once. */
async function captionHere(ds: TrainingDatasetRow, want: { provider?: string; model?: string }): Promise<void> {
  const body = { provider: 'gemini', ...(want.provider === 'gemini' && want.model ? { model: want.model } : {}) };
  for (let attempt = 1; attempt <= CAPTION_ATTEMPTS; attempt++) {
    if (!(await samplesMissingYue2Caption(ds)).length) return;
    if (attempt > 1) await sleep(CAPTION_RETRY_WAIT_MS);
    const r = await fetch(`http://127.0.0.1:${config.server.port}/api/training/datasets/${encodeURIComponent(ds.id)}/yue2-captions-missing`, jsonInit('POST', body));
    const payload = await r.json().catch(() => ({})) as { jobId?: string; error?: string };
    if (!r.ok) throw new Error(`Captions: ${payload.error || `HTTP ${r.status}`}`);
    for (let job = payload.jobId ? queue.getJob(payload.jobId) : undefined; job && (job.status === 'queued' || job.status === 'running'); job = queue.getJob(job.id)) await sleep(1500);
  }
  const left = (await samplesMissingYue2Caption(ds)).length;
  if (left) throw new Error(`${left} track(s) still have no YuE2 caption after ${CAPTION_ATTEMPTS} Gemini passes; not sent to train on the long ACE captions`);
}

const familyName = (f: string | undefined) => f === 'mm3' ? 'MiniMax-Music3' : f === 'heartmula' ? 'HeartMuLa' : f === 'flash' ? 'Flash' : 'YuE2';

/** What would otherwise fail the item on the worker hours later, read from its
 *  own Flash status once the dataset is there: an engine that cannot train
 *  Flash, a missing training file, or a latent encoder its prepare would need. */
async function checkFlashOnWorker(w: WorkerInfo, datasetId: string, recipe: Record<string, unknown>): Promise<void> {
  const s = await workerJson<FlashStatusResponse>(w, `/api/training/datasets/${encodeURIComponent(datasetId)}/flash`);
  if (!s.trainable) throw new Error(`${w.name}: ${s.blockedReason || 'its engine cannot train Flash'}`);
  if (recipe.lm !== undefined && !s.lmModels?.some(model => model.filename === recipe.lm)) {
    throw new Error(`${w.name} does not have the selected Flash training LM ${recipe.lm} installed`);
  }
  // Match flash-train's batch defaults. New scores require new tokens only with re-ranking.
  const options = recipe.recipe as { rerank?: boolean; planScore?: { enabled?: boolean } } | undefined;
  const wantsPlan = options?.planScore === undefined || options.planScore?.enabled === true;
  const canScore = s.tracksWithScores === s.usableTracks || !s.missingSheetModels?.length;
  const prepares = flashPreparationNeeded(s.prepared, recipe.trainDit === true, wantsPlan && canScore, options?.rerank !== false) === 'full';
  const missing = (s.missingModels ?? []).filter(file => prepares || file === 'flash-lm-bf16');
  if (missing.length) throw new Error(`${w.name} is missing Flash training files: ${missing.join(', ')}`);
  if (recipe.trainDit && !s.ditModelInstalled) throw new Error(`${w.name} has no Flash DiT training weights (flash-dit-bf16); install the Flash DiT Training Pack there, or turn DiT off`);
  const encoder = (recipe.prepare as { latentEncoderId?: string } | undefined)?.latentEncoderId ?? (recipe.trainDit ? flashLatentEncoderFor(s.latentEncoders) : undefined);
  if (prepares && encoder && !s.latentEncoders?.some(e => e.id === encoder && e.installed)) throw new Error(`${w.name} does not have the Flash latent encoder ${encoder} installed`);
}

/** What the worker's MM3 stages refuse, checked before any audio crosses the
 *  network: a built manifest at the dataset folder's dataset.json (the push
 *  sends that folder, nothing outside it) and at least one `.mm3.txt` caption. */
function checkMm3Sendable(ds: TrainingDatasetRow): void {
  const manifest = ds.datasetJsonPath;
  if (!ds.builtAt || !manifest || !fs.existsSync(manifest)) throw new Error('Build the dataset first');
  // upsertPushedDataset adopts exactly <folder>/dataset.json on the worker.
  if (path.resolve(manifest) !== path.resolve(ds.sourceDir, 'dataset.json')) throw new Error(`Its manifest is not the dataset folder's dataset.json, so the worker would not find it: ${manifest}`);
  const c = countMm3Captions(manifest, ds.sourceDir);
  if (c.total > 0 && c.captioned === 0) throw new Error(`None of its ${c.total} tracks has a MiniMax-Music3 caption; make them in the Enhance panel first`);
}

/** Apply the dispatch and /flash-batch omissions to an outgoing submission. */
function flashBatchRecipe(input: Record<string, unknown>) {
  const { resumeRun: _resume, ...rest } = withoutGpu(input);
  const preview = rest.preview && typeof rest.preview === 'object' ? (({ songId: _song, ...p }) => p)(rest.preview as Record<string, unknown>) : rest.preview;
  return { ...rest, ...(preview !== undefined ? { preview } : {}) };
}

export function sameFlashRecipe(stored: Record<string, unknown> | undefined, sent: Record<string, unknown>): boolean {
  if (!stored) return false;
  const canon = (v: unknown): unknown => Array.isArray(v) ? v.map(canon)
    : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).filter(([, x]) => x !== undefined).sort(([a], [b]) => a < b ? -1 : 1).map(([k, x]) => [k, canon(x)])) : v;
  return JSON.stringify(canon(stored)) === JSON.stringify(canon(flashBatchRecipe(sent)));
}

/** A GPU UUID names a card on this machine; the worker throws on it. */
function withoutGpu(recipe: Record<string, unknown>): Record<string, unknown> {
  const { gpuUuid: _gpu, prepare, ...rest } = recipe;
  if (!prepare || typeof prepare !== 'object') return rest;
  const { gpuUuid: _prepGpu, ...prep } = prepare as Record<string, unknown>;
  return { ...rest, prepare: prep };
}

async function queueOnWorker(w: WorkerInfo, state: DispatchState & { input: DispatchInput }, datasetId: string): Promise<void> {
  if (state.batchId) {
    const r = await workerFetch(w, `/api/training/yue2-batch/${encodeURIComponent(state.batchId)}/items`, jsonInit('POST', { datasetIds: [datasetId] }));
    if (r.ok) return;
    // 409: that batch finished before this dataset was ready; start another.
  }
  const { lyricTiming, clearCache, recipe } = state.input;
  const start = state.family === 'mm3'
    ? await workerFetch(w, '/api/training/mm3-batch', jsonInit('POST', { datasetIds: [datasetId], clearCache, recipe }))
    : state.family === 'flash'
    ? await workerFetch(w, '/api/training/flash-batch', jsonInit('POST', { datasetIds: [datasetId], recipe: withoutGpu(recipe) }))
    : await workerFetch(w, '/api/training/yue2-batch', jsonInit('POST', { datasetIds: [datasetId], lyricTiming, clearCache, recipe: { ...recipe, autoCaption: false } }));
  if (start.ok) { state.batchId = ((await start.json()) as { batch: { id: string } }).batch.id; return; }
  if (start.status !== 409) throw new Error(`${w.name}: ${((await start.json().catch(() => ({}))) as { error?: string }).error || `HTTP ${start.status}`}`);
  // The worker is already running a batch someone else started: join it, if it trains the same family.
  const { batches } = await workerJson<{ batches: Array<{ id: string; status: string; family?: string; recipe?: Record<string, unknown> }> }>(w, '/api/training/yue2-batch');
  const active = batches.find(b => b.status === 'running' || b.status === 'paused');
  if (!active) throw new Error(`${w.name}: batch start refused and no active batch to join`);
  if ((active.family ?? 'yue2') !== state.family) throw new Error(`${w.name} is running a ${familyName(active.family)} batch; send this once it finishes`);
  // A joined item trains with the running batch's recipe, so the one preflight checked must be it.
  if (state.family === 'flash' && !sameFlashRecipe(active.recipe, recipe)) {
    throw new Error(`${w.name} is running a Flash batch with another recipe; send this once it finishes, or with that recipe`);
  }
  await workerJson(w, `/api/training/yue2-batch/${encodeURIComponent(active.id)}/items`, jsonInit('POST', { datasetIds: [datasetId] }));
  state.batchId = active.id;
}

/** A pull taken before the rung pick brings the worker's provisional link
 *  (the last rung); the pull after the pick brings the chosen rung into the
 *  same run folder. Drop the old pair so the folder keeps only the linked
 *  checkpoint, but only when the worker linked the new pair after this
 *  machine linked the old one (a later local pick is never undone), the old
 *  pair is inside the adapters root and in the new pair's own run folder,
 *  and no link or album preset still names it. */
function dropSupersededPull(root: string, old: Yue2LinkedPair | undefined, newAr: string, newAt: string): void {
  if (!old?.arPath || !old.narPath || !(Date.parse(newAt) > Date.parse(old.at))) return;
  const id = (p: string) => path.resolve(p).toLowerCase();
  const oldDir = path.dirname(old.arPath);
  if (id(path.dirname(old.narPath)) !== id(oldDir) || id(oldDir) === id(path.dirname(newAr))) return;
  const runOf = (p: string) => path.relative(root, p).split(/[\\/]/)[0].toLowerCase();
  if (!isInside(root, old.arPath) || !isInside(root, old.narPath) || !runOf(newAr) || runOf(old.arPath) !== runOf(newAr)) return;
  const named = new Set([
    ...Object.values(readYue2Linked()).flatMap(p => [p.arPath, p.narPath]),
    ...getAllPresets().flatMap(p => [p.yue2_ar_adapter_path, p.yue2_nar_adapter_path]),
  ].filter((p): p is string => typeof p === 'string' && !!p).map(id));
  if (named.has(id(old.arPath)) || named.has(id(old.narPath))) return;
  for (const f of [old.arPath, old.narPath]) fs.rmSync(f, { force: true });
  // Empty checkpoint and segment folders go too; anything else stops it.
  const runDir = id(path.join(root, runOf(newAr)));
  for (let d = oldDir; id(d) !== runDir && isInside(root, d); d = path.dirname(d)) {
    try { fs.rmdirSync(d); } catch { break; }
  }
}

/** Fetch every linked pair whose dataset exists here and link it to this
 *  machine's presets. Files already here at the same size are not re-sent. */
export async function pullLinked(w: WorkerInfo): Promise<Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }>> {
  const { linked } = await workerJson<{ linked: ReturnType<typeof workerLinkedPairs> }>(w, '/api/training/worker/linked');
  const root = config.aceServer.adapters;
  const out: Array<{ slug: string; status: 'fetched' | 'current' | 'no-dataset'; bytes: number }> = [];
  for (const pair of linked) {
    const ds = repo.listDatasets().find(d => d.slug.toLowerCase() === pair.slug.toLowerCase());
    if (!ds) { out.push({ slug: pair.slug, status: 'no-dataset', bytes: 0 }); continue; }
    let bytes = 0;
    const local: string[] = [];
    for (const f of [pair.ar, pair.nar]) {
      const dest = path.resolve(root, f.rel);
      if (!isInside(root, dest)) throw new Error(`Refused path from ${w.name}: ${f.rel}`);
      local.push(dest);
      try { if (fs.statSync(dest).size === f.size) continue; } catch { /* not here yet */ }
      const r = await workerFetch(w, `/api/training/worker/adapter-file?rel=${encodeURIComponent(f.rel)}`);
      if (!r.ok || !r.body) throw new Error(`${w.name}: fetching ${f.rel} failed (HTTP ${r.status})`);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      await pipeline(Readable.fromWeb(r.body as any), fs.createWriteStream(`${dest}.part`));
      fs.renameSync(`${dest}.part`, dest);
      bytes += f.size;
    }
    const before = readYue2Linked()[ds.slug.toLowerCase()];
    if (refreshYue2PresetsForJointCheckpoint(ds, local[0], local[1]).linked) {
      try { dropSupersededPull(root, before, local[0], pair.at); }
      catch (err: any) { console.warn(`[Training] ${w.name} pull ${ds.slug}: could not remove the superseded pair: ${err?.message || err}`); }
    }
    bytes += await pullLinkedLogs(w, ds.slug, pair);
    out.push({ slug: pair.slug, status: bytes ? 'fetched' : 'current', bytes });
  }
  return out;
}

const SAFE_NAME = /^[A-Za-z0-9._-]+$/;

/** Fetch a linked pair's train.jsonl file(s) through the same adapter-file
 *  route as the two safetensors, and note which rung was kept. An old
 *  worker sends no jobId/logs, so this is a no-op for it. jobId is validated
 *  once up front: noteYue2TrainLog builds its sidecar path from it too, so an
 *  unsafe jobId must skip the whole pair, not just the per-log fetch loop. */
async function pullLinkedLogs(w: WorkerInfo, slug: string, pair: ReturnType<typeof workerLinkedPairs>[number]): Promise<number> {
  if (!pair.jobId) return 0;
  if (!SAFE_NAME.test(pair.jobId) || pair.jobId === '.' || pair.jobId === '..') {
    console.warn(`[Workers] ${w.name}: skipping train log with an unsafe jobId (${pair.jobId})`); return 0;
  }
  const archiveDir = path.resolve(trainLogArchiveDir(slug));
  let bytes = 0;
  for (const log of pair.logs ?? []) {
    if (!SAFE_NAME.test(log.seg) || log.seg === '.' || log.seg === '..') {
      console.warn(`[Workers] ${w.name}: skipping train log with an unsafe seg (${log.seg})`); continue;
    }
    const dest = path.resolve(archiveDir, `${pair.jobId}-${log.seg}.jsonl`);
    if (!isInside(archiveDir, dest)) { console.warn(`[Workers] ${w.name}: refused train log path ${log.rel}`); continue; }
    try { if (fs.statSync(dest).size === log.size) continue; } catch { /* not here yet */ }
    const r = await workerFetch(w, `/api/training/worker/adapter-file?rel=${encodeURIComponent(log.rel)}`);
    if (!r.ok || !r.body) { console.warn(`[Workers] ${w.name}: fetching ${log.rel} failed (HTTP ${r.status})`); continue; }
    fs.mkdirSync(archiveDir, { recursive: true });
    await pipeline(Readable.fromWeb(r.body as any), fs.createWriteStream(`${dest}.part`));
    fs.renameSync(`${dest}.part`, dest);
    bytes += log.size;
  }
  try { noteYue2TrainLog(slug, pair.jobId, { ...(pair.keptStep !== undefined ? { keptStep: pair.keptStep } : {}), pulledFrom: w.name, pulledAt: Date.now() }); }
  catch (err: any) { console.warn(`[Workers] ${w.name}: could not note the loss log of run ${pair.jobId}: ${err?.message || err}`); }
  return bytes;
}

// Proxy: the Training Studio's /api/training calls, sent to a worker.

// The browser's own login is for this machine: it never reaches a worker, and a worker sets no cookie here.
// Nor does its Origin: this machine has checked it, and a worker would refuse a write from one it doesn't know.
const DROP_REQUEST = new Set(['host', 'connection', 'content-length', 'transfer-encoding', 'keep-alive', 'upgrade', 'accept-encoding',
  'cookie', 'authorization', 'x-hotstep-token', 'origin', TOKEN_HEADER]);
const DROP_RESPONSE = new Set(['connection', 'transfer-encoding', 'keep-alive', 'content-encoding', 'set-cookie']);

/** Mounted at /api/workers/:name/api. Training routes only. Server-built
 *  /api/training/ URLs in JSON (preview audio) are rewritten to come back
 *  through the proxy. */
export async function proxyToWorker(req: Request, res: Response): Promise<void> {
  const w = getWorker(req.params.name as string);
  if (!w) { res.status(404).json({ error: `No training worker named ${req.params.name}` }); return; }
  // As fetch will send it: `/training/../songs` leaves the training routes.
  const url = new URL(`http://worker${req.url.startsWith('/training/') ? req.url : '/'}`);
  if (!url.pathname.startsWith('/training/')) { res.status(403).json({ error: 'Only training routes are forwarded to a worker' }); return; }
  // An operation names its worker in its body and is accepted here; it never
  // travels through "Train on" (contracts/trainingOperation.ts).
  if (/^\/training\/ops(\/|$)/.test(url.pathname)) {
    res.status(403).json({ error: 'Training operations go to this machine with an explicit worker, not through the worker proxy' });
    return;
  }
  const ac = new AbortController();
  res.on('close', () => ac.abort());
  const headers: Record<string, string> = {};
  for (const [k, v] of Object.entries(req.headers)) if (typeof v === 'string' && !DROP_REQUEST.has(k)) headers[k] = v;
  const token = workerToken(w.name);
  if (token) headers[TOKEN_HEADER] = token;
  const hasBody = req.method !== 'GET' && req.method !== 'HEAD';
  let r: globalThis.Response;
  try {
    r = await fetch(`${w.url}/api${url.pathname}${url.search}`, {
      method: req.method, headers, signal: ac.signal, redirect: 'manual',
      ...(hasBody ? { body: Readable.toWeb(req) as ReadableStream, duplex: 'half' } : {}),
    } as RequestInit);
  } catch (err: any) {
    if (!res.headersSent && !ac.signal.aborted) res.status(502).json({ error: `Training worker ${w.name} is unreachable: ${err?.cause?.code || err?.message || err}` });
    return;
  }
  res.status(r.status);
  const json = (r.headers.get('content-type') ?? '').includes('application/json');
  const encoded = r.headers.has('content-encoding');
  r.headers.forEach((v, k) => { if (!DROP_RESPONSE.has(k) && !(k === 'content-length' && (json || encoded))) res.setHeader(k, v); });
  if (json) {
    const text = await r.text();
    res.send(text.replaceAll('"/api/training/', `"/api/workers/${encodeURIComponent(w.name)}/api/training/`));
    return;
  }
  if (!r.body) { res.end(); return; }
  Readable.fromWeb(r.body as any).on('error', () => res.destroy()).pipe(res);
}

