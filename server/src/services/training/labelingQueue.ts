// training/labelingQueue.ts — the Dataset Studio job engine
//
// Structurally a sibling of routes/midiStudio.ts (job Map, replayable event
// buffer, SSE listener set, _meta.json persistence) with three differences:
//   * no child process — all work is in-process (HTTP to ace-server, execFile
//     for Essentia, fetch for Genius/LLM), so cancellation is an AbortController
//   * TWO promise-chain queues — a GPU lane and a network/CPU lane (laneFor);
//     originally one global chain for all kinds (D10), split 2026-07-30 when
//     the trainers joined it and started blocking labeling for hours
//   * one active job per dataset, enforced at the route layer with a 409
//
// Two copies of the app can share one training folder (services/instance.ts).
// Each job's _meta.json carries its owner (instance id and PID). A restart
// fails only jobs whose owner is dead, and a dataset a live process in the
// other copy is working on is busy here too (a claim in the database).
//
// Within a label job, Essentia + tag reading (Pass A) and the network steps
// (Pass B) run as concurrent lanes, so the review grid populates within seconds
// while Genius/LLM work is still going. Per-service throughput is governed by
// the limiters in rateLimit.ts, not by hardcoded sleeps.
//
// Spec: docs/plans/2026-07-27-dataset-studio-implementation.md §4.7, §4.8, §7.1, §7.9

import fs from 'fs';
import path from 'path';
import { randomUUID } from 'crypto';
import { execSync, type ChildProcess } from 'child_process';
import type { Response } from 'express';
import { pushLog } from '../../routes/logs.js';
import { closeTrainingLog, logTraining } from '../logger.js';
import { config } from '../../config.js';
import { jobsDir } from './paths.js';
import { plainDiskError } from './diskSpace.js';
import { claim, describeOwner, foreignClaim, isMine, owner, ownerAlive, release, type Owner } from '../instance.js';
import { buildSamples, loadSidecarMetadata, sampleFromParts } from './datasetScan.js';
import { mergeFields, writeSidecar } from './sidecarIO.js';
import {
  clearTransientStatus, clearTransientStatuses, patchLabel, readLabel, setTransientStatus,
} from './labelStore.js';
import { analyzeWithEssentia, essentiaAvailable, essentiaKeyString, reconcileEssentiaBpm } from './essentiaClient.js';
import { analyzeTempoWithBeatThis, beatThisAvailable } from './beatThisClient.js';
import { abcKeyString, readAbcSidecar, withAbcTempo, writeAbcSidecar } from './abcSidecar.js';
import { captionLimiter, essentiaLimiter, geniusLimiter } from './rateLimit.js';
import { AbortError, runUnderstand } from './understandClient.js';
import {
  enhanceCaption, enhanceGenius, GeniusNoArtistError, resolveArtistTitle,
} from './enhanceService.js';
import { buildDataset } from './datasetBuilder.js';
import { missingYue2SheetModels } from './yue2Sheet.js';
import { selectedGpuFreeMB } from '../gpuDevices.js';
import * as audioMeta from './audioMeta.js';
import { getDataset, updateCounters, updateDataset } from './datasetsRepo.js';
import type { AceRequest } from '../aceClient.js';
import {
  arbitrateSidecarGenre, captionerPeakMB, clearMossBatch, dropLocalLyrics, genreHint, isLocalCaptioner,
  LOCAL_CAPTIONER_NAMES, LYRICS_NOT_READY, prepareLocalLyrics, prepareMossBatch, takeLocalLyrics,
  takeSettledLocalLyrics, whenLocalLyricsSettled, type LocalCaptioner, type MossProgress,
} from './mossCaption.js';
import { captionSampleForYue2, writeYue2Sidecar } from './yue2CaptionJob.js';
import { hasSectionTags, normaliseLyricTags, transferTags } from './lyricTags.js';
import type {
  BuildOptions, CaptionOptions, FieldSource, GeniusOptions, LabelOptions, MergePolicy, NormaliseLyricsOptions,
  TrainingDatasetRow, TrainingJobKind, TrainingJobStatus, TrainingJobSummary,
  TrainingSample, TrainingStreamEvent,
} from './types.js';

const MAX_EVENTS = 2000;
const ENGINE_FAILURE_LIMIT = 3; // consecutive connection failures before we give up

/**
 * Run `body` over every target with at most `pool` in flight, stopping the
 * moment the job is cancelled.
 *
 * Replaces the `for (const sample of targets) { ...; await sleep(DELAY) }`
 * shape the Genius and caption jobs both used. The per-call spacing that sleep
 * provided now lives in the service limiter, which paces call STARTS instead of
 * idling between completions — with concurrency 1 the two are equivalent, and
 * above 1 only the limiter is correct.
 *
 * `body` is expected to handle its own per-sample errors (both callers mark the
 * row and continue); anything that escapes stops that worker only.
 */
async function runPooled(
  job: TrainingJob,
  targets: TrainingSample[],
  pool: number,
  body: (sample: TrainingSample) => Promise<void>,
): Promise<void> {
  let cursor = 0;
  const worker = async (): Promise<void> => {
    for (;;) {
      if (isCancelled(job)) return;
      const index = cursor++;
      if (index >= targets.length) return;
      await body(targets[index]);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, pool) }, () => worker()));
}

export interface TrainingJob {
  result?: TrainingJobSummary['result'];
  id: string;
  datasetId: string;
  kind: TrainingJobKind;
  status: TrainingJobStatus;
  total: number;
  done: number;
  failed: number;
  currentSampleId: string | null;
  phase: string;
  engineQueueDepth: number;
  error: string | null;
  createdAt: number;
  startedAt: number | null;
  finishedAt: number | null;
  sampleIds: string[];
  opts: unknown;
  events: TrainingStreamEvent[];
  listeners: Set<Response>;
  controller: AbortController;
  /** Live child process for job kinds that spawn one (preprocess → ace-train).
   *  An AbortController does nothing to a spawned process — cancelJob() kills
   *  this directly. */
  child?: ChildProcess;
  /** Every live runYue2AceTrain child, for a job that runs two at once
   *  (Flash Prepare's lead sheets beside its tokens). Killed with `child`. */
  children?: Set<ChildProcess>;
  /** Graceful trainer cancellation; the GPU lane stays held until close/restart. */
  cancelChild?: () => void;
  cleanupPending?: boolean;
  /** The process running this job. A stand-in for another copy's job
   *  (activeJobForDataset) carries that copy's owner. */
  owner?: Owner;
}

/** What _meta.json holds: the summary plus the owner (absent in legacy files)
 *  and, while a stopped trainer is still exiting, cleanupPending. */
type MetaFile = TrainingJobSummary & { owner?: Owner; cleanupPending?: boolean };

const jobs = new Map<string, TrainingJob>();
const datasetKey = (datasetId: string) => `dataset:${datasetId}`;
// Two serial chains, not one — see laneFor(). GPU work (trainers, preprocess,
// calibrations) must not block CPU/network work (labeling, Genius, captions).
let gpuTail: Promise<void> = Promise.resolve();
let netTail: Promise<void> = Promise.resolve();

// ── Job model ────────────────────────────────────────────────────────────

export function toSummary(job: TrainingJob): TrainingJobSummary {
  return {
    id: job.id,
    datasetId: job.datasetId,
    kind: job.kind,
    status: job.status,
    total: job.total,
    done: job.done,
    failed: job.failed,
    currentSampleId: job.currentSampleId,
    phase: job.phase,
    engineQueueDepth: job.engineQueueDepth,
    error: job.error,
    createdAt: job.createdAt,
    startedAt: job.startedAt,
    finishedAt: job.finishedAt,
    ...(job.result ? { result: job.result } : {}),
  };
}

export function createJob(
  kind: TrainingJobKind,
  datasetId: string,
  sampleIds: string[],
  opts: unknown,
): TrainingJob {
  const job: TrainingJob = {
    id: randomUUID(),
    datasetId,
    kind,
    status: 'queued',
    total: sampleIds.length,
    done: 0,
    failed: 0,
    currentSampleId: null,
    phase: 'queued',
    engineQueueDepth: 0,
    error: null,
    createdAt: Date.now(),
    startedAt: null,
    finishedAt: null,
    sampleIds,
    opts,
    events: [],
    listeners: new Set(),
    controller: new AbortController(),
    owner: owner(),
  };
  if (datasetId) {
    const held = claim(datasetKey(datasetId), job.id, jobStillActive);
    if (held) throw new Error(`This dataset is busy in ${describeOwner(held.instance)} (job ${held.holder}); wait for it or stop it there`);
  }
  jobs.set(job.id, job);
  // On disk from the start, not only once it ends: a job the server dies
  // during must still be there for recoverStaleJobs to mark failed.
  persistMeta(job);
  return job;
}

export function getJob(id: string): TrainingJob | undefined {
  return jobs.get(id);
}

function readMeta(id: string): MetaFile | null {
  try { return JSON.parse(fs.readFileSync(path.join(jobsDir(), id, '_meta.json'), 'utf-8')) as MetaFile; }
  catch { return null; }
}

/** A claimed job is still going: its record says queued or running, a
 *  cancelled trainer is still exiting (cleanupPending), or it has no record
 *  yet. A claim its owner forgot to release frees itself. */
function jobStillActive(id: string): boolean {
  const meta = readMeta(id);
  return !meta || meta.status === 'queued' || meta.status === 'running' || meta.cleanupPending === true;
}

export function activeJobForDataset(datasetId: string): TrainingJob | undefined {
  for (const job of jobs.values()) {
    if (job.datasetId === datasetId && (job.status === 'queued' || job.status === 'running' || job.cleanupPending)) return job;
  }
  // The other copy of the app may be working on it: a read-only stand-in, so
  // every caller's "busy" check covers it. It is not in this process's map,
  // so a cancel here does not reach it (see jobRunsElsewhere).
  const held = foreignClaim(datasetKey(datasetId), jobStillActive);
  if (!held) return undefined;
  const meta = readMeta(held.holder);
  return {
    id: held.holder, datasetId, kind: meta?.kind ?? 'build', status: meta?.status === 'queued' ? 'queued' : 'running',
    total: meta?.total ?? 0, done: meta?.done ?? 0, failed: meta?.failed ?? 0, currentSampleId: meta?.currentSampleId ?? null,
    phase: meta?.phase ?? 'running elsewhere', engineQueueDepth: 0, error: null, createdAt: meta?.createdAt ?? held.claimed_at,
    startedAt: meta?.startedAt ?? null, finishedAt: null, sampleIds: [], opts: undefined, events: [], listeners: new Set(),
    controller: new AbortController(), owner: meta?.owner ?? { instance: held.instance, pid: 0 },
  };
}

/** Why this process cannot cancel job `id`: another live process runs it.
 *  null when it is ours, finished, unknown, or its owner is dead. */
export function jobRunsElsewhere(id: string): string | null {
  if (jobs.has(id)) return null;
  const meta = readMeta(id);
  if (!meta || (meta.status !== 'queued' && meta.status !== 'running')) return null;
  if (isMine(meta.owner) || !ownerAlive(meta.owner)) return null;
  return `This job is running in ${describeOwner(meta.owner)}; stop it there`;
}

/** Drop this job's dataset claim once the job no longer holds the dataset. */
function releaseIfIdle(job: TrainingJob): void {
  if (!job.datasetId || job.status === 'queued' || job.status === 'running' || job.cleanupPending) return;
  release(datasetKey(job.datasetId), job.id);
}

/** Active jobs (memory) + finished jobs (disk `_meta.json`), newest first. */
export function listJobs(datasetId?: string): TrainingJobSummary[] {
  const out: TrainingJobSummary[] = [];
  const seen = new Set<string>();

  for (const job of jobs.values()) {
    if (datasetId && job.datasetId !== datasetId) continue;
    out.push(toSummary(job));
    seen.add(job.id);
  }

  try {
    const base = jobsDir();
    if (fs.existsSync(base)) {
      for (const entry of fs.readdirSync(base, { withFileTypes: true })) {
        if (!entry.isDirectory() || seen.has(entry.name)) continue;
        const metaPath = path.join(base, entry.name, '_meta.json');
        if (!fs.existsSync(metaPath)) continue;
        try {
          const meta = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as TrainingJobSummary;
          if (datasetId && meta.datasetId !== datasetId) continue;
          out.push(meta);
        } catch { /* skip corrupted meta */ }
      }
    }
  } catch { /* jobs dir unreadable — memory list is still valid */ }

  out.sort((a, b) => b.createdAt - a.createdAt);
  return out;
}

// ── Events / SSE ─────────────────────────────────────────────────────────

function broadcast(job: TrainingJob, ev: TrainingStreamEvent): void {
  const line = `data: ${JSON.stringify(ev)}\n\n`;
  for (const res of job.listeners) {
    try { res.write(line); } catch { /* client gone; cleanup runs on close */ }
  }
}

/**
 * Append to the replay buffer and push.
 *
 * §2.9: the buffer is capped at 2000, dropping the oldest `log` events first and
 * **never** `sample`/`status`. A clean label run emits almost no logs, so the
 * cap is also kept in reach by superseding a sample's own older event — replay
 * is keyed by sampleId, so only the latest state for each row matters.
 */
/** A trainer's own console line, into the job's file under logs/<session>/training/. */
export function trainerLine(job: TrainingJob, line: string): void {
  logTraining(job.id, job.kind, `> ${line}`);
}

export function pushEvent(job: TrainingJob, ev: TrainingStreamEvent): void {
  // Every runner's log() and every end state lands here, so the per-job file
  // under logs/ covers all training kinds; trainers add raw lines via trainerLine.
  if (ev.type === 'log') logTraining(job.id, job.kind, `${ev.level.toUpperCase().padEnd(5)} | ${ev.message}`);
  else if (ev.type === 'status') {
    logTraining(job.id, job.kind, `END   | ${ev.status}${ev.error ? `: ${ev.error}` : ''}`);
    closeTrainingLog(job.id);
  }
  if (ev.type === 'sample') {
    const prior = job.events.findIndex(e => e.type === 'sample' && e.sampleId === ev.sampleId);
    if (prior >= 0) job.events.splice(prior, 1);
  }
  job.events.push(ev);
  if (job.events.length > MAX_EVENTS) {
    let victim = job.events.findIndex(e => e.type === 'log');
    if (victim < 0) victim = job.events.findIndex(e => e.type === 'progress');
    if (victim < 0) victim = job.events.findIndex(e => e.type === 'job');
    // Terminal fallback. `train-lm` is the first kind that emits a high-volume
    // metric class — one `metric:'step'` per optimizer step, ~25 000 for a
    // 500-song run — so once log/progress/job are all evicted the buffer would
    // otherwise grow without bound and attachStream() would replay every frame on
    // each SSE reconnect. Metrics still outrank logs; `sample`/`status` remain
    // untouchable.
    if (victim < 0) victim = job.events.findIndex(e => e.type === 'metric');
    if (victim >= 0) job.events.splice(victim, 1);   // never `sample`/`status`
  }
  broadcast(job, ev);
}

export function emitJob(job: TrainingJob): void {
  pushEvent(job, { type: 'job', job: toSummary(job) });
  // Keep an active job's meta current (running, startedAt, phase); finishJob
  // and cancelJob write the final one themselves.
  if (job.status === 'queued' || job.status === 'running') persistMeta(job);
}

export function emitProgress(job: TrainingJob): void {
  pushEvent(job, {
    type: 'progress',
    done: job.done,
    total: job.total,
    failed: job.failed,
    phase: job.phase,
    currentSampleId: job.currentSampleId,
    engineQueueDepth: job.engineQueueDepth,
  });
}

function emitLog(job: TrainingJob, level: 'info' | 'warn' | 'error', message: string): void {
  pushEvent(job, { type: 'log', level, message, ts: Date.now() });
}

function endStream(job: TrainingJob): void {
  for (const res of job.listeners) {
    try { res.end(); } catch { /* already closed */ }
  }
  job.listeners.clear();
}

/** SSE: the full replay buffer, then live or closed (§2.9). */
export function attachStream(job: TrainingJob, res: Response): void {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  for (const ev of job.events) {
    res.write(`data: ${JSON.stringify(ev)}\n\n`);
  }
  // The buffer already opens with a `job` frame once the job has started; only
  // synthesise one when it has not, so a replay can never clobber fresh state
  // with the stale summary recorded at job start.
  if (!job.events.some(e => e.type === 'job')) {
    res.write(`data: ${JSON.stringify({ type: 'job', job: toSummary(job) })}\n\n`);
  }

  if (job.status === 'done' || job.status === 'failed' || job.status === 'cancelled') {
    res.end();
    return;
  }
  job.listeners.add(res);
  res.on('close', () => job.listeners.delete(res));
}

/** Recover a finished joint run after its in-memory replay has been lost. */
export async function attachFinishedJointStream(jobId: string, res: Response): Promise<boolean> {
  const summary = listJobs().find(job => job.id === jobId);
  if (!summary || summary.kind !== 'yue2-joint-train' || ['queued', 'running'].includes(summary.status)) return false;
  const { listYue2AitkRuns } = await import('./yue2AitkRuns.js');
  const run = listYue2AitkRuns(summary.datasetId).find(run => run.jobId === jobId);
  if (!run || run.status === 'running') return false;
  const frames = await finishedJointFrames(run.output, summary);
  if (!frames.length) return false;
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('X-Accel-Buffering', 'no');
  for (const frame of frames) res.write(`data: ${JSON.stringify(frame)}\n\n`);
  for (const checkpoint of run.checkpoints) {
    res.write(`data: ${JSON.stringify({ type: 'metric', metric: 'milestone', ts: summary.finishedAt ?? summary.createdAt,
      step: checkpoint.step, loss: checkpoint.loss, path: checkpoint.dir })}\n\n`);
  }
  res.end(`data: ${JSON.stringify({ type: 'status', status: summary.status, ...(summary.error ? { error: summary.error } : {}) })}\n\n`);
  return true;
}

/** Only server-catalogued directories reach this reader. Segment order and
 * duplicate-step replacement match a resumed run's training clock. */
export async function finishedJointFrames(output: string, summary: TrainingJobSummary): Promise<TrainingStreamEvent[]> {
  const { parseYue2JointEvent } = await import('./yue2JointTrainRunner.js');
  const dirs = [output];
  try {
    for (const entry of (await fs.promises.readdir(path.join(output, 'segments'), { withFileTypes: true })).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isDirectory() && /^segment-\d{6}$/.test(entry.name)) dirs.push(path.join(output, 'segments', entry.name));
    }
  } catch { /* unsegmented run */ }
  const byStep = new Map<number, TrainingStreamEvent & { type: 'metric' }>();
  let budget = 64 * 1024 * 1024;
  for (const dir of dirs) {
    let text: string;
    try {
      const file = path.join(dir, 'train.jsonl');
      const stat = await fs.promises.stat(file);
      if (!stat.isFile() || stat.size > budget) return [];
      budget -= stat.size;
      text = await fs.promises.readFile(file, 'utf8');
    } catch { continue; }
    for (const line of text.split(/\r?\n/)) {
      const event = parseYue2JointEvent(line, summary.total);
      if (!event || event.step === undefined) continue;
      const { stage, step, ...metrics } = event;
      if (stage === 'joint') {
        byStep.set(step, { type: 'metric', metric: 'step', ts: summary.startedAt ?? summary.createdAt, step, ...metrics });
      } else if (stage === 'meters') {
        const raw = JSON.parse(line) as Record<string, unknown>;
        const prior = byStep.get(step);
        if (prior) for (const [source, target] of [['nar_recon', 'narRecon'], ['nar_drift', 'narDrift']] as const) {
          const value = raw[source];
          if (typeof value === 'number' && Number.isFinite(value)) prior[target] = value;
        }
      }
    }
  }
  let trainMs = 0;
  return [...byStep.values()].sort((a, b) => a.step! - b.step!).map(frame => {
    trainMs += frame.stepMs ?? 0;
    return { ...frame, trainMs };
  });
}

// ── Persistence (§7.9) ───────────────────────────────────────────────────

/** Replace a job's _meta.json through a temp file and a rename, so a write
 *  that fails part-way leaves the previous record whole, never truncated. */
function writeMetaFile(metaPath: string, summary: MetaFile): void {
  const temp = `${metaPath}.${randomUUID()}.tmp`;
  try {
    fs.writeFileSync(temp, JSON.stringify(summary, null, 2), 'utf-8');
    fs.renameSync(temp, metaPath);
  } catch (err) {
    try { fs.rmSync(temp, { force: true }); } catch { /* already gone */ }
    throw err;
  }
}

function persistMeta(job: TrainingJob): void {
  try {
    const dir = path.join(jobsDir(), job.id);
    fs.mkdirSync(dir, { recursive: true });
    writeMetaFile(path.join(dir, '_meta.json'), {
      ...toSummary(job), owner: job.owner, ...(job.cleanupPending ? { cleanupPending: true } : {}),
    });
  } catch (err: any) {
    console.warn(`[Training] Could not persist job ${job.id}: ${err.message}`);
  }
}

/** A server restart loses running jobs — rewrite their meta so the list is
 *  honest. Jobs another live process owns (the other copy of the app) are
 *  left alone; no owner is a legacy record, whose process is gone. Called
 *  once at startup, after the instance registry opens (index.ts). */
export function recoverStaleJobs(): void {
  try {
    const base = jobsDir();
    if (!fs.existsSync(base)) return;
    for (const entry of fs.readdirSync(base, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const metaPath = path.join(base, entry.name, '_meta.json');
      if (!fs.existsSync(metaPath)) continue;
      try {
        const meta = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as MetaFile;
        if (meta.status !== 'running' && meta.status !== 'queued') continue;
        if (!isMine(meta.owner) && ownerAlive(meta.owner)) continue;
        meta.status = 'failed';
        meta.error = 'Server restarted';
        meta.finishedAt = Date.now();
        writeMetaFile(metaPath, meta);
      } catch { /* skip corrupted meta */ }
    }
  } catch { /* jobs dir unreadable */ }
}

// ── Queue + cancellation ─────────────────────────────────────────────────

/**
 * Which serial chain a job belongs to.
 *
 * Until 2026-07-30 there was ONE chain for every kind, so a multi-hour DiT
 * training run blocked a label job that never touches the GPU. The original
 * rationale ("the engine has a single FIFO GPU worker") only ever applied to
 * the legacy /understand step, which has been default-off since the 2026-07-27
 * pivot — a modern label job is Essentia (CPU) plus Genius/LLM (network).
 *
 * The GPU lane is still strictly serial: preprocess and both trainers spawn
 * ace-train, which owns the whole card, and they default to stopEngine:true.
 * That is exactly why a label job with useUnderstand belongs in the GPU lane
 * too — /understand needs ace-server UP, and a trainer will have stopped it.
 */
function laneFor(job: TrainingJob): 'gpu' | 'net' {
  switch (job.kind) {
    case 'preprocess':
    case 'train-lm':
    case 'train-dit':
    case 'sa3-train':
    case 'lm-calibrate':   // drives /lm generations — engine must be up, GPU-serial
    case 'dit-calibrate':  // drives /synth + /vae — same rule
    case 'mm3-codes':      // DAV + RVQ encode, whole-card
    case 'mm3-train-lm':   // peaks at 31.7 GB of 32 — nothing else may run
    case 'yue2-preprocess':  // YuE2 VAE encode, 3.7 GB compute buffer + the VAE
    case 'yue2-nar-train':   // 19.6 GB at rank 256 with a bf16 base
    case 'yue2-tokenize':    // MERT + the tokenizer head over every source
    case 'yue2-stems':       // SuperSep through the engine, one track at a time
    case 'yue2-align':       // MMS_FA, ~5 GB per track (CPU only with --cpu)
    case 'yue2-sheet':       // SheetSage2 lead-sheet transcription, one track at a time
    case 'yue2-ar-train':    // whole songs to 12,288 tokens through a bf16 base
    case 'yue2-joint-train': // explicit AITK joint AR+NAR trainer
    case 'yue2-base-loss':   // forward-only base planner + decoder over every song
    case 'heartmula-prepare': // HeartCodec encoder pack, whole-card
    case 'heartmula-train':  // backbone LoRA through a frozen 3B base
    case 'flash-prepare':    // MERT and the token head over every song, whole-card
    case 'flash-train':      // Flash LM LoRA, 7.9 GB alone, 13.1 GB with a render beside it
    case 'flash-follow':     // score check: renders through the engine, then SheetSage2
      return 'gpu';
    case 'yue2-prepare-aitk': // native cache import; CPU-only, never stops ace-server
      return 'net';
    case 'label':
      return (job.opts as LabelOptions | undefined)?.useUnderstand === true ? 'gpu' : 'net';
    default:
      return 'net';   // enhance-genius, enhance-caption, build
  }
}

/** Runners that replace a job kind's real one. Only an isolated harness sets
 *  them (the frontend reference suite, which must never spawn a trainer);
 *  production never calls overrideTrainingRunner, so every real runner
 *  stands. A replacement runs on the same lane, after the same route checks. */
const runnerOverrides = new Map<TrainingJobKind, (j: TrainingJob) => Promise<void>>();
export function overrideTrainingRunner(kind: TrainingJobKind, run: ((j: TrainingJob) => Promise<void>) | null): void {
  if (run) runnerOverrides.set(kind, run); else runnerOverrides.delete(kind);
}

/**
 * Append to this job's lane. The two lanes run concurrently; each is serial
 * internally. Per-dataset exclusivity is unaffected — the route layer still
 * rejects a second active job for the same dataset with a 409.
 */
export function enqueue(job: TrainingJob, run: (j: TrainingJob) => Promise<void>): void {
  const swallow = () => { /* runners handle their own errors */ };
  run = runnerOverrides.get(job.kind) ?? run;
  if (laneFor(job) === 'gpu') {
    gpuTail = gpuTail.then(() => run(job)).catch(swallow);
  } else {
    netTail = netTail.then(() => run(job)).catch(swallow);
  }
}

// ── Checkpoint previews on the trainers' GPU chain ───────────────────────
// A manual preview renders on the engine, which every GPU-lane trainer stops.
// It therefore takes the same chain, and a reservation closes the gap between
// the admission check and the chain reaching it: while one is held no GPU job
// is admitted for any dataset, and it is refused while a GPU job is queued or running.
let previewReserved = false;

/** True while a GPU-lane job is queued or running, for any dataset. */
export function gpuJobActive(): boolean {
  for (const j of jobs.values()) if (laneFor(j) === 'gpu' && (j.status === 'queued' || j.status === 'running')) return true;
  return false;
}

export const gpuPreviewReserved = (): boolean => previewReserved;

/** Take the GPU for one preview; false when a GPU job is queued or running, or another preview holds it. */
export function reserveGpuForPreview(): boolean {
  if (previewReserved || gpuJobActive()) return false;
  previewReserved = true;
  return true;
}

/** Run a reserved preview at the head of the GPU chain and release the reservation when it settles. */
export function runReservedPreview<T>(fn: () => Promise<T>): Promise<T> {
  const run = gpuTail.then(fn);
  gpuTail = run.then(() => {}, () => {}).finally(() => { previewReserved = false; });
  return run;
}

/**
 * Kill a job's spawned child and everything it started.
 *
 * `child.kill()` is a plain TerminateProcess on the ace-train PID only, but
 * ace-train shells out to ffmpeg per song (P5). A cancel mid-transcode would
 * otherwise leave ffmpeg running and writing its temp WAV into `<out>/.tmp/`
 * long after the UI says "cancelled" — nothing reaps it until a later run's
 * startup purge. Same reasoning as the engine stop's `taskkill /T`.
 */
export function killJobChild(job: TrainingJob): void {
  for (const child of new Set([job.child, ...(job.children ?? [])])) {
    if (!child || child.exitCode !== null || child.signalCode !== null) continue;
    try {
      if (process.platform === 'win32' && child.pid) {
        execSync(`taskkill /PID ${child.pid} /T /F`, { stdio: 'ignore' });
      } else if (child.pid) {
        // Not detached, so there is no process group to signal — kill the leader
        // and let ffmpeg die on its broken stdio pipe.
        child.kill('SIGKILL');
      }
    } catch {
      try { child.kill(); } catch { /* already gone */ }
    }
  }
}

/**
 * Kill every live job child. Called from index.ts's shutdown() — Node exiting
 * mid-preprocess otherwise orphans a GPU-resident ace-train (~3.2 GB), which
 * then competes with the engine the relaunched server immediately starts. The
 * routine tsx-watch SIGTERM in this repo's dev loop hits exactly this.
 */
export function killActiveChildren(): void {
  for (const job of jobs.values()) {
    const pids = [...new Set([job.child, ...(job.children ?? [])])].flatMap(c => c ? [c.pid] : []);
    if (pids.length) {
      console.log(`[Training] Shutdown — killing child of job ${job.id} (pid ${pids.join(', ')})`);
      killJobChild(job);
    }
  }
}

export function cancelJob(id: string): boolean {
  const job = jobs.get(id);
  if (!job) return false;
  if (job.status === 'queued' || job.status === 'running') {
    job.status = 'cancelled';
    job.finishedAt = Date.now();
    job.controller.abort();
    // A spawned child (ace-train) ignores the AbortController entirely — kill
    // the whole tree, or a cancelled preprocess job keeps the GPU for hours and
    // leaves an ffmpeg grandchild transcoding into <out>/.tmp/.
    if (job.cancelChild) job.cancelChild(); else killJobChild(job);
    // Rows this job had queued/in flight go back to their on-disk state at once,
    // or they would render "Queued…"/"Working…" (and read-only) forever.
    clearTransientStatuses(job.datasetId, job.sampleIds);
    emitJob(job);
    pushEvent(job, { type: 'status', status: 'cancelled' });
    persistMeta(job);
    endStream(job);
    console.log(`[Training] Job ${id} cancelled`);
  }
  // Finished metadata remains on disk. A graceful trainer keeps its admission
  // reservation until the child exits and the engine restart settles.
  if (!job.cleanupPending) jobs.delete(id);
  releaseIfIdle(job);
  return true;
}

/** Cancelled trainers whose child is still exiting (busy check, routes/settings.ts). */
export function trainersExiting(): string[] {
  return [...jobs.values()].filter(j => j.cleanupPending).map(j => j.id);
}

export function isCancelled(job: TrainingJob): boolean {
  return job.status === 'cancelled' || job.controller.signal.aborted;
}

export function releaseJobCleanup(job: TrainingJob): void {
  job.cleanupPending = false;
  if (isCancelled(job)) jobs.delete(job.id);
  // The record stops saying cleanupPending before the claim goes, so the
  // other copy never sees a released claim on a job it still thinks is busy.
  if (job.status !== 'queued' && job.status !== 'running') persistMeta(job);
  releaseIfIdle(job);
}

export function finishJob(job: TrainingJob, status: TrainingJobStatus, error?: string): void {
  if (job.status === 'cancelled') return;   // a cancel already closed the stream
  job.status = status;
  job.error = error ? plainDiskError(error) : null;
  job.finishedAt = Date.now();
  job.currentSampleId = null;
  // Nothing is pending or processing once the job is over — including the rows
  // a failure never reached.
  clearTransientStatuses(job.datasetId, job.sampleIds);
  emitJob(job);
  pushEvent(job, { type: 'status', status, ...(job.error ? { error: job.error } : {}) });
  persistMeta(job);
  endStream(job);
  releaseIfIdle(job);
}

// ── Shared helpers ───────────────────────────────────────────────────────

function isEngineConnectionError(err: any): boolean {
  const msg = String(err?.message || err || '');
  return /fetch failed|ECONNREFUSED|ECONNRESET|ENOTFOUND|socket hang up|Engine is not running/i.test(msg);
}

/** Re-read one sample from disk after a sidecar/label write. */
function refreshSample(ds: TrainingDatasetRow, sample: TrainingSample): TrainingSample {
  let sizeBytes = sample.sizeBytes;
  let mtimeMs = 0;
  try {
    const st = fs.statSync(sample.audioPath);
    sizeBytes = st.size;
    mtimeMs = st.mtimeMs;
  } catch { /* file vanished mid-job — the refreshed row keeps the old size */ }

  const label = readLabel(ds.slug, sample.sampleId) ?? undefined;
  const meta = loadSidecarMetadata(sample.audioPath);
  const duration = label?.durationCache?.seconds ?? sample.duration;
  return sampleFromParts(
    ds.id,
    { relPath: sample.relPath, absPath: sample.audioPath, sizeBytes, mtimeMs },
    meta, label, duration, false,
  );
}

/**
 * Lyrics that SAY the track is instrumental, rather than being lyrics.
 *
 * Two shapes, both seen in the wild (americanfootball, 2026-08-18):
 *  - Genius's stock sentence — "This song is an instrumental" — sometimes
 *    embedded in scraped page junk ("[Original song bio:]… Read More This
 *    song is an instrumental").
 *  - Nothing but section tags, at least one of them [Instrumental].
 * Neither contains sung words, so treating them as lyrics both misses the
 * `is_instrumental` flag AND trains the model to sing the Genius boilerplate.
 */
function lyricsSayInstrumental(lyrics: string): boolean {
  const text = lyrics.trim();
  if (!text) return false;
  if (/\bthis (?:song|track) is an instrumental\b/i.test(text)) return true;
  const untagged = text
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(line => line && !/^\[[^\]]*\]$/.test(line));
  return untagged.length === 0 && /\[[^\]]*instrumental[^\]]*\]/i.test(text);
}

/**
 * Merge `incoming` into the sample's sidecar under `policy` and rewrite it.
 *
 * With `deriveInstrumental`, §4.8's rule is applied to the **winning** lyrics —
 * the merge result, not just what /understand returned. Otherwise a track whose
 * existing lyrics survive the merge would still be flagged instrumental
 * whenever the local transcription came back empty.
 */
async function mergeIntoSidecar(
  sample: TrainingSample,
  incoming: Record<string, string>,
  policy: MergePolicy,
  deriveInstrumental = false,
  forced?: Record<string, string>,
  expectedLyrics?: string,
): Promise<boolean> {
  // `existing` comes from the 3-convention detect, but the write is always
  // Option A — that is how a split-convention folder gets normalised (§6.6).
  const existing = loadSidecarMetadata(sample.audioPath);
  // The writer uses synchronous I/O through the rename. Keep the late-fill
  // check on the same snapshot used for the merge.
  if (expectedLyrics !== undefined && (existing.lyrics ?? '') !== expectedLyrics) return false;
  let merged = mergeFields(existing, incoming, policy);
  if (deriveInstrumental) {
    // Lyrics PRESENT is evidence the track is not instrumental — unless what
    // they say is "this IS an instrumental" (Genius stock sentence, or a lone
    // [Instrumental] tag), which is evidence of exactly the opposite. Lyrics
    // ABSENT is not evidence of anything — a failed Genius lookup must not
    // brand a vocal track instrumental. Truly instrumental tracks are marked
    // by this rule, the user, or an is_instrumental already in their sidecar.
    // Direct set, NOT policy-mediated: the flag is derived from the winning
    // lyrics, and it must track them whatever the merge policy decided —
    // under `overwrite_caption` an is_instrumental left behind by an earlier
    // run is "occupied" and a policy-mediated write silently loses.
    const winning = (merged.lyrics ?? '').trim();
    if (winning) {
      if (lyricsSayInstrumental(winning)) {
        // The boilerplate is not lyrics — normalise to the canonical tag so
        // the model is never trained to sing "This song is an instrumental".
        merged = { ...merged, is_instrumental: 'true', lyrics: '[Instrumental]' };
      } else {
        merged = { ...merged, is_instrumental: 'false' };
      }
    }
  }
  // `forced` bypasses the merge policy — for values whose precedence was
  // already decided elsewhere: fields the user DECLARED (dataset language)
  // and the arbitrated genre (arbitrateSidecarGenre consumed the existing
  // value as input, so the occupancy check has nothing left to protect).
  if (forced) merged = { ...merged, ...forced };
  await writeSidecar(sample.sidecarPath, merged);
  return true;
}

/** Fill lyrics after the caption commit, while its lyrics field still matches. */
async function fillLocalLyrics(
  job: TrainingJob,
  ds: TrainingDatasetRow,
  sample: TrainingSample,
  policy: MergePolicy,
  atCommit: string,
): Promise<void> {
  try {
    const lyrics = await whenLocalLyricsSettled(sample.audioPath);
    if (isCancelled(job)) return;
    if (!lyrics) {
      emitLog(job, 'warn', sample.filename + ': local lyrics: Music Flamingo returned nothing');
      return;
    }
    if (!await mergeIntoSidecar(sample, { lyrics }, policy, true, undefined, atCommit)) {
      emitLog(job, 'info', sample.filename + ': sidecar lyrics changed since commit');
      return;
    }
    patchLabel(ds.slug, sample.sampleId, {
      relPath: sample.relPath,
      sources: { lyrics: 'flamingo' },
      lyricsError: null,
    });
    const fresh = refreshSample(ds, sample);
    pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: fresh.labelStatus, sample: fresh });
    emitLog(job, 'info', sample.filename + ': lyrics transcribed locally (Music Flamingo)');
  } catch (err: any) {
    if (!isCancelled(job)) {
      emitLog(job, 'warn', sample.filename + ': local lyrics failed: ' + (err?.message || err));
    }
  }
}

function refreshCounters(ds: TrainingDatasetRow, samples: TrainingSample[], status?: string): void {
  const labeled = samples.filter(s => !!s.caption.trim()).length;
  const excluded = samples.filter(s => s.excluded).length;
  // Always leave 'labeling' behind when a job ends — otherwise a partially
  // labeled dataset would sit in the running state forever. A dataset that has
  // already been built stays 'built': the route's syncCounters guards on that
  // status and could never restore it once we dropped it.
  const alreadyBuilt = !!ds.builtAt && !!ds.datasetJsonPath;
  const next = status ?? (alreadyBuilt ? 'built' : (labeled > 0 ? 'labeled' : 'draft'));
  try {
    updateCounters(ds.id, {
      sampleCount: samples.length,
      labeledCount: labeled,
      excludedCount: excluded,
      status: next,
    });
  } catch (err: any) {
    console.warn(`[Training] Counter update failed for ${ds.id}: ${err.message}`);
  }
}

/** Resolve the job's target samples, in scan order. */
async function loadTargets(
  job: TrainingJob,
  ds: TrainingDatasetRow,
): Promise<{ all: TrainingSample[]; targets: TrainingSample[] }> {
  const all = await buildSamples(ds, { withDuration: false });
  const wanted = new Set(job.sampleIds);
  const targets = all.filter(s => wanted.has(s.sampleId));
  return { all, targets };
}

// 'pending'/'processing' are live-job state and stay in memory (§2.0); only the
// durable outcome ('labeled'/'error') is written to the label record.
function markPending(job: TrainingJob, ds: TrainingDatasetRow, targets: TrainingSample[]): void {
  for (const s of targets) {
    setTransientStatus(job.datasetId, s.sampleId, 'pending');
    patchLabel(ds.slug, s.sampleId, { relPath: s.relPath, error: null });
    pushEvent(job, { type: 'sample', sampleId: s.sampleId, status: 'pending' });
  }
}

function markProcessing(job: TrainingJob, ds: TrainingDatasetRow, sample: TrainingSample): void {
  setTransientStatus(job.datasetId, sample.sampleId, 'processing');
  patchLabel(ds.slug, sample.sampleId, { relPath: sample.relPath, error: null });
  pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: 'processing' });
}

function markError(job: TrainingJob, ds: TrainingDatasetRow, sample: TrainingSample, message: string): void {
  clearTransientStatus(job.datasetId, sample.sampleId);
  patchLabel(ds.slug, sample.sampleId, { relPath: sample.relPath, labelStatus: 'error', error: message });
  job.failed++;
  pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: 'error', error: message });
  emitLog(job, 'error', `${sample.filename}: ${message}`);
}

function markLabeled(
  job: TrainingJob, ds: TrainingDatasetRow, sample: TrainingSample,
  sources: Record<string, FieldSource>,
  lyricsError: string | null = null,
): void {
  clearTransientStatus(job.datasetId, sample.sampleId);
  patchLabel(ds.slug, sample.sampleId, {
    relPath: sample.relPath,
    labelStatus: 'labeled',
    error: null,
    labeledAt: new Date().toISOString(),
    sources,
    lyricsError,
  });
  const fresh = refreshSample(ds, sample);
  pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: fresh.labelStatus, sample: fresh });
}

// ── Label job (§4.7) ─────────────────────────────────────────────────────

/** Keep the progress file paired with the engine's stage, even when a batch runs ahead. */
function mossProgress(job: TrainingJob, targets: TrainingSample[]): MossProgress {
  return (phase, audioPath) => {
    if (isCancelled(job)) return;
    job.phase = phase;
    const sample = targets.find(sample => sample.audioPath === audioPath);
    if (sample) job.currentSampleId = sample.sampleId;
    emitProgress(job);
  };
}

/** audio path -> genreHint(the file's own genre tag), for the local captioners. */
async function tagGenreHints(samples: TrainingSample[]): Promise<Map<string, string>> {
  const out = new Map<string, string>();
  await Promise.all(samples.map(async s => {
    try {
      const hint = genreHint((await audioMeta.read(s.audioPath)).genre);
      if (hint) out.set(s.audioPath, hint);
    } catch { /* no tags: no hint */ }
  }));
  return out;
}

/** Does this label job have a per-sample cloud/GPU lane after the CPU pass? */
function hasCloudLane(opts: LabelOptions): boolean {
  return opts.useUnderstand === true || opts.useGenius === true || opts.useCaption === true
    || opts.localLyrics === true;
}

/** Lead sheets from the key pass as they land: a file's promise settles when
 *  its score is in, or when the pass is over without one. */
interface SheetFeed {
  scores: Map<string, string>;
  ready(audioPath: string): Promise<void>;
  /** beat_this may load: at once, or after the whole key pass on a small card. */
  beatTurn: Promise<unknown>;
  /** The captioner is waiting for its turn, so Pass A is what the card shows. */
  captionerWaits: boolean;
}

// Peaks measured on an RTX 5090 over 3 to 11 minute songs: SheetSage2 5.0 to 7.9 GB (base and
// Refined), beat_this under 1 GB. The captioners' grow with the song: captionerPeakMB.
const SHEET_PEAK_MB = 8192;
const BEAT_PEAK_MB = 1024;
const LABEL_VRAM_HEADROOM_MB = 1024;

/** Which of a label job's GPU models wait for the ones before them (SheetSage2, beat_this, then the
 *  captioner). A peak of 0 is a model this job does not run; unknown free VRAM (null) is too little. */
export function labelGpuPlan(
  freeMB: number | null, peaks: { sheet: number; beat: number; caption: number },
): { beatWaits: boolean; captionerWaits: boolean } {
  const fits = (...parts: number[]) => parts.filter(Boolean).length < 2
    || (freeMB !== null && parts.reduce((sum, mb) => sum + mb, LABEL_VRAM_HEADROOM_MB) <= freeMB);
  return {
    beatWaits: !fits(peaks.sheet, peaks.beat),
    captionerWaits: peaks.caption > 0 && !fits(peaks.sheet, peaks.beat, peaks.caption),
  };
}

/** Read free VRAM before any model loads and decide what runs side by side. */
async function planLabelGpu(
  job: TrainingJob, targets: TrainingSample[], opts: LabelOptions, captioner: LocalCaptioner | null,
): Promise<{ beatWaits: boolean; captionerWaits: boolean }> {
  const analyze = opts.useEssentia !== false;
  const captioners = [...new Set([captioner, opts.localLyrics === true ? 'flamingo' as const : null])].filter(m => m !== null);
  const lengths = captioners.length
    ? await Promise.all(targets.map(async t => t.duration || await audioMeta.readDuration(t.audioPath))) : [];
  const longest = lengths.includes(0) ? 0 : Math.max(0, ...lengths);
  const peaks = {
    sheet: analyze && opts.keySource !== 'essentia' && !missingYue2SheetModels().length
      && targets.some(t => !readAbcSidecar(t.audioPath)) ? SHEET_PEAK_MB : 0,
    beat: analyze && opts.tempoSource !== 'essentia' && beatThisAvailable() ? BEAT_PEAK_MB : 0,
    caption: Math.max(0, ...captioners.map(m => captionerPeakMB(m, longest))),
  };
  if (Object.values(peaks).filter(Boolean).length < 2) return { beatWaits: false, captionerWaits: false };
  const freeMB = await selectedGpuFreeMB();
  const plan = labelGpuPlan(freeMB, peaks);
  const gb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`;
  const need = gb(peaks.sheet + peaks.beat + peaks.caption + LABEL_VRAM_HEADROOM_MB);
  if (!plan.beatWaits && !plan.captionerWaits) {
    emitLog(job, 'info', `The labelling models run side by side (${gb(freeMB!)} of VRAM free, ${need} needed).`);
    return plan;
  }
  const first = [peaks.sheet && 'SheetSage2', peaks.beat && 'beat_this'].filter(Boolean);
  const order = [...(plan.beatWaits ? first : [first.join(' with ')]), ...captioners.map(m => LOCAL_CAPTIONER_NAMES[m])].join(', then ');
  emitLog(job, 'info', `${freeMB === null ? 'Free VRAM could not be read' : `Running every model at once needs ${need} of VRAM and ${gb(freeMB)} is free`}, so they take turns: ${order}.`);
  return plan;
}

interface PassAResult {
  duration: number;
  tags: { artist: string; title: string; album: string };
  tagGenre: string;
  bpm: number | null;
  bpmSource: FieldSource;
  key: string;
  keySource: FieldSource;
}

async function runPassA(
  job: TrainingJob,
  ds: TrainingDatasetRow,
  sample: TrainingSample,
  opts: LabelOptions,
  policy: MergePolicy,
  results: Map<string, PassAResult>,
  sheets: SheetFeed,
): Promise<void> {
  // When a cloud lane runs concurrently it owns job.phase/currentSampleId
  // (that progress is what the user watches); the CPU lane reports per-sample only.
  if (!hasCloudLane(opts) || sheets.captionerWaits) {
    job.currentSampleId = sample.sampleId;
    job.phase = 'essentia';
  }
  markProcessing(job, ds, sample);

  const meta = await audioMeta.read(sample.audioPath);

  // beat_this tempo and SheetSage2 key are the defaults (HOTSTEP-730: they beat
  // Essentia on 24 reference tracks); Essentia, then the file tags, fill in
  // whatever they cannot answer.
  const analyze = opts.useEssentia !== false;
  if (analyze && opts.tempoSource !== 'essentia') await sheets.beatTurn;
  if (isCancelled(job)) return;
  const beatBpm = analyze && opts.tempoSource !== 'essentia'
    ? await analyzeTempoWithBeatThis(sample.audioPath, job.controller.signal) : null;
  const useSheet = analyze && opts.keySource !== 'essentia';
  // The key pass runs beside this one; wait only for this file's lead sheet.
  if (useSheet) await sheets.ready(sample.audioPath);
  if (isCancelled(job)) return;
  const sheetKey = useSheet ? abcKeyString(sheets.scores.get(sample.audioPath) || readAbcSidecar(sample.audioPath)) : '';
  if (useSheet && beatBpm !== null) {
    // The saved lead sheet carries the measured tempo, for covers and the rest.
    const saved = readAbcSidecar(sample.audioPath);
    const retimed = saved && withAbcTempo(saved, beatBpm);
    // A score this job just transcribed has nothing worth a backup.
    if (retimed && retimed !== saved) writeAbcSidecar(sample.audioPath, retimed, { keepBackups: !sheets.scores.has(sample.audioPath) });
  }

  // Essentia only answers what those two left open: its CPU pass is the
  // slowest step on a big dataset. It is deterministic, so a result cached for
  // this exact file (size+mtime unchanged) is reused instead of re-run.
  const cached = readLabel(ds.slug, sample.sampleId);
  const cacheFresh = (() => {
    if (!cached?.durationCache) return false;
    if (JSON.stringify(cached.essentiaTempo ?? null) !== JSON.stringify(opts.essentiaTempo ?? null)) return false;
    try {
      const st = fs.statSync(sample.audioPath);
      return cached.durationCache.sizeBytes === st.size && cached.durationCache.mtimeMs === st.mtimeMs;
    } catch {
      return false;
    }
  })();
  const essentia = analyze && essentiaAvailable() && (beatBpm === null || !sheetKey)
    ? (cacheFresh && cached?.essentia
        ? cached.essentia
        : await analyzeWithEssentia(sample.audioPath, job.controller.signal, opts.essentiaTempo))
    : null;

  const essentiaKey = essentia ? essentiaKeyString(essentia.key, essentia.scale) : '';
  const essentiaBpm = reconcileEssentiaBpm(essentia?.bpm ?? null, meta.bpm);
  const bpmFromTag = essentiaBpm !== null && essentiaBpm === meta.bpm && essentiaBpm !== essentia?.bpm;
  const result: PassAResult = {
    duration: meta.duration,
    tags: { artist: meta.artist, title: meta.title, album: meta.album },
    tagGenre: meta.genre,
    bpm: beatBpm !== null ? Math.round(beatBpm) : essentiaBpm ?? meta.bpm,
    bpmSource: beatBpm !== null ? 'beat_this' : essentiaBpm !== null && !bpmFromTag ? 'essentia' : 'tags',
    key: sheetKey || essentiaKey,
    keySource: sheetKey ? 'sheetsage' : 'essentia',
  };
  results.set(sample.sampleId, result);

  let sizeBytes = sample.sizeBytes;
  let mtimeMs = 0;
  try {
    const st = fs.statSync(sample.audioPath);
    sizeBytes = st.size;
    mtimeMs = st.mtimeMs;
  } catch { /* stat failure just costs us the duration cache */ }

  patchLabel(ds.slug, sample.sampleId, {
    relPath: sample.relPath,
    tags: result.tags,
    // A skipped Essentia run keeps its cached result for a later re-label.
    ...(essentia ? { essentia, essentiaTempo: opts.essentiaTempo ?? null } : {}),
    durationCache: meta.duration > 0 ? { seconds: meta.duration, sizeBytes, mtimeMs } : null,
  });

  // Interim sidecar write — a cancelled job still leaves usable BPM/key data.
  const incoming: Record<string, string> = {};
  const sources: Record<string, FieldSource> = {};
  if (result.bpm !== null) { incoming.bpm = String(result.bpm); sources.bpm = result.bpmSource; }
  if (result.key) { incoming.key = result.key; sources.key = result.keySource; }
  if (meta.genre) { incoming.genre = meta.genre; sources.genre = 'tags'; }
  if (ds.defaultLanguage) { sources.language = 'user'; }
  if (meta.duration > 0) incoming.duration = meta.duration.toFixed(2);

  try {
    if (Object.keys(incoming).length > 0 || ds.defaultLanguage) {
      await mergeIntoSidecar(sample, incoming, policy, false,
        ds.defaultLanguage ? { language: ds.defaultLanguage } : undefined);
    }
  } catch (err: any) {
    markError(job, ds, sample, `Could not write sidecar: ${err.message}`);
    return;
  }

  // With no cloud lane this file is finished; otherwise keep it queued.
  if (!hasCloudLane(opts)) {
    markLabeled(job, ds, sample, sources);
    job.done++;
  } else {
    patchLabel(ds.slug, sample.sampleId, { sources });
    // The cloud lane still owes this file — hand it back to the queue rather
    // than leaving every row showing "Working…" (and read-only) until then.
    setTransientStatus(job.datasetId, sample.sampleId, 'pending');
    const fresh = refreshSample(ds, sample);
    pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: 'pending', sample: fresh });
  }
  emitProgress(job);
}

function understandParams(opts: LabelOptions): Partial<AceRequest> {
  const u = opts.understand || {};
  const params: Partial<AceRequest> = {};
  if (u.lmModel) params.lm_model = u.lmModel;
  if (u.synthModel) params.synth_model = u.synthModel;
  if (typeof u.lmTemperature === 'number') params.lm_temperature = u.lmTemperature;
  if (typeof u.lmTopP === 'number') params.lm_top_p = u.lmTopP;
  if (typeof u.lmTopK === 'number') params.lm_top_k = u.lmTopK;
  if (typeof u.seed === 'number') params.seed = u.seed;
  return params;
}

async function runLabelJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }

  const opts = (job.opts || {}) as LabelOptions;
  const policy: MergePolicy = opts.mergePolicy || 'fill_missing';

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'essentia';
  emitJob(job);

  try {
    const { targets } = await loadTargets(job, ds);
    job.total = targets.length;
    markPending(job, ds, targets);
    pushLog(`[Training] Label job ${job.id} started — ${job.total} files`);
    emitLog(job, 'info', `Labeling ${job.total} file(s)`);
    emitProgress(job);

    const captionProvider = opts.caption?.provider || config.lireek.defaultProvider;
    const localModel = opts.useCaption === true && isLocalCaptioner(captionProvider) ? captionProvider : null;
    // Everything below overlaps when the card has room for it. When it does not,
    // the captioner (and on a small card beat_this too) waits for the models
    // ahead of it: together they spill into shared memory and crawl.
    const plan = await planLabelGpu(job, targets, opts, localModel);
    if (isCancelled(job)) return;

    // ── Key pass: SheetSage2 lead sheets for files that have none (GPU, one run) ──
    // Runs beside everything below; Pass A waits only for its own file's score.
    const sheets: SheetFeed = {
      scores: new Map(), ready: () => Promise.resolve(), beatTurn: Promise.resolve(), captionerWaits: plan.captionerWaits,
    };
    const sheetLane = (async () => {
      if (opts.useEssentia === false || opts.keySource === 'essentia') return;
      const release = new Map<string, () => void>();
      const ready = new Map<string, Promise<void>>();
      for (const t of targets) {
        // A file that already has a lead sheet is not transcribed again.
        if (readAbcSidecar(t.audioPath)) continue;
        ready.set(t.audioPath, new Promise<void>(r => release.set(t.audioPath, r)));
      }
      sheets.ready = (audioPath) => ready.get(audioPath) ?? Promise.resolve();
      try {
        const { transcribeLabelSheets } = await import('./yue2ArTrainRunner.js');
        await transcribeLabelSheets(job, targets.map(t => t.audioPath), (audioPath, abc) => {
          sheets.scores.set(audioPath, abc);
          release.get(audioPath)?.();
          if (sheets.captionerWaits) {
            job.phase = 'essentia';
            job.currentSampleId = targets.find(t => t.audioPath === audioPath)?.sampleId ?? null;
            emitProgress(job);
          }
        });
      } catch (err: any) {
        emitLog(job, 'warn', `SheetSage2 key pass failed: ${err?.message || err}; using Essentia's key.`);
      } finally {
        for (const r of release.values()) r();
      }
    })();
    if (plan.beatWaits) sheets.beatTurn = sheetLane;

    // ── Pass A: tags + beat_this/Essentia + key  ──
    // ── Pass B: Genius + LLM caption (network) ──
    // The two lanes run CONCURRENTLY — Essentia/ffmpeg never touch the network,
    // so Genius/caption start on file 1 as soon as its Pass A is done instead of
    // after the whole folder is analyzed. Per-sample ordering is preserved (B
    // awaits A per file), which keeps the §4.8 merge precedence and makes the
    // two lanes' sidecar writes race-free.
    // Both lanes are now worker pools sized from rateLimit.ts rather than the
    // old fixed 2-and-1.
    const passA = new Map<string, PassAResult>();
    const passAResolvers = new Map<string, () => void>();
    const passADone = new Map<string, Promise<void>>();
    for (const t of targets) {
      passADone.set(t.sampleId, new Promise<void>(r => passAResolvers.set(t.sampleId, r)));
    }
    let cursor = 0;
    let analysed = 0;
    const worker = async () => {
      for (;;) {
        if (isCancelled(job)) return;
        const index = cursor++;
        if (index >= targets.length) return;
        const sample = targets[index];
        try {
          await runPassA(job, ds, sample, opts, policy, passA, sheets);
        } catch (err: any) {
          if (!isCancelled(job)) {
            markError(job, ds, sample, err?.message || 'Analysis failed');
            emitProgress(job);
          }
        } finally {
          passAResolvers.get(sample.sampleId)?.();
          analysed++;
          if (sheets.captionerWaits && !isCancelled(job)) {
            emitLog(job, 'info', `Tempo and key: ${analysed} of ${targets.length} track(s) done.`);
          }
        }
      }
    };
    const passAPool = Math.max(1, essentiaLimiter.spec.concurrency);
    const passALane = Promise.all(
      Array.from({ length: passAPool }, () => worker()),
    ).then(() => {
      // Release anything the workers never reached (cancellation) so the
      // understand lane observes cancellation instead of awaiting forever.
      for (const release of passAResolvers.values()) release();
    });
    // The captioner's turn. Neither lane rejects, and a cancel kills their
    // processes, so this always settles.
    const captionerTurn: Promise<unknown> = plan.captionerWaits
      ? Promise.all([sheetLane, passALane]).then(() => { sheets.captionerWaits = false; }) : Promise.resolve();

    // The cloud lane runs any of three per-sample steps in sequence:
    //   understand (LEGACY, default off — 2026-07-27 pivot: its captions/lyrics
    //   are poor; audio_codes extraction moves to the preprocess phase)
    //   → Genius lyrics → LLM caption+genre (audio-grounded on gemini).
    // All results accumulate into ONE sidecar write per sample.
    const cloudLane = hasCloudLane(opts);
    // Whether the caption step consumes the lyrics at all (#438): the cloud
    // prompt quotes them, and so does the YuE2 chat rewrite when the caller
    // named a chat provider for it. The local captioner never sees them — its
    // facts are bpm/key/genre — so with a local captioner the commit must not
    // wait for the lyrics batch.
    const yue2Provider = opts.caption?.yue2Provider;
    const yue2ViaChat = opts.caption?.wantYue2 !== false
      && !!yue2Provider && !isLocalCaptioner(yue2Provider);
    const canDeferLyrics = localModel !== null && !yue2ViaChat;
    const deferredFills: Promise<void>[] = [];
    // Genius needs only the file tags, so every lookup starts now (paced by its
    // limiter) instead of queueing behind each file's analysis and caption.
    const geniusHits = new Map<string, ReturnType<typeof enhanceGenius>>();
    if (opts.useGenius === true) {
      for (const t of targets) {
        const hit = (async () => {
          const m = await audioMeta.read(t.audioPath);
          const tagged: TrainingSample = { ...t, tagArtist: m.artist || t.tagArtist, tagTitle: m.title || t.tagTitle, tagAlbum: m.album || t.tagAlbum };
          return geniusLimiter.run(() => isCancelled(job) ? Promise.resolve(null) : enhanceGenius(tagged, ds, { sanitizeHeaders: true }));
        })();
        hit.catch(() => { /* surfaced when Pass B awaits it */ });
        geniusHits.set(t.sampleId, hit);
      }
    }
    const passBLane = (async () => {
      if (!cloudLane) return;
      let engineFailures = 0;
      // When the models take turns, the first track that needs local lyrics
      // starts their batch, once it is the captioner's turn.
      let startLyrics = (): Promise<void> => Promise.resolve();

      // Sample-level pool. Each worker drives ONE sample through the whole
      // Genius -> caption chain (the caption prompt embeds the freshest lyrics,
      // so those two stay ordered per sample); the per-service limiters cap how
      // many of each call are actually in flight across all workers.
      //
      // useUnderstand pins the pool to 1: that path talks to the engine's single
      // FIFO GPU worker and keeps a consecutive-failure counter that only means
      // anything when nothing else is racing it.
      const passBPool = opts.useUnderstand === true
        ? 1
        : Math.max(1, geniusLimiter.spec.concurrency, captionLimiter.spec.concurrency);
      let passBCursor = 0;

      const passBWorker = async (): Promise<void> => {
       for (;;) {
        if (isCancelled(job)) return;
        const passBIndex = passBCursor++;
        if (passBIndex >= targets.length) return;
        const sample = targets[passBIndex];
        await passADone.get(sample.sampleId);
        if (isCancelled(job)) return;
        job.currentSampleId = sample.sampleId;
        markProcessing(job, ds, sample);
        emitProgress(job);

        const a = passA.get(sample.sampleId);
        // `targets` was snapshotted BEFORE Pass A read the file tags — on a
        // fresh dataset sample.tagArtist/tagTitle are empty, which sent Genius
        // hunting with mangled filename guesses. Use Pass A's fresh tags.
        const enriched: TrainingSample = a ? {
          ...sample,
          tagArtist: a.tags.artist || sample.tagArtist,
          tagTitle: a.tags.title || sample.tagTitle,
          tagAlbum: a.tags.album || sample.tagAlbum,
        } : sample;
        const incoming: Record<string, string> = {};
        const sources: Record<string, FieldSource> = {};
        const failures: string[] = [];
        // Persisted onto the label record below — see SampleLabelRecord.lyricsError.
        let lyricsError: string | null = null;
        // #438: set when the lyrics batch has not settled this track yet — the
        // caption commits without lyrics and a late fill lands them afterwards.
        let deferLocalLyrics = false;
        let deferredLyricsAtCommit = '';

        // Local results first — the analysis pass wins bpm/key (§4.8), tags win genre.
        if (a?.bpm != null) { incoming.bpm = String(a.bpm); sources.bpm = a.bpmSource; }
        if (a?.key) { incoming.key = a.key; sources.key = a.keySource; }
        if (a?.tagGenre) { incoming.genre = a.tagGenre; sources.genre = 'tags'; }
        if (ds.defaultLanguage) sources.language = 'user';
        if (a && a.duration > 0) incoming.duration = a.duration.toFixed(2);

        try {
          // ── Step 1 (legacy): /understand ──
          if (opts.useUnderstand === true) {
            job.phase = 'understand';
            emitProgress(job);
            try {
              const result = await runUnderstand(sample.audioPath, understandParams(opts), {
                signal: job.controller.signal,
                onQueue: (depth) => { job.engineQueueDepth = depth; emitProgress(job); },
                onPhase: (p) => { job.phase = p; emitProgress(job); },
              });
              engineFailures = 0;
              if (!incoming.bpm && result.bpm != null) { incoming.bpm = String(Math.trunc(result.bpm)); sources.bpm = 'understand'; }
              if (!incoming.key && result.keyscale) { incoming.key = result.keyscale; sources.key = 'understand'; }
              if (result.caption) { incoming.caption = result.caption; sources.caption = 'understand'; }
              if (result.lyrics) { incoming.lyrics = normaliseLyricTags(result.lyrics); sources.lyrics = 'understand'; }
              if (result.timesignature) { incoming.signature = result.timesignature; sources.signature = 'understand'; }
              if (!ds.defaultLanguage && result.vocalLanguage) { incoming.language = result.vocalLanguage; sources.language = 'understand'; }
              // audio_codes NEVER enters the sidecar — it goes here (D7).
              patchLabel(ds.slug, sample.sampleId, {
                relPath: sample.relPath,
                audioCodes: result.audioCodes,
                audioCodesModel: opts.understand?.lmModel || null,
                understand: {
                  caption: result.caption,
                  lyrics: result.lyrics,
                  bpm: result.bpm,
                  keyscale: result.keyscale,
                  timesignature: result.timesignature,
                  vocalLanguage: result.vocalLanguage,
                  duration: result.duration,
                  seed: result.seed,
                },
              });
            } catch (err: any) {
              if (err instanceof AbortError || isCancelled(job)) return;
              failures.push(`understand: ${err?.message || 'failed'}`);
              emitLog(job, 'warn', `${sample.filename}: understand failed — ${err?.message || err}`);
              if (isEngineConnectionError(err)) {
                engineFailures++;
                if (engineFailures >= ENGINE_FAILURE_LIMIT) {
                  // Stop the CPU lane too — the job is over.
                  job.controller.abort();
                  finishJob(job, 'failed', 'Engine became unreachable');
                  return;
                }
              } else {
                engineFailures = 0;
              }
            }
          }

          // ── Step 2: Genius lyrics ──
          if (opts.useGenius === true) {
            job.phase = 'genius';
            emitProgress(job);
            try {
              // Started at job start (geniusHits); the limiter paces call starts.
              const hit = await geniusHits.get(sample.sampleId)!;
              if (hit) {
                incoming.lyrics = hit.lyrics;
                sources.lyrics = hit.source;
                lyricsError = null;
              } else {
                const { artist, title } = resolveArtistTitle(enriched, ds, {});
                lyricsError = `no Genius match ("${artist} — ${title}")`;
                failures.push(lyricsError);
                emitLog(job, 'warn', `${sample.filename}: ${lyricsError}`);
              }
            } catch (err: any) {
              if (err instanceof AbortError || isCancelled(job)) return;
              lyricsError = err instanceof GeniusNoArtistError
                ? `genius skipped: ${err.message}`
                : `genius: ${err?.message || 'failed'}`;
              failures.push(lyricsError);
              emitLog(job, 'warn', `${sample.filename}: Genius failed — ${err?.message || err}`);
            }
          }

          // ── Step 2b: local lyrics where Genius left none (Music Flamingo) ──
          // Per track, from a batch started at job start, so lyrics land as the
          // job goes rather than after the whole dataset. Lyrics already in the
          // sidecar (an earlier run, the user) and instrumental tracks are left
          // alone. Before the caption step on purpose: the cloud caption prompt
          // quotes the lyrics.
          //
          // With a local captioner that ordering is what stalls the job (#438):
          // the Flamingo lyrics batch queues BEHIND the whole caption batch on
          // the one serialised GPU queue, and the Pass-B pool is a single
          // worker — awaiting the batch here blocks the worker on track 1 and
          // NOTHING commits (done stays 0) while the encoder churns. When the
          // caption never sees the lyrics, take them only if the batch has
          // already settled this track; otherwise commit the caption now and
          // fill the lyrics in once the batch reaches it.
          if (opts.localLyrics === true) {
            const meta = loadSidecarMetadata(sample.audioPath);
            // An overwrite policy re-transcribes lyrics already in the sidecar
            // (how a dataset labelled from Genius moves to local lyrics).
            const overwrite = policy === 'overwrite_lyrics' || policy === 'overwrite_all';
            const has = !!incoming.lyrics || (!overwrite && !!(meta.lyrics ?? '').trim())
              || meta.is_instrumental === 'true';
            if (has) {
              dropLocalLyrics(sample.audioPath);
            } else {
              // The ordered single-track run — what a caption that quotes the
              // lyrics must use, and the fallback when no batch covers the track.
              const takeOrdered = async (): Promise<void> => {
                await startLyrics();
                job.phase = 'lyrics';
                emitProgress(job);
                try {
                  const lyrics = await takeLocalLyrics(sample.audioPath, {
                    signal: job.controller.signal,
                    log: (level, message) => emitLog(job, level, `${sample.filename}: ${message}`),
                  });
                  if (lyrics) {
                    incoming.lyrics = lyrics;
                    sources.lyrics = 'flamingo';
                    lyricsError = null;
                    emitLog(job, 'info', `${sample.filename}: lyrics transcribed locally (Music Flamingo)`);
                  } else {
                    failures.push('local lyrics: Music Flamingo returned nothing');
                  }
                } catch (err: any) {
                  if (err instanceof AbortError || isCancelled(job)) return;
                  failures.push(`local lyrics: ${err?.message || 'failed'}`);
                  emitLog(job, 'warn', `${sample.filename}: local lyrics failed — ${err?.message || err}`);
                }
              };
              if (!canDeferLyrics) {
                await takeOrdered();
              } else {
                const settled = takeSettledLocalLyrics(sample.audioPath);
                if (settled === LYRICS_NOT_READY) {
                  // Baseline for the edit-safety check: the lyrics field as it
                  // stands NOW, before the commit write — anything that differs
                  // at fill time was changed by the user, not by this job.
                  deferLocalLyrics = true;
                  deferredLyricsAtCommit = meta.lyrics ?? '';
                } else if (settled !== undefined) {
                  incoming.lyrics = settled;
                  sources.lyrics = 'flamingo';
                  lyricsError = null;
                  emitLog(job, 'info', `${sample.filename}: lyrics transcribed locally (Music Flamingo)`);
                } else {
                  await takeOrdered();
                }
              }
            }
          }

          // ── Step 3: LLM caption + genre (hears the audio on gemini) ──
          // Genre is arbitrated, not merged: Pass A seeds the file's rip tag
          // into the sidecar before this step runs, so under every policy but
          // overwrite_all the field is "occupied" and a policy-mediated write
          // from the provider silently loses. The arbitrated winner goes in
          // via `forced` — arbitration already weighed the existing value.
          let arbitratedGenre: string | undefined;
          if (opts.useCaption === true) {
            job.phase = isLocalCaptioner(opts.caption?.provider || config.lireek.defaultProvider) ? 'caption-loading' : 'llm';
            emitProgress(job);
            try {
              // Feed the freshest local results into the caption step, not just
              // the job-start snapshot. On a FIRST labeling run the snapshot has
              // no bpm/key — Pass A computes them DURING this job — so building
              // facts from `enriched` alone emitted MM3 Basic Attributes lines
              // with no `bpm is N. key is K` clause on every fresh dataset
              // (measured: 0/24 across americanfootball + chasestatus, while
              // the identical pipeline emits them once the sidecar is warm).
              // `incoming` already holds Pass A's essentia-first precedence.
              const promptSample: TrainingSample = {
                ...enriched,
                ...(incoming.lyrics ? { lyrics: incoming.lyrics } : {}),
                ...(incoming.bpm ? { bpm: Number(incoming.bpm) } : {}),
                ...(incoming.key ? { key: incoming.key } : {}),
                ...(incoming.signature ? { signature: incoming.signature } : {}),
              };
              const fields = await captionLimiter.run(() => enhanceCaption(promptSample, ds, {
                provider: opts.caption?.provider || config.lireek.defaultProvider,
                onProgress: mossProgress(job, targets),
                // Emit the MM3 Structured Caption alongside the AS1.5 block —
                // MOSS does it as a second decode, Gemini as a second audio
                // call. It is what `ace-train mm3-condition` reads.
                wantMm3: true,
                wantYue2: opts.caption?.wantYue2 !== false,
                yue2Provider: opts.caption?.yue2Provider,
                yue2Model: opts.caption?.yue2Model,
                model: opts.caption?.model,
                includeLyricsExcerpt: true,
                temperature: 0.45,
                signal: job.controller.signal,
                log: (level, message) => emitLog(job, level, `${sample.filename}: ${message}`),
              }));
              if (fields.caption) { incoming.caption = fields.caption; sources.caption = 'llm'; }
              else failures.push('LLM returned no caption');
              // Never fight an explicit user edit — provenance says who wrote it.
              if (readLabel(ds.slug, sample.sampleId)?.sources?.genre !== 'user') {
                const existingGenre = (loadSidecarMetadata(sample.audioPath).genre ?? '').trim();
                const genre = arbitrateSidecarGenre({
                  providerGenre: fields.genre, providerCaption: fields.caption, existing: existingGenre,
                });
                if (genre && genre !== existingGenre) { arbitratedGenre = genre; sources.genre = 'llm'; }
              }
              if (!incoming.bpm && fields.bpm) { incoming.bpm = fields.bpm; sources.bpm = 'llm'; }
              if (!incoming.key && fields.key) { incoming.key = fields.key; sources.key = 'llm'; }
              if (!incoming.signature && fields.signature) { incoming.signature = fields.signature; sources.signature = 'llm'; }
            } catch (err: any) {
              if (err instanceof AbortError || isCancelled(job)) return;
              failures.push(`caption: ${err?.message || 'failed'}`);
              emitLog(job, 'warn', `${sample.filename}: caption failed — ${err?.message || err}`);
            }
          }

          job.phase = 'writing';
          // is_instrumental follows the WINNING lyrics (§4.8).
          const forced: Record<string, string> = {};
          if (ds.defaultLanguage) forced.language = ds.defaultLanguage;
          if (arbitratedGenre) forced.genre = arbitratedGenre;
          await mergeIntoSidecar(sample, incoming, policy, true,
            Object.keys(forced).length > 0 ? forced : undefined);

          // Error only when every cloud step came back empty-handed; partial
          // success is labeled with its warnings already in the job log.
          if (failures.length > 0 && !incoming.caption && !incoming.lyrics) {
            markError(job, ds, sample, failures.join('; '));
          } else {
            markLabeled(job, ds, sample, sources, incoming.lyrics ? null : lyricsError);
            job.done++;
            // #438: registered AFTER the commit write so the late lyrics merge
            // can never race this sample's sidecar write.
            if (deferLocalLyrics) {
              deferredFills.push(fillLocalLyrics(job, ds, sample, policy, deferredLyricsAtCommit));
            }
          }
        } catch (err: any) {
          if (err instanceof AbortError || isCancelled(job)) return;
          markError(job, ds, sample, err?.message || 'Labeling failed');
        }
        emitProgress(job);
       }
      };

      // MOSS: caption the whole dataset in ONE process so the ~10 GB model is
      // loaded once instead of per track. Resolves as soon as the batch is
      // underway — Pass B consumes each track's caption the moment it lands
      // (per-track promises in mossCaption.ts), so the review grid fills
      // progressively rather than all at once when the process exits.
      // Placed here, after passALane has already started, so Essentia (CPU) runs
      // concurrently with captioning (GPU) rather than queueing behind it.
      if (localModel) {
        await captionerTurn;
        if (isCancelled(job)) return;
        await prepareMossBatch(targets.map(t => t.audioPath), {
          model: localModel,
          onProgress: mossProgress(job, targets),
          wantMm3: true,
          // Same rule enhanceCaption applies: local unless a chat provider was named.
          wantYue2: opts.caption?.wantYue2 !== false
            && !(opts.caption?.yue2Provider && !isLocalCaptioner(opts.caption.yue2Provider)),
          // One encode for captions AND lyrics when Flamingo does both.
          wantLyrics: opts.localLyrics === true && localModel === 'flamingo',
          hints: await tagGenreHints(targets),
          signal: job.controller.signal,
          log: (level, message) => emitLog(job, level, message),
        });
      }
      if (opts.localLyrics === true) {
        // Covers every track the caption batch did not (all of them, unless
        // Flamingo is also the captioner). Genius hits are dropped per track.
        const start = () => prepareLocalLyrics(targets.map(t => t.audioPath), {
          signal: job.controller.signal,
          log: (level, message) => emitLog(job, level, message),
        });
        // Still waiting here means a cloud captioner (or none): its workers
        // start now, and only a track that needs local lyrics waits.
        let batch: Promise<void> | undefined;
        if (sheets.captionerWaits) startLyrics = () => batch ??= captionerTurn.then(() => { if (!isCancelled(job)) start(); });
        else start();
      }

      await Promise.all(Array.from({ length: passBPool }, () => passBWorker()));
      // Caption progress is already visible. Keep cancellation, the dataset
      // reservation and the event stream live through the outstanding fills.
      if (deferredFills.length) {
        job.phase = 'lyrics';
        emitProgress(job);
        await Promise.all(deferredFills);
      }
    })();

    await Promise.all([sheetLane, passALane, passBLane]);

    if (isCancelled(job)) return;
    if (job.status !== 'running') return;   // engine-unreachable already finished the job

    const finalSamples = await buildSamples(ds, { withDuration: false });
    refreshCounters(ds, finalSamples);
    pushLog(`[Training] Label job ${job.id} finished — ${job.done} labeled, ${job.failed} failed`);
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    console.error(`[Training] Label job ${job.id} FAILED — ${err?.message || err}`);
    finishJob(job, 'failed', err?.message || 'Label job failed');
  } finally {
    // Prefetched MOSS captions are scoped to this job — see runCaptionJob.
    clearMossBatch();
  }
}

// ── Genius job ───────────────────────────────────────────────────────────

async function runGeniusJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }

  const opts = (job.opts || {}) as GeniusOptions;
  const policy: MergePolicy = opts.mergePolicy || 'overwrite_lyrics';

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'genius';
  emitJob(job);

  try {
    const { targets } = await loadTargets(job, ds);
    job.total = targets.length;
    markPending(job, ds, targets);
    pushLog(`[Training] Genius job ${job.id} started — ${job.total} files`);
    emitProgress(job);

    // Pooled over samples; geniusLimiter enforces both the in-flight cap and the
    // spacing that used to be a fixed sleep at the end of each iteration.
    await runPooled(job, targets, geniusLimiter.spec.concurrency, async (sample) => {
      job.currentSampleId = sample.sampleId;
      markProcessing(job, ds, sample);

      try {
        const hit = await geniusLimiter.run(() => enhanceGenius(sample, ds, {
          artist: opts.artist,
          album: opts.album,
          sanitizeHeaders: opts.sanitizeHeaders !== false,
        }));
        if (!hit) {
          const { artist, title } = resolveArtistTitle(sample, ds, { artist: opts.artist });
          markError(job, ds, sample,
            artist && title ? `No Genius match (searched "${artist} — ${title}")` : 'No Genius match (no artist/title found)');
        } else {
          // deriveInstrumental, not a hardcoded 'false': Genius answers with
          // "This song is an instrumental" for instrumentals, and that hit
          // must set the flag rather than clear it.
          await mergeIntoSidecar(sample, { lyrics: hit.lyrics }, policy, true);
          markLabeled(job, ds, sample, { lyrics: hit.source });
          job.done++;
        }
      } catch (err: any) {
        markError(job, ds, sample, err?.message || 'Genius lookup failed');
      }

      emitProgress(job);
    });

    if (isCancelled(job)) return;
    refreshCounters(ds, await buildSamples(ds, { withDuration: false }));
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    finishJob(job, 'failed', err?.message || 'Genius job failed');
  }
}

// ── LLM caption job ──────────────────────────────────────────────────────

async function runCaptionJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }

  const opts = (job.opts || {}) as CaptionOptions & { provider: string };
  const policy: MergePolicy = opts.mergePolicy || 'overwrite_caption';

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = isLocalCaptioner(opts.provider) ? 'caption-loading' : 'llm';
  emitJob(job);

  try {
    const { targets } = await loadTargets(job, ds);
    job.total = targets.length;
    markPending(job, ds, targets);
    pushLog(`[Training] Caption job ${job.id} started — ${job.total} files (${opts.provider})`);
    emitProgress(job);

    // MOSS only: caption the whole dataset in ONE process, holding the ~10 GB
    // model across tracks instead of reloading it per sample. The pooled loop
    // below is unchanged — it consumes the prefetched results and keeps all its
    // per-sample merge policy, error marking, progress and cancellation.
    //
    // Scoped to this job, i.e. one dataset. A bulk run interleaves captioning
    // with LM/DiT training per dataset, and holding the captioner resident while
    // a trainer wants the card is the wrong trade — the process exits here.
    if (isLocalCaptioner(opts.provider)) {
      await prepareMossBatch(targets.map(s => s.audioPath), {
        model: opts.provider,
        onProgress: mossProgress(job, targets),
        wantMm3: opts.wantMm3 !== false,
        wantYue2: opts.wantYue2 !== false
          && !(opts.yue2Provider && !isLocalCaptioner(opts.yue2Provider)),
        hints: await tagGenreHints(targets),
        signal: job.controller.signal,
        log: (level, message) => emitLog(job, level, message),
      });
    }

    await runPooled(job, targets, captionLimiter.spec.concurrency, async (sample) => {
      job.currentSampleId = sample.sampleId;
      markProcessing(job, ds, sample);

      try {
        const fields = await captionLimiter.run(() => enhanceCaption(sample, ds, {
          provider: opts.provider,
          onProgress: mossProgress(job, targets),
          model: opts.model,
          includeLyricsExcerpt: opts.includeLyricsExcerpt !== false,
          temperature: typeof opts.temperature === 'number' ? opts.temperature : 0.45,
          // MOSS only — costs one extra decode off the same encode and writes
          // <stem>.mm3.txt, which is what `ace-train mm3-condition` reads.
          wantMm3: opts.wantMm3 !== false,
          // The third format, from the same pass (enhanceService).
          wantYue2: opts.wantYue2 !== false,
          yue2Provider: opts.yue2Provider,
          yue2Model: opts.yue2Model,
          signal: job.controller.signal,
          log: (level, message) => emitLog(job, level, `${sample.filename}: ${message}`),
        }));
        if (Object.keys(fields).length === 0) {
          markError(job, ds, sample, 'LLM returned nothing usable');
        } else {
          // Genre is arbitrated against the sidecar's current value (usually
          // the file's rip tag) and lands via `forced` — same reasoning as the
          // label job's Step 3: an occupied field beats a policy-mediated
          // write under every policy but overwrite_all. Both caption paths
          // must do this; wiring one does not wire the other.
          const { genre: providerGenre, ...rest } = fields;
          const sources: Record<string, FieldSource> = {};
          for (const key of Object.keys(rest)) sources[key] = 'llm';
          let forced: Record<string, string> | undefined;
          if (readLabel(ds.slug, sample.sampleId)?.sources?.genre !== 'user') {
            const existingGenre = (loadSidecarMetadata(sample.audioPath).genre ?? '').trim();
            const genre = arbitrateSidecarGenre({
              providerGenre, providerCaption: fields.caption, existing: existingGenre,
            });
            if (genre && genre !== existingGenre) { forced = { genre }; sources.genre = 'llm'; }
          }
          await mergeIntoSidecar(sample, rest, policy, false, forced);
          markLabeled(job, ds, sample, sources);
          job.done++;
        }
      } catch (err: any) {
        markError(job, ds, sample, err?.message || 'LLM call failed');
      }

      emitProgress(job);
    });

    if (isCancelled(job)) return;
    refreshCounters(ds, await buildSamples(ds, { withDuration: false }));
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    finishJob(job, 'failed', err?.message || 'Caption job failed');
  } finally {
    // However this ended — done, failed, cancelled — the prefetched captions are
    // scoped to this job. Leaving them would let a later job for the same file
    // replay a stale result instead of re-running the model.
    clearMossBatch();
  }
}

// ── Build job (D18) ──────────────────────────────────────────────────────

async function runBuildJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }

  const opts = (job.opts || {}) as BuildOptions & { outputPath: string };

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'build';
  emitJob(job);

  try {
    // Durations are measured for the build — this is the one path that pays.
    const samples = await buildSamples(ds, { withDuration: true });
    const included = samples.filter(s => !s.excluded);
    job.total = included.length;
    emitProgress(job);

    const missing = included.filter(s => s.fileMissing);
    if (missing.length > 0) {
      finishJob(job, 'failed', `${missing.length} included file(s) are missing from disk`);
      return;
    }

    const outputPath = opts.outputPath || path.join(ds.sourceDir, 'dataset.json');
    const result = await buildDataset(ds, included, outputPath, (done, total) => {
      job.done = done;
      job.total = total;
      emitProgress(job);
    });

    const builtAt = new Date().toISOString();
    updateDataset(ds.id, { builtAt, datasetJsonPath: result.path, status: 'built' });
    refreshCounters(ds, samples, 'built');

    pushLog(`[Training] Built ${result.path} — ${result.total} samples`);
    emitLog(job, 'info', `Wrote ${result.path} (${result.total} samples)`);
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    console.error(`[Training] Build job ${job.id} FAILED — ${err?.message || err}`);
    finishJob(job, 'failed', err?.message || 'Build failed');
  }
}

// ── Public starters ──────────────────────────────────────────────────────

export function startLabelJob(datasetId: string, sampleIds: string[], opts: LabelOptions): TrainingJob {
  const job = createJob('label', datasetId, sampleIds, opts);
  enqueue(job, runLabelJob);
  return job;
}

// ── Normalise lyrics job ─────────────────────────────────────────────────

/**
 * Rewrite existing sidecar lyrics onto the one tag vocabulary (lyricTags.ts),
 * with a .bak of each file it changes. With `retag`, lyrics that carry no
 * section tags at all get them from a Music Flamingo transcript of the audio,
 * aligned word by word (the sidecar's words are kept, only tags are added).
 */
async function runNormaliseLyricsJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }
  const opts = (job.opts || {}) as NormaliseLyricsOptions;

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'normalise';
  emitJob(job);

  try {
    const { targets } = await loadTargets(job, ds);
    job.total = targets.length;
    markPending(job, ds, targets);
    const lyricsOf = (s: TrainingSample) => (loadSidecarMetadata(s.audioPath).lyrics ?? '').trim();
    const retag = opts.retag === true
      ? targets.filter(s => { const l = lyricsOf(s); return !!l && !hasSectionTags(l) && !s.isInstrumental; })
      : [];
    const retagPaths = new Set(retag.map(s => s.audioPath));
    pushLog(`[Training] Normalise-lyrics job ${job.id} started — ${job.total} files, ${retag.length} without section tags`);
    if (retag.length > 0) {
      emitLog(job, 'info', `Recovering sections from audio (Music Flamingo) for ${retag.length} track(s) with no tags`);
      prepareLocalLyrics(retag.map(s => s.audioPath), {
        signal: job.controller.signal,
        log: (level, message) => emitLog(job, level, message),
      });
    }
    emitProgress(job);

    let changed = 0, recovered = 0;
    await runPooled(job, targets, 4, async (sample) => {
      job.currentSampleId = sample.sampleId;
      markProcessing(job, ds, sample);
      try {
        const before = lyricsOf(sample);
        let next = before;
        if (before && retagPaths.has(sample.audioPath)) {
          const tagged = await takeLocalLyrics(sample.audioPath, {
            signal: job.controller.signal,
            log: (level, message) => emitLog(job, level, `${sample.filename}: ${message}`),
          });
          const withTags = tagged ? transferTags(before, tagged) : before;
          if (withTags !== before) recovered++;
          else emitLog(job, 'warn', `${sample.filename}: no sections recovered (the transcript did not line up with the lyrics)`);
          next = withTags;
        }
        next = normaliseLyricTags(next);
        if (next && next !== before) {
          await mergeIntoSidecar(sample, { lyrics: next }, 'overwrite_lyrics', true);
          changed++;
        }
        clearTransientStatus(job.datasetId, sample.sampleId);
        const fresh = refreshSample(ds, sample);
        pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: fresh.labelStatus, sample: fresh });
        job.done++;
      } catch (err: any) {
        if (err instanceof AbortError || isCancelled(job)) return;
        markError(job, ds, sample, err?.message || 'Lyrics normalisation failed');
      }
      emitProgress(job);
    });

    if (isCancelled(job)) return;
    emitLog(job, 'info', `Normalised ${changed}/${targets.length} track(s)`
      + (retag.length ? `; sections recovered for ${recovered}/${retag.length}` : ''));
    refreshCounters(ds, await buildSamples(ds, { withDuration: false }));
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    finishJob(job, 'failed', err?.message || 'Lyrics normalisation failed');
  } finally {
    clearMossBatch();
  }
}

export function startNormaliseLyricsJob(datasetId: string, sampleIds: string[], opts: NormaliseLyricsOptions): TrainingJob {
  const job = createJob('normalise-lyrics', datasetId, sampleIds, opts);
  enqueue(job, runNormaliseLyricsJob);
  return job;
}

export function startGeniusJob(datasetId: string, sampleIds: string[], opts: GeniusOptions): TrainingJob {
  const job = createJob('enhance-genius', datasetId, sampleIds, opts);
  enqueue(job, runGeniusJob);
  return job;
}

export function startCaptionJob(
  datasetId: string,
  sampleIds: string[],
  opts: CaptionOptions & { provider: string },
): TrainingJob {
  const job = createJob('enhance-caption', datasetId, sampleIds, opts);
  enqueue(job, runCaptionJob);
  return job;
}

// ── YuE2 caption job ──────────────────────────────────────────────────────
//
// Writes `<stem>.yue2.txt` — the one-sentence planner caption — from each
// track's label facts and ACE caption (yue2CaptionJob.ts). Network lane, text
// only; it never touches the sidecar fields or the label sources, so a
// re-run replaces the sentence and nothing else.

export interface Yue2CaptionJobOptions {
  provider: string;
  model?: string;
  temperature?: number;
}

async function runYue2CaptionJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;
  const ds = getDataset(job.datasetId);
  if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }
  const opts = (job.opts || {}) as Yue2CaptionJobOptions;

  job.status = 'running';
  job.startedAt = Date.now();
  job.phase = 'llm';
  emitJob(job);

  try {
    const { targets } = await loadTargets(job, ds);
    job.total = targets.length;
    markPending(job, ds, targets);
    pushLog(`[Training] YuE2 caption job ${job.id} started — ${job.total} files (${opts.provider})`);
    emitProgress(job);

    await runPooled(job, targets, captionLimiter.spec.concurrency, async (sample) => {
      job.currentSampleId = sample.sampleId;
      markProcessing(job, ds, sample);
      try {
        if (!sample.caption.trim() && sample.lyrics.trim()) {
          throw new Error('no ACE caption to rewrite — run the caption step first');
        }
        const text = await captionLimiter.run(() => captionSampleForYue2(sample, ds, {
          provider: opts.provider, model: opts.model, temperature: opts.temperature,
          signal: job.controller.signal,
          log: (level, message) => emitLog(job, level, `${sample.filename}: ${message}`),
        }));
        if (!text) throw new Error('LLM returned nothing usable');
        const written = writeYue2Sidecar(sample.audioPath, text);
        emitLog(job, 'info', `${sample.filename}: wrote ${written} — ${text}`);
        // The label itself is untouched (sources, status); only the sidecar
        // beside the audio changed, so refresh the row rather than re-label it.
        clearTransientStatus(job.datasetId, sample.sampleId);
        const fresh = refreshSample(ds, sample);
        pushEvent(job, { type: 'sample', sampleId: sample.sampleId, status: fresh.labelStatus, sample: fresh });
        job.done++;
      } catch (err: any) {
        markError(job, ds, sample, err?.message || 'YuE2 caption failed');
      }
      emitProgress(job);
    });

    if (isCancelled(job)) return;
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    finishJob(job, 'failed', err?.message || 'YuE2 caption job failed');
  }
}

export function startYue2CaptionJob(datasetId: string, sampleIds: string[], opts: Yue2CaptionJobOptions): TrainingJob {
  const job = createJob('enhance-yue2-caption', datasetId, sampleIds, opts);
  enqueue(job, runYue2CaptionJob);
  return job;
}

export function startBuildJob(datasetId: string, opts: BuildOptions & { outputPath: string }): TrainingJob {
  const job = createJob('build', datasetId, [], opts);
  enqueue(job, runBuildJob);
  return job;
}

/**
 * Preprocess (Training Studio phase 2) — spawns ace-train, which owns the GPU
 * for the whole run. The runner is imported lazily: preprocessRunner imports
 * emitProgress/finishJob/isCancelled from this module, and a top-level import
 * both ways is a cycle.
 */
export function startPreprocessJob(datasetId: string, sampleIds: string[], opts: unknown): TrainingJob {
  const job = createJob('preprocess', datasetId, sampleIds, opts);
  enqueue(job, async (j) => {
    const { runPreprocessJob } = await import('./preprocessRunner.js');
    await runPreprocessJob(j);
  });
  return job;
}

/**
 * LM LoRA training (Training Studio phase 3) — spawns ace-train, which owns the
 * whole card for the run. Same lazy import as preprocess: trainLmRunner imports
 * emitProgress/finishJob/isCancelled/killJobChild from this module, and a
 * top-level import both ways is a cycle.
 *
 * `sampleIds` is empty — the run's inputs are the preprocess variant's tensor
 * files, not dataset rows, so there is no per-sample row state to mark.
 */
export function startTrainLmJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('train-lm', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runTrainLmJob } = await import('./trainLmRunner.js');
    await runTrainLmJob(j);
  });
  return job;
}

/**
 * MiniMax-Music3 code export (S4) — spawns `ace-train mm3-codes`, which owns
 * the GPU for the run. Same lazy import as the other trainers: the runner
 * imports emitProgress/finishJob/isCancelled from this module.
 */
export function startMm3CodesJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('mm3-codes', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runMm3CodesJob } = await import('./mm3TrainRunner.js');
    await runMm3CodesJob(j);
  });
  return job;
}

/** Cover Studio: encode one reference into a plank (mm3TrainRunner). Shares
 *  the mm3-codes kind and lane; the fixed dataset key runs one at a time. */
export function startMm3CoverEncodeJob(opts: unknown): TrainingJob {
  const job = createJob('mm3-codes', 'mm3-cover', [], opts);
  enqueue(job, async (j) => {
    const { runMm3CoverEncodeJob } = await import('./mm3TrainRunner.js');
    await runMm3CoverEncodeJob(j);
  });
  return job;
}

export interface Mm3CoverPrepOptions { sourcePath: string; wantLyrics: boolean; wantCaption: boolean; bpm?: number; key?: string }

type Mm3PrepDependencies = {
  lyrics: typeof takeLocalLyrics;
  caption: typeof import('./mossCaption.js').captionWithMoss;
  suspend: typeof import('../aceEngineProcess.js').suspendEngines;
  resume: typeof import('../aceEngineProcess.js').resumeEngines;
};

/** One-card prep, on the same lane as cover encoding. */
export function startMm3CoverPrepJob(opts: Mm3CoverPrepOptions): TrainingJob {
  for (const active of jobs.values()) {
    if (active.datasetId === 'mm3-cover' && (active.status === 'queued' || active.status === 'running')
      && JSON.stringify(active.opts) === JSON.stringify(opts)) return active;
  }

  const job = createJob('mm3-codes', 'mm3-cover', [], opts);
  enqueue(job, j => runMm3CoverPrepJob(j));
  return job;
}

export async function runMm3CoverPrepJob(job: TrainingJob, supplied?: Mm3PrepDependencies): Promise<void> {
  if (isCancelled(job)) return;
  const opts = job.opts as Mm3CoverPrepOptions;
  const captioner = await import('./mossCaption.js');
  const engines = await import('../aceEngineProcess.js');
  const deps = supplied ?? { lyrics: takeLocalLyrics, caption: captioner.captionWithMoss, suspend: engines.suspendEngines, resume: engines.resumeEngines };
  job.status = 'running'; job.startedAt = Date.now(); job.phase = 'engine-stop'; emitJob(job);
  try {
    if (!await deps.suspend('Paused for MM3 source preparation')) throw new Error('The engine did not shut down. Retry after restarting the app.');
    job.controller.signal.throwIfAborted();
    const result: NonNullable<TrainingJob['result']> = {};
    const onLog = (level: 'info' | 'warn', message: string) => emitLog(job, level, message);
    if (opts.wantLyrics) {
      job.phase = 'lyrics'; emitJob(job);
      result.lyrics = await deps.lyrics(opts.sourcePath, { signal: job.controller.signal, log: onLog });
    }
    job.controller.signal.throwIfAborted();
    if (opts.wantCaption) {
      job.phase = 'caption'; emitJob(job);
      result.mm3Caption = (await deps.caption(opts.sourcePath, { bpm: opts.bpm, keyscale: opts.key },
        { model: 'flamingo', wantMm3: true, signal: job.controller.signal, log: onLog })).mm3;
      if (!result.mm3Caption?.trim()) throw new Error('Music-Flamingo returned no MM3 caption. Retry.');
    }
    job.controller.signal.throwIfAborted();
    job.result = result;
  } catch (err) {
    if (!isCancelled(job)) job.error = err instanceof Error ? err.message : String(err);
  } finally {
    job.phase = 'engine-restart'; emitJob(job);
    try { if (!await deps.resume()) throw new Error('The engine could not restart after source preparation.'); }
    catch (err) { job.error ||= err instanceof Error ? err.message : String(err); }
  }
  if (!isCancelled(job)) finishJob(job, job.error ? 'failed' : 'done', job.error || undefined);
}

/**
 * MiniMax-Music3 LM LoRA training (S4). `sampleIds` is empty: the inputs are
 * the codes cache and the caption sidecars, not dataset rows, so there is no
 * per-sample row state to mark.
 */
export function startMm3TrainLmJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('mm3-train-lm', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runMm3TrainLmJob } = await import('./mm3TrainRunner.js');
    await runMm3TrainLmJob(j);
  });
  return job;
}

/**
 * YuE2 latent cache (audio -> VAE latents + the manifest the NAR trainer
 * reads). `sampleIds` is empty for mm3-codes' reason and one more: the engine
 * scans the source FOLDER rather than the dataset manifest, so the files it
 * encodes are not the dataset's rows and there is no per-row state to mark.
 */
export function startYue2PreprocessJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-preprocess', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2PreprocessJob } = await import('./yue2TrainRunner.js');
    await runYue2PreprocessJob(j);
  });
  return job;
}

/** YuE2 NAR-half LoRA training (docs/plans/yue2/08-nar-lora-trainer.md §6). */
export function startYue2TrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-nar-train', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2TrainJob } = await import('./yue2TrainRunner.js');
    await runYue2TrainJob(j);
  });
  return job;
}

/** HeartMuLa audio -> HeartCodec codes + prompt ids (heartmulaRunner.ts). */
export function startHeartmulaPrepareJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('heartmula-prepare', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runHeartmulaPrepareJob } = await import('./heartmulaRunner.js');
    await runHeartmulaPrepareJob(j);
  });
  return job;
}

/** HeartMuLa backbone LoRA training; new run or resume (heartmulaRunner.ts). */
export function startHeartmulaTrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('heartmula-train', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runHeartmulaTrainJob } = await import('./heartmulaRunner.js');
    await runHeartmulaTrainJob(j);
  });
  return job;
}

/** Flash audio -> music tokens through MERT and the token head (flashRunner.ts). */
export function startFlashPrepareJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('flash-prepare', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runFlashPrepareJob } = await import('./flashRunner.js');
    await runFlashPrepareJob(j);
  });
  return job;
}

/** Flash LM LoRA training; a new run or a resume (flashRunner.ts). */
export function startFlashTrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('flash-train', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runFlashTrainJob } = await import('./flashRunner.js');
    await runFlashTrainJob(j);
    const run = (j.opts as { run?: string } | undefined)?.run;
    if (j.status === 'done' && run) (await import('./flashFollowCheck.js')).startFlashFollowAfterTraining(datasetId, run);
  });
  return job;
}

/** Which of a Flash run's saved steps still follow the written score (flashFollowCheck.ts). */
export function startFlashFollowJob(datasetId: string, opts: { run: string }): TrainingJob {
  const job = createJob('flash-follow', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runFlashFollowJob } = await import('./flashFollowCheck.js');
    await runFlashFollowJob(j);
  });
  return job;
}

/** Explicit Native AI Toolkit YuE2 joint trainer. Never aliases a Legacy job. */
export function startYue2JointTrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-joint-train', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2JointTrainJob } = await import('./yue2JointTrainRunner.js');
    await runYue2JointTrainJob(j);
  });
  return job;
}

/** Optimise phase: prepare if needed, then the base-loss pass (yue2Optimise.ts). */
export function startYue2BaseLossJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-base-loss', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2BaseLossJob } = await import('./yue2Optimise.js');
    await runYue2BaseLossJob(j);
  });
  return job;
}

/** CPU-only import of existing HOT-Step YuE2 caches into AITK schema 1. */
export function startYue2AitkPrepareJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-prepare-aitk', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2AitkPrepareJob } = await import('./yue2AitkPrepareRunner.js');
    await runYue2AitkPrepareJob(j);
  });
  return job;
}

/**
 * YuE2 cache stage 2a — vocal stems for stage 3. Its own job kind rather than a
 * step inside align, because separation is by far the most expensive part of
 * the AR pipeline and a failed alignment should never mean separating thirteen
 * songs again. `sampleIds` is empty for the same reason the other YuE2 stages
 * leave it empty: the inputs are audio files, not dataset rows.
 */
export function startYue2StemsJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-stems', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2StemsJob } = await import('./yue2ArTrainRunner.js');
    await runYue2StemsJob(j);
  });
  return job;
}

/**
 * YuE2 cache stage 2 — semantic codes for every source in an existing latent
 * cache. `sampleIds` is empty for yue2-preprocess' reason: the inputs are the
 * sources the manifest already names, not the dataset's rows, so there is no
 * per-row state to mark.
 */
export function startYue2TokenizeJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-tokenize', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2TokenizeJob } = await import('./yue2ArTrainRunner.js');
    await runYue2TokenizeJob(j);
  });
  return job;
}

/**
 * YuE2 cache stage 3 — CTC forced alignment of each source's lyrics against its
 * vocal stem, which is what `yue2-ar-train --cursor-weight` reads. Separation is
 * NOT part of this stage: it wants `<stems>/<name>/vocals.wav` to already exist
 * and skips by name when it does not.
 */
export function startYue2AlignJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-align', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2AlignJob } = await import('./yue2ArTrainRunner.js');
    await runYue2AlignJob(j);
  });
  return job;
}

/**
 * YuE2 cache stage — lead sheets. Independent of the other two: SheetSage2
 * reads a source's own audio, not its codes or cursor spans, so this can run
 * before, after or alongside yue2-tokenize/yue2-align. `sampleIds` is empty
 * for the same reason as the other YuE2 stages: the inputs are the sources
 * the manifest already names, not the dataset's rows.
 */
export function startYue2SheetJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-sheet', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2SheetJob } = await import('./yue2ArTrainRunner.js');
    await runYue2SheetJob(j);
  });
  return job;
}

/** The dataset's ABC scores step: the same `yue2-sheet` pass over the dataset's own
 *  tracks, scores saved beside the audio (datasetScores.ts). */
export function startAbcScoresJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-sheet', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runAbcScoresJob } = await import('./datasetScores.js');
    await runAbcScoresJob(j);
  });
  return job;
}

/**
 * YuE2 AR-half LoRA training — the composer, and the half that carries artist
 * likeness. Needs all three cache stages in the manifest; the runner refuses
 * early when the codes or the cursor spans are absent.
 */
export function startYue2ArTrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('yue2-ar-train', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runYue2ArTrainJob } = await import('./yue2ArTrainRunner.js');
    await runYue2ArTrainJob(j);
  });
  return job;
}

/**
 * Post-training LM calibration (2026-08-10) — evals candidate adapters x
 * scales against the dataset's ground-truth codes, picks under guards, bakes
 * the winner and repoints presets. Needs ace-server UP (it drives /lm), so it
 * lives in the GPU lane strictly AFTER the train job whose `finally` restarts
 * the engine. Enqueued by trainLmRunner on success when opts.calibrate.
 */
export interface LmCalibrateOptions {
  /** The just-trained run dir the calibration is centered on. */
  newRunDir: string;
  /** Explicit rival ('' = auto: newest other non-calibrated run). */
  oldRunDir: string;
  variantKey: string;
  repoint: boolean;
}

export function startLmCalibrateJob(datasetId: string, opts: LmCalibrateOptions): TrainingJob {
  const job = createJob('lm-calibrate', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runLmCalibrateJob } = await import('./calibrateRunner.js');
    await runLmCalibrateJob(j);
  });
  return job;
}

/** DiT twin: latent-Frechet calibration after train-dit (2026-08-11).
 *  Same options shape; the runner picks the DiT script + preset column. */
export function startDitCalibrateJob(datasetId: string, opts: LmCalibrateOptions): TrainingJob {
  const job = createJob('dit-calibrate', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runDitCalibrateJob } = await import('./calibrateRunner.js');
    await runDitCalibrateJob(j);
  });
  return job;
}

/**
 * DiT LoRA training (Training Studio phase 4) — spawns ace-train, which owns
 * the whole card for the run (a ~15 GB F32 weight mirror plus the activation
 * arena). Same lazy import as train-lm: trainDitRunner imports
 * emitProgress/finishJob/isCancelled/killJobChild from this module, and a
 * top-level import both ways is a cycle.
 *
 * `sampleIds` is empty — the run's inputs are the preprocess variant's tensor
 * files, not dataset rows, so there is no per-sample row state to mark.
 */
export function startTrainDitJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('train-dit', datasetId, [], opts);
  enqueue(job, async (j) => {
    const { runTrainDitJob } = await import('./trainDitRunner.js');
    await runTrainDitJob(j);
  });
  return job;
}

export function startSa3TrainJob(datasetId: string, opts: unknown): TrainingJob {
  const job = createJob('sa3-train', datasetId, [], opts);
  enqueue(job, async j => {
    const { runSa3TrainJob } = await import('./trainSa3Runner.js');
    await runSa3TrainJob(j);
  });
  return job;
}
