// training/flashRunner.ts — runs one `ace-train flash-prepare` or `flash-lm-train` job.
//
// Spawn, engine stop/restore and the idle watchdog are runYue2AceTrain's. What differs:
//  - The trainer claims a fresh run folder itself, so the runner never creates it. The run's
//    manifest, console log and the base take are written once the trainer prints `load`.
//  - Stdout carries `{"stage": ...}` events (load, lm, holdout, checkpoint, paused, cancelled,
//    done). Exit codes: 0 done or paused, 130 stopped on request (state saved, resumable).
//  - Stop = a `STOP` file in the run folder, written once the trainer has loaded (an earlier
//    one is deleted at start); the trainer finishes its step, saves and exits 130.
//  - Previews at every saved rung, in YuE2's two modes. Parallel: the engine stays up and each
//    `checkpoint` event queues a render. Pause: the trainer runs to the next save with
//    `--pause-at` (exit 0), the engine comes back, the rung renders, the engine stops, and the
//    next segment resumes exactly. A failed render never fails the run.

import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { config } from '../../config.js';
import { buildGpuEnv } from '../gpuDevices.js';
import { FLASH_DEFAULT_LATENT_ENCODER, type FlashPrepareRequest, type FlashPreviewOptions, type FlashRecipe } from '../../contracts/flashTraining.js';
import { flashBackend } from '../backends/flash/index.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { getDataset } from './datasetsRepo.js';
import { buildSamples } from './datasetScan.js';
import { datasetDir } from './paths.js';
import {
  buildFlashPrepareArgs, buildFlashTrainArgs, flashAdapterFile, flashCorpusDir, flashStateFile, missingFlashModels, nextFlashPause,
  resolveFlashTrainModels, flashLatentEncoders, flashRegistryPath, flashDitRunDir, resolveFlashDitModel, flashStepStats,
} from './flashTrain.js';
import { runFlashDitStage } from './flashDitRunner.js';
import { readFlashCorpusTrigger, writeFlashDatasetJson, writeFlashSource, writeFlashSheetManifest, saveFlashSheetSidecars } from './flashPrepare.js';
import { buildYue2SheetArgs, missingYue2SheetModels, readYue2AbcStatus, seedAbcManifestFromSidecars } from './yue2Sheet.js';
import {
  flashTakeDone, renderFlashTake, resolveFlashPreviewPrompt, saveFlashTake, type FlashTake,
} from './flashPreview.js';
import {
  flashAdapterSteps, flashStateSteps, lossAt, patchFlashManifest, readFlashLog, readFlashManifest, writeFlashManifest, type FlashPreviewPrompt, type FlashRunManifest,
} from './flashRuns.js';
import { log, runYue2AceTrain, YUE2_IDLE_MS, type RelayState } from './yue2TrainRunner.js';
import { emitJob, emitProgress, finishJob, isCancelled, killJobChild, pushEvent, releaseJobCleanup, type TrainingJob } from './labelingQueue.js';

// ── prepare ──────────────────────────────────────────────────────────────

export type FlashPrepareJobOpts = FlashPrepareRequest;

/** `[flash-prepare] a01 12345 tokens (MERT …) 246.8 s audio in 9.1 s`, one per song. */
const RE_SONG = /^\[flash-prepare\]\s+(a\d+)\s+(\d+)\s+tokens/;
const RE_FATAL_PREPARE = /^\[flash-prepare\]\s+(?!a\d+\s+\d+\s+tokens)(.+)$/;

/** TF32 off, as MERT and the head were gated; the tool refuses to run otherwise. */
const gpuEnv = (gpuUuid?: string) => ({ ...buildGpuEnv(process.env, gpuUuid).env, NVIDIA_TF32_OVERRIDE: '0' });

export async function runFlashPrepareJob(job: TrainingJob): Promise<void> {
  const opts = (job.opts ?? {}) as FlashPrepareJobOpts;
  const st: RelayState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: 0 };
  try {
    const ds = getDataset(job.datasetId);
    if (!ds) throw new Error('Dataset not found');
    const models = resolveFlashTrainModels();
    const missing = opts.sheetOnly ? [] : missingFlashModels('prepare', models);
    if (missing.length) throw new Error(`Flash training models are missing: ${missing.join(', ')}`);
    if (opts.latentEncoderId && !flashLatentEncoders().some(e => e.id === opts.latentEncoderId && e.installed)) throw new Error('Selected Flash latent encoder is not installed');
    if (opts.latentEncoderId === FLASH_DEFAULT_LATENT_ENCODER && !models.decoder) throw new Error('MS2 needs the Flash decoder, install flash-decoder-f16');
    let planLm: string | undefined;
    if (opts.modelWrittenPlans) {
      // Use the same installed selection and fallback as checkpoint previews.
      const { defaults } = await flashBackend.models!();
      const name = defaults?.lm;
      if (typeof name === 'string' && name) {
        // The engine scans the model root and its flash subdirectory.
        const root = config.aceServer.models;
        planLm = [path.join(root, name), path.join(root, 'flash', name)]
          .find(file => fs.statSync(file, { throwIfNoEntry: false })?.isFile());
      }
      if (!planLm) throw new Error('Model-written plans require an installed Flash LM and a running engine. Check Models and try again.');
    }
    // Durations read from the audio: the plan's duration field trains from them.
    const samples = await buildSamples(ds, { withDuration: true });
    if (isCancelled(job)) return;
    // The sheet runner uses the same sidecars as YuE2. Keep the manifest private
    // to this job, and save partial results even when transcription is stopped.
    fs.mkdirSync(datasetDir(ds.slug), { recursive: true });
    const sheetDir = fs.mkdtempSync(path.join(datasetDir(ds.slug), 'flash-sheet-'));
    try {
      const sheet = writeFlashSheetManifest(sheetDir, samples);
      if (sheet.count) {
        const missingSheet = missingYue2SheetModels();
        if (missingSheet.length) throw new Error(`The SheetSage2 transcriber is missing: ${missingSheet.join(', ')}`);
        seedAbcManifestFromSidecars(sheet.file);
        job.total = sheet.count; job.done = 0; job.failed = 0; job.phase = 'transcribing';
        emitProgress(job);
        log(job, 'info', `Lead sheets: transcribing ${sheet.count} song(s) without a score.`);
        const sheetState: RelayState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: 0 };
        try {
          await runYue2AceTrain(job, 'yue2-sheet', buildYue2SheetArgs({ manifest: sheet.file, only: '', force: false, fast: false, datasetSlug: ds.slug }),
            YUE2_IDLE_MS, () => {
              const result = readYue2AbcStatus(sheet.file);
              if (!result) return 'Lead-sheet manifest could not be read';
              return result.sourcesWithAbc + result.sourcesWithError > 0 ? null : 'Lead-sheet transcription produced no scores or notation errors';
            },
            line => {
              const m = /^\[yue2-sheet\]\s+(\d+)\/(\d+)\s+(ok|error|FAIL)\b\s*(.*)$/.exec(line);
              if (m) {
                job.phase = 'transcribing'; job.done = Number(m[1]); job.total = Number(m[2]);
                if (m[3] === 'FAIL') job.failed++;
                job.currentSampleId = null; emitProgress(job);
                log(job, m[3] === 'FAIL' ? 'error' : 'info', `Lead sheet ${m[1]}/${m[2]}: ${m[4].trim()} (${m[3]})`);
              }
            }, sheetState, gpuEnv(opts.gpuUuid));
        } finally {
          saveFlashSheetSidecars(sheet.file);
        }
        if (isCancelled(job) || job.status === 'failed') return;
      } else log(job, 'info', 'Lead sheets: every usable song already has a score.');
    } finally { fs.rmSync(sheetDir, { recursive: true, force: true }); }
    if (isCancelled(job)) return;
    if (opts.sheetOnly) { finishJob(job, 'done'); return; }
    const trigger = ds.customTag.trim();
    const list = writeFlashDatasetJson(ds.slug, samples, trigger);
    if (list.count === 0) throw new Error('The dataset has no usable track: each needs audio on disk and a caption');
    // flash-prepare claims --out with one directory create, so the previous corpus goes first.
    // The folder is ours (inside this dataset's own training folder) and nothing trains from it
    // while a prepare is admitted (the route refuses with any job active for the dataset).
    const out = flashCorpusDir(ds.slug);
    fs.rmSync(out, { recursive: true, force: true });
    job.total = list.count; job.done = 0; job.failed = 0; job.currentSampleId = null;
    log(job, 'info', `Turning ${list.count} track(s) into Flash tokens (MERT, then the token head).`);
    await runYue2AceTrain(job, 'flash-prepare', buildFlashPrepareArgs({ dataset: path.dirname(list.file), out, mert: models.mert, head: models.head, planLm,
      ...(opts.latentEncoderId ? { latent: { encoderId: opts.latentEncoderId, registry: flashRegistryPath(), models: config.aceServer.models, decoder: models.decoder || undefined } } : {}) }),
      YUE2_IDLE_MS, () => fs.existsSync(path.join(out, 'manifest.jsonl')) ? null : 'flash-prepare finished but wrote no manifest',
      (line, s) => {
        let m: RegExpExecArray | null;
        if ((m = RE_SONG.exec(line))) { job.done++; job.phase = 'encoding'; job.currentSampleId = m[1]; emitProgress(job); log(job, 'info', line.replace('[flash-prepare] ', '')); return; }
        if ((m = RE_FATAL_PREPARE.exec(line)) && /(cannot|failed|refusing|not found|already exists|no usable)/i.test(m[1])) s.fatalMessage ||= m[1];
      }, st, gpuEnv(opts.gpuUuid), true, [0], false);  // no log sinks: the tool claims --out itself
    if (isCancelled(job)) return;
    writeFlashSource(ds.slug, list.source, trigger);
    finishJob(job, 'done');
  } catch (err: any) {
    if (!isCancelled(job)) finishJob(job, 'failed', err?.message || String(err));
  }
}

// ── train ────────────────────────────────────────────────────────────────

export interface FlashTrainJobOpts {
  run: string;
  runDir: string;
  /** The manifest of a new run; a resume reads the stored one. */
  manifest: FlashRunManifest;
  resume: boolean;
  previewMode: 'parallel' | 'pause' | 'off';
  gpuUuid?: string;
}

interface FlashState extends RelayState {
  loaded: boolean;
  pausedAt: number;
  resumeState: string;
  cancelledAt: number;
}

/** Jobs whose trainer has printed `load`; a STOP written before that is deleted at start. */
const loaded = new Set<string>();

/** Ask the trainer to save and exit; false (and a kill) before it has loaded. */
export function requestFlashStop(job: TrainingJob, runDir: string): void {
  if (!loaded.has(job.id)) { killJobChild(job); return; }
  try { fs.writeFileSync(path.join(runDir, 'STOP'), 'x\n'); } catch { killJobChild(job); }
}

const consoleLog = (dir: string, line: string): void => {
  try { if (fs.existsSync(dir)) fs.appendFileSync(path.join(dir, 'train-console.log'), line + '\n'); } catch { /* a full disk must not kill a run */ }
};

/** Keep one VRAM sample in replay while still broadcasting every new reading. */
export function publishFlashVram(job: TrainingJob, usedMb: number, totalMb: number): void {
  for (let i = job.events.length - 1; i >= 0; i--) {
    const event = job.events[i];
    if (event.type === 'metric' && event.metric === 'vram') job.events.splice(i, 1);
  }
  pushEvent(job, { type: 'metric', metric: 'vram', ts: Date.now(), usedMb, totalMb });
}

export async function runFlashTrainJob(job: TrainingJob): Promise<void> {
  const opts = job.opts as FlashTrainJobOpts | undefined;
  if (!opts?.runDir || !opts.manifest) { finishJob(job, 'failed', 'flash-train job is missing its run'); return; }
  const dir = opts.runDir;
  let recipe: FlashRecipe = opts.manifest.recipe;
  const preview: FlashPreviewOptions = opts.manifest.preview;
  const alongside = !!opts.manifest.dit;
  const mode = alongside ? (preview.enabled ? 'pause' : 'off') : opts.previewMode;
  let prompt: FlashPreviewPrompt | undefined = opts.manifest.previewPrompt;
  const st: FlashState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: recipe.steps, loaded: false, pausedAt: 0, resumeState: '', cancelledAt: 0 };
  job.total = recipe.steps; job.done = 0; job.cleanupPending = true;
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  let sampling = false;
  let active = true;
  const sampleVram = () => {
    if (sampling || !active) return;
    sampling = true;
    const selected = buildGpuEnv(process.env, opts.gpuUuid).env.CUDA_VISIBLE_DEVICES?.split(',')[0];
    execFile('nvidia-smi', ['--query-gpu=uuid,memory.used,memory.total', '--format=csv,noheader,nounits'], { timeout: 5000, windowsHide: true }, (error, stdout) => {
      sampling = false;
      if (error || !active) return;
      const rows = stdout.trim().split(/\r?\n/).map(line => line.split(',').map(part => part.trim()));
      const row = selected ? rows.find(parts => parts[0].toLowerCase() === selected.toLowerCase()) : rows.length === 1 ? rows[0] : undefined;
      if (!row) return;
      const usedMb = Number(row[1]), totalMb = Number(row[2]);
      if (Number.isFinite(usedMb) && Number.isFinite(totalMb)) publishFlashVram(job, usedMb, totalMb);
    });
  };
  const vramTimer = setInterval(sampleVram, 5000);
  job.cancelChild = () => {
    requestFlashStop(job, dir);
    // The save is 375 MB at rank 32; a trainer that has not exited by now is hung.
    killTimer ??= setTimeout(() => killJobChild(job), 120_000);
  };
  let pendingBase: FlashTake | undefined;
  let previewChain: Promise<void> = Promise.resolve();

  /** One rung's take. Never throws: previews are not worth a run. */
  const renderRung = async (step: number): Promise<void> => {
    if (!prompt || mode === 'off' || isCancelled(job) || flashTakeDone(dir, step, false, preview.seed)) return;
    if (mode === 'pause') { job.phase = 'preview'; emitProgress(job); }  // beside training the phase stays `training`
    log(job, 'info', `Rendering the step ${step} preview.`);
    try {
      const take = await runOnGpuLane(async () => {
        await evictOtherFamilies('flash');
        return renderFlashTake({ prompt: prompt!, adapter: flashAdapterFile(dir, step), step, seed: preview.seed, scale: preview.adapterScale,
          depth: recipe.depth, extra: false, loss: lossAt(readFlashLog(dir).loss, step), signal: job.controller.signal });
      }, { label: 'flash checkpoint preview', family: 'flash' });
      saveFlashTake(dir, take);
      log(job, 'info', `Step ${step} preview rendered in ${(take.record.ms / 1000).toFixed(0)} s${take.record.endedOnItsOwn === false ? ' (the music hit a length limit)' : ''}.`);
    } catch (err: any) {
      if (!isCancelled(job)) log(job, 'warn', `Preview at step ${step} failed; training goes on: ${err?.message || err}`);
    }
  };

  const onLine = (line: string, s: FlashState): void => {
    consoleLog(dir, line);
    if (!line.startsWith('{')) {
      const m = /^flash-lm-train:\s+(.+)$/.exec(line);
      if (m) s.fatalMessage ||= m[1];
      return;
    }
    let ev: Record<string, unknown>;
    try { ev = JSON.parse(line); } catch { return; }
    const step = Number(ev.step);
    switch (ev.stage) {
      case 'load': {
        s.loaded = true; loaded.add(job.id);
        s.totalSteps = Number(ev.total) || recipe.steps;
        job.phase = 'training'; job.total = s.totalSteps; job.done = step || 0; emitProgress(job);
        // The trainer has made the folder: now the run is on disk and may say what it is.
        if (!opts.resume && !readFlashManifest(dir)) writeFlashManifest(dir, { ...opts.manifest, previewPrompt: prompt });
        if (pendingBase) { saveFlashTake(dir, pendingBase); pendingBase = undefined; }
        pushEvent(job, { type: 'metric', metric: 'data', ts: Date.now(), samples: Number(ev.songs) || undefined, totalSteps: s.totalSteps });
        log(job, 'info', `Training ${ev.songs} song(s)${Number(ev.holdout) ? ` (+${ev.holdout} held out)` : ''} on ${ev.device}, ${s.totalSteps} steps from step ${step}.`);
        break;
      }
      case 'lm':
      case 'score': {
        const loss = Number(ev.loss);
        if (!Number.isFinite(loss)) { s.fatalMessage ||= 'The trainer reported a non-finite loss'; break; }
        s.lastStep = step; s.lastLoss = loss;
        pushEvent(job, { type: 'metric', metric: 'step', ts: Date.now(), step, totalSteps: s.totalSteps,
          ...(ev.stage === 'score' ? { arCe: loss, mode: 'flash-score' } : { loss, ma5: Number(ev.avg), mode: 'flash-lm' }),
          lr: Number(ev.lr), stepMs: Number(ev.step_ms), ...flashStepStats(ev) });
        job.done = step; emitProgress(job);
        break;
      }
      case 'holdout':
        pushEvent(job, { type: 'metric', metric: 'eval', ts: Date.now(), step, loss: Number(ev.ce), crops: Number(ev.tokens) });
        log(job, 'info', `Held-out loss ${Number(ev.ce).toFixed(4)} at step ${step}.`);
        break;
      case 'checkpoint':
        pushEvent(job, { type: 'metric', metric: 'milestone', ts: Date.now(), step, loss: s.lastLoss, path: String(ev.adapter ?? '') });
        log(job, 'info', `Saved step ${step}.`);
        if (mode === 'parallel') previewChain = previewChain.then(() => renderRung(step));
        break;
      case 'paused': s.pausedAt = step; s.resumeState = String(ev.resume ?? ''); break;
      case 'cancelled': s.cancelledAt = step; s.resumeState = String(ev.resume ?? ''); break;
      case 'done': s.doneSeen = true; s.lastStep = step || s.lastStep; break;
    }
  };

  try {
    // The base take renders before the trainer starts, so the job is running from here (enqueue does not say so).
    job.status = 'running'; job.startedAt ??= Date.now(); emitJob(job);
    const ds = getDataset(job.datasetId);
    if (!ds) throw new Error('Dataset not found');
    const models = resolveFlashTrainModels();
    const missing = missingFlashModels('train', models);
    if (missing.length) throw new Error(`Flash training models are missing: ${missing.join(', ')}`);
    const corpus = flashCorpusDir(ds.slug);
    if (!fs.existsSync(path.join(corpus, 'manifest.jsonl'))) throw new Error('The Flash corpus is gone: run Prepare again');
    const trigger = readFlashCorpusTrigger(ds.slug);
    if (!opts.resume && trigger !== ds.customTag.trim()) throw new Error('The dataset trigger changed: run Prepare again');
    if (opts.resume) {
      const stored = readFlashManifest(dir);
      if (!stored) throw new Error('The run to resume has no record');
      prompt ??= stored.previewPrompt;
      // A run started without previews has no prompt yet: resolve it now, from the saved track choice, and record it.
      if (!prompt && mode !== 'off') {
        try { prompt = resolveFlashPreviewPrompt(await buildSamples(ds), preview.songId); }
        catch (err: any) { log(job, 'warn', `No checkpoint previews: ${err?.message || err}`); }
      }
      patchFlashManifest(dir, { recipe, preview, previewMode: mode, ...(prompt ? { previewPrompt: prompt } : {}), outcome: undefined, error: undefined });
    } else if (mode !== 'off' && !prompt) {
      try { prompt = resolveFlashPreviewPrompt(await buildSamples(ds), preview.songId); }
      catch (err: any) { log(job, 'warn', `No checkpoint previews: ${err?.message || err}`); }
    }
    log(job, 'info', `${opts.resume ? 'Resuming' : 'Starting'}: ${recipe.steps} steps at rank ${recipe.rank}, a save every ${recipe.saveEvery}`
      + `${prompt && mode !== 'off' ? `, a full-song preview at every save (${mode === 'parallel' ? 'beside training' : 'pausing training'}).` : ', no previews.'}`);

    const ditModel = alongside ? resolveFlashDitModel() : undefined;
    if (alongside && !ditModel) throw new Error('The Flash DiT model is missing; install the Flash DiT Training Pack');
    const runDit = async (step: number) => {
      if (!ditModel) return true;
      const ditManifest = { ...opts.manifest.dit!, state: 'running' as const };
      patchFlashManifest(dir, { dit: ditManifest });
      const done = await runFlashDitStage(job, { out: flashDitRunDir(opts.run), corpus, dit: ditModel, lm: models.lm,
        lmAdapter: flashAdapterFile(dir, step), prompt, preview, depth: recipe.depth, gpuUuid: opts.gpuUuid, recipe, target: step, trigger });
      if (!done) patchFlashManifest(dir, { outcome: 'stopped', dit: { ...ditManifest, state: 'pending' } });
      return done;
    };
    const lmAlreadyDone = opts.resume && Math.max(0, ...flashAdapterSteps(dir)) >= recipe.steps;
    if (!lmAlreadyDone) {
    // The base model once, while the engine is up and before the trainer takes the card. Held in
    // memory: the run folder is the trainer's to create.
    if (!opts.resume && prompt && mode !== 'off' && preview.baseline) {
      job.phase = 'preview'; emitProgress(job);
      log(job, 'info', 'Rendering the base model preview.');
      try {
        pendingBase = await runOnGpuLane(async () => {
          await evictOtherFamilies('flash');
          return renderFlashTake({ prompt: prompt!, step: 0, seed: preview.seed, scale: preview.adapterScale, depth: recipe.depth, extra: false, signal: job.controller.signal });
        }, { label: 'flash base preview', family: 'flash' });
      } catch (err: any) { if (!isCancelled(job)) log(job, 'warn', `Base preview failed; training goes on: ${err?.message || err}`); }
    }
    if (isCancelled(job)) return;

    // A resume owes the takes a stop cut short: a render in flight when the run was stopped, and any rung saved
    // by the stop itself. Pause mode renders them now (the engine is up); parallel mode queues them beside training.
    if (opts.resume && prompt && mode !== 'off') {
      const owed = flashAdapterSteps(dir).filter(s => !flashTakeDone(dir, s, false, preview.seed));
      if (preview.baseline && !flashTakeDone(dir, 0, true, preview.seed)) {
        try {
          saveFlashTake(dir, await runOnGpuLane(async () => {
            await evictOtherFamilies('flash');
            return renderFlashTake({ prompt: prompt!, step: 0, seed: preview.seed, scale: preview.adapterScale, depth: recipe.depth, extra: false, signal: job.controller.signal });
          }, { label: 'flash base preview', family: 'flash' }));
        } catch (err: any) { if (!isCancelled(job)) log(job, 'warn', `Base preview failed; training goes on: ${err?.message || err}`); }
      }
      for (const step of alongside ? [] : owed) {
        if (mode === 'parallel') previewChain = previewChain.then(() => renderRung(step));
        else await renderRung(step);
      }
    }
    let resumeState = opts.resume ? flashStateFile(dir, Math.max(0, ...flashStateSteps(dir))) : undefined;
    if (opts.resume && (!resumeState || !fs.existsSync(resumeState))) throw new Error('The run has no saved state to resume from');
    let from = opts.resume ? Math.max(0, ...flashStateSteps(dir)) : 0;
    if (alongside && opts.resume) {
      for (const step of flashAdapterSteps(dir).filter(s => s <= from)) {
        if (!await runDit(step)) return;
      }
    }
    for (;;) {
      if (isCancelled(job)) break;
      const pauseAt = alongside || mode === 'pause' ? nextFlashPause(from, recipe.saveEvery, recipe.steps) : 0;
      st.loaded = false; st.pausedAt = 0; st.resumeState = ''; st.cancelledAt = 0; loaded.delete(job.id);
      await runYue2AceTrain(job, 'flash-train', buildFlashTrainArgs({ lm: models.lm, corpus, out: dir, recipe, resumeState, pauseAt, trigger }),
        YUE2_IDLE_MS, () => null, onLine, st, gpuEnv(opts.gpuUuid), mode !== 'parallel', [0, 130], false);
      loaded.delete(job.id);
      if (isCancelled(job) || st.exitCode === 130) break;
      if (st.pausedAt > 0) {
        // The engine is back up (runYue2AceTrain's finally): render the rung, then the next segment stops it again.
        if (alongside) { if (!await runDit(st.pausedAt)) return; }
        else await renderRung(st.pausedAt);
        resumeState = st.resumeState || flashStateFile(dir, st.pausedAt);
        from = st.pausedAt;
        continue;
      }
      break;
    }
    await previewChain;
    if (isCancelled(job) || st.exitCode === 130) {
      // A stop saved its state; the run can be continued. A stop before the trainer made the folder leaves nothing.
      if (fs.existsSync(dir)) patchFlashManifest(dir, { outcome: 'stopped' });
      return;
    }
    if (!st.doneSeen) throw new Error(st.fatalMessage || 'The trainer ended without finishing');
    // Pause mode: the last rung renders now that the engine is up (parallel mode queued it at its checkpoint).
    if (alongside) { if (!await runDit(recipe.steps)) return; }
    else if (mode === 'pause') await renderRung(recipe.steps);
    if (isCancelled(job)) { patchFlashManifest(dir, { outcome: opts.manifest.dit ? 'stopped' : 'finished' }); return; }
    }
    if (lmAlreadyDone && !alongside && prompt && mode !== 'off') {
      for (const step of flashAdapterSteps(dir)) await renderRung(step);
      if (isCancelled(job)) { patchFlashManifest(dir, { outcome: 'stopped' }); return; }
    }
    if (opts.manifest.dit) {
      if (lmAlreadyDone) for (const step of flashAdapterSteps(dir)) { if (!await runDit(step)) return; }
      patchFlashManifest(dir, { dit: { ...opts.manifest.dit, state: 'finished' } });
    }
    patchFlashManifest(dir, { outcome: 'finished' });
    finishJob(job, 'done');
  } catch (err: any) {
    const message = err?.message || String(err);
    // Renders queued beside training are still writing into the run: let them land before the job is released,
    // or a late save could outlive a delete of the run.
    await previewChain.catch(() => undefined);
    if (fs.existsSync(dir)) patchFlashManifest(dir, { outcome: isCancelled(job) ? 'stopped' : 'failed', ...(isCancelled(job) ? {} : { error: message }) });
    if (!isCancelled(job)) finishJob(job, 'failed', message);
  } finally {
    active = false;
    clearInterval(vramTimer);
    clearTimeout(killTimer);
    loaded.delete(job.id);
    job.cancelChild = undefined;
    releaseJobCleanup(job);
  }
}
