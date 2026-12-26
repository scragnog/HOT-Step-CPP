// training/trainDitRunner.ts — runs one `ace-train train-dit` job
//
// Structural clone of trainLmRunner.ts: engine stop → spawn → readline over
// stdout JSONL → relay into the SSE union → engine restart in a `finally`.
// Success, failure, cancel and timeout all restore the engine.
//
// The DiT trainer owns the whole card even harder than the LM one does: it
// builds a ~15 GB F32 weight mirror and then auto-fits its crop length to the
// free VRAM it measures AFTER the engine is gone (§3.7), so `stopEngine`
// defaults to true. The adapter is exported EVERY epoch
// before the target-loss test (§3.5.3), so a cancelled, timed-out or crashed
// run still leaves a usable PEFT directory.
//
// Spec: docs/plans/2026-07-28-dit-trainer-implementation.md §2.8, §4.4

import fs from 'fs';
import { buildGpuEnv, selectedGpuMemoryMB } from '../gpuDevices.js';
import path from 'path';
import readline from 'readline';
import { spawn } from 'child_process';
import { config } from '../../config.js';
import { pushLog } from '../../routes/logs.js';
import { resumeEngines, suspendEngines } from '../aceEngineProcess.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import {
  ACE_PARALLEL_PREVIEW_MIN_VRAM_MB, aceDitPreviewDone, aceDitPreviewSeeds, ensureAceDitRunPrompt, renderAceDitPreview,
  resolveAceDitPreviewPrompt, type AceDitPreviewKind, type AceDitPreviewPrompt,
} from './aceDitPreview.js';
import { buildSamples } from './datasetScan.js';
import { aceTrainExe, parseResumeEpoch, buildTrainDitArgs, type ResolvedTrainDitOptions } from './aceTrain.js';
import { getDataset } from './datasetsRepo.js';
import { refreshPresetsForNewRun } from './lyricStudioExport.js';
import {
  emitJob, emitProgress, finishJob, isCancelled, killJobChild, pushEvent, type TrainingJob,
  trainerLine, type LmCalibrateOptions,
} from './labelingQueue.js';
import { TRAINER_IDLE_MS, trainerWatchdog } from './trainerWatchdog.js';

function log(job: TrainingJob, level: 'info' | 'warn' | 'error', message: string): void {
  pushEvent(job, { type: 'log', level, message, ts: Date.now() });
}

function int(value: unknown): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.trunc(n) : 0;
}

function flt(value: unknown): number {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

/** Only forward numbers the engine actually sent — a metric field defaulted to
 *  0 is indistinguishable from a real 0 in the loss curve. */
function optNum(ev: Record<string, unknown>, key: string): number | undefined {
  const v = ev[key];
  if (v === undefined || v === null) return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

/** Cross-event state the relay accumulates for the close handler. */
interface RelayState {
  /** Message from a `fatal` line — the reason the user must see instead of
   *  "ace-train exited with code 1". */
  fatalMessage: string;
  /** A `done` line arrived, i.e. the run reached its own clean end. */
  doneSeen: boolean;
  /** Epochs of the run being resumed (0 = fresh run). */
  priorEpochs: number;
  /** Step of a `pause` event (0 = none): the trainer saved its state for a preview. */
  pausedAt: number;
  /** The epoch the shipped adapter is from (the `stage` end event). */
  savedEpoch: number;
  lastStep: number;
  /** Parallel previews: a checkpoint written while training goes on. */
  onCheckpoint?: (step: number, dir: string) => void;
}

/** Live preview pacing of a running job (GH #307's YuE2 edit, for ACE). */
export interface TrainDitPace { every: number; parallel: boolean; from: number; rev: number; paramsFile: string }
export const trainDitLivePace = new Map<string, TrainDitPace>();

/** Change the preview interval of a running train-dit job. The trainer
 *  re-reads `.params.json` between optimizer steps; a shorter interval already
 *  behind the current step previews after the step in progress. */
export function updateTrainDitParams(job: TrainingJob, body: { previewEvery?: unknown }):
  { previewEvery: number } | { error: string; status: number } {
  const pace = trainDitLivePace.get(job.id);
  if (!pace || job.status !== 'running') return { error: 'That run is not training with previews on this machine', status: 409 };
  const v = body.previewEvery;
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 1 || v > 1_000_000) return { error: 'previewEvery must be a whole number of steps, 1 or more', status: 400 };
  pace.every = v;
  pace.rev++;
  const o = job.opts as ResolvedTrainDitOptions;
  if (o.preview) o.preview.everySteps = v;
  fs.writeFileSync(pace.paramsFile, JSON.stringify(pace.parallel
    ? { rev: pace.rev, pause_at: 0, checkpoint_every: v }
    : { rev: pace.rev, pause_at: pace.from + v, checkpoint_every: 0 }));
  log(job, 'info', `Preview interval changed: every ${v} steps`);
  return { previewEvery: v };
}

function mb(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1);
}

/**
 * ace-train train-dit JSONL → the TrainingStreamEvent union (§2.8).
 *
 * Defensive by contract: every field access guarded, unknown `type` ignored,
 * every `metric` event stamped with `ts: Date.now()`. `step` deliberately emits
 * no log line — one per optimizer step would flood the log pane.
 *
 * `sample` is never emitted by a train-dit job (§2.8): the run's inputs are
 * cached tensor files, not dataset rows.
 */
function relay(job: TrainingJob, ev: Record<string, unknown>, state: RelayState): void {
  switch (ev.type) {
    case 'start': {
      job.done = 0;
      job.failed = 0;
      job.currentSampleId = null;
      job.engineQueueDepth = 0;
      // §2.1: a lokr `start` event carries lokrDim/lokrAlpha/lokrFactor instead
      // of rank/alpha (the contract lets those be absent or zero for lokr).
      const adapterType = text(ev.adapterType) || 'lora';
      const adapterDesc = adapterType === 'lokr' ? `dim${int(ev.lokrDim)}` : `r${int(ev.rank)}`;
      log(job, 'info',
        `Training DiT ${adapterType} ${adapterDesc} → ${text(ev.out)}`);
      break;
    }
    case 'stage': {
      if (ev.state === 'end' && int(ev.savedEpoch) > 0) state.savedEpoch = int(ev.savedEpoch);
      if (ev.state !== 'begin') break;
      const stage = text(ev.stage);
      if (stage) job.phase = stage;
      const total = int(ev.total);
      if (total > 0) job.total = total;
      job.done = 0;
      emitProgress(job);
      log(job, 'info', `Stage: ${stage || 'unknown'}`);
      break;
    }
    case 'model': {
      job.phase = 'loading-models';
      log(job, 'info', `Loaded DiT (${int(ev.layers)} layers, ${int(ev.ms)} ms)`);
      break;
    }
    case 'vram': {
      pushEvent(job, {
        type: 'metric',
        metric: 'vram',
        ts: Date.now(),
        freeMb: optNum(ev, 'freeMb'),
        totalMb: optNum(ev, 'totalMb'),
        estMb: optNum(ev, 'estMb'),
        crop: optNum(ev, 'crop'),
        layers: optNum(ev, 'layers'),
      });
      log(job, 'info',
        `VRAM ${int(ev.freeMb)} MB free — crop ${int(ev.crop)} frames, ${int(ev.layers)} layers`);
      // The auto-fit walking the depth ladder is the single most consequential
      // thing that can happen silently: a top-K adapter trains fine and its
      // musical usefulness is unvalidated (D11 / R3). A user-chosen `--layers`
      // is their own decision and gets no warning.
      if (ev.layersSource === 'auto' && int(ev.layers) > 0 && int(ev.layers) < 32) {
        log(job, 'warn',
          `Auto-fit reduced trained depth to ${int(ev.layers)} layers to fit the available VRAM`
          + ' — adapter quality at partial depth is unvalidated');
      }
      break;
    }
    case 'data': {
      pushEvent(job, {
        type: 'metric',
        metric: 'data',
        ts: Date.now(),
        samples: optNum(ev, 'samples'),
        stepsPerEpoch: optNum(ev, 'stepsPerEpoch'),
        totalSteps: optNum(ev, 'totalSteps'),
      });
      log(job, 'info',
        `${int(ev.samples)} songs, ${int(ev.stepsPerEpoch)} steps/epoch, ${int(ev.totalSteps)} total steps`);
      if (int(ev.skipped) > 0) {
        log(job, 'warn', `${int(ev.skipped)} song(s) skipped — unreadable or missing a required tensor`);
      }
      if (ev.channelStats === false) {
        log(job, 'info', 'No channel_stats.json in this variant — channel balancing is off');
      }
      break;
    }
    case 'step': {
      state.lastStep = int(ev.step) || state.lastStep;
      // Metric only — no log line, a per-optimizer-step log would flood the pane.
      pushEvent(job, {
        type: 'metric',
        metric: 'step',
        ts: Date.now(),
        epoch: optNum(ev, 'epoch'),
        step: optNum(ev, 'step'),
        totalSteps: optNum(ev, 'totalSteps'),
        loss: optNum(ev, 'loss'),
        rawLoss: optNum(ev, 'rawLoss'),
        lr: optNum(ev, 'lr'),
        gradNorm: optNum(ev, 'gradNorm'),
        clipScale: optNum(ev, 'clipScale'),
        t: optNum(ev, 't'),
        crop: optNum(ev, 'crop'),
        ms: optNum(ev, 'ms'),
        vramMb: optNum(ev, 'vramMb'),
      });
      break;
    }
    case 'epoch': {
      pushEvent(job, {
        type: 'metric',
        metric: 'epoch',
        ts: Date.now(),
        epoch: optNum(ev, 'epoch'),
        epochs: optNum(ev, 'epochs'),
        priorEpochs: state.priorEpochs || undefined,
        loss: optNum(ev, 'loss'),
        ma5: optNum(ev, 'ma5'),
        lr: optNum(ev, 'lr'),
        gradNorm: optNum(ev, 'gradNorm'),
        etaMs: optNum(ev, 'etaMs'),
        ms: optNum(ev, 'ms'),
        best: ev.best === true ? true : undefined,
      });
      log(job, 'info',
        `Epoch ${int(ev.epoch)}/${int(ev.epochs)}${state.priorEpochs ? ` (cumulative ${state.priorEpochs + int(ev.epoch)}/${state.priorEpochs + int(ev.epochs)})` : ''} loss ${flt(ev.loss).toFixed(6)}`
        + ` (MA5 ${flt(ev.ma5).toFixed(6)}) lr ${flt(ev.lr).toExponential(3)}`);
      break;
    }
    case 'milestone': {
      pushEvent(job, {
        type: 'metric',
        metric: 'milestone',
        ts: Date.now(),
        loss: optNum(ev, 'loss'),
        epoch: optNum(ev, 'epoch'),
        path: text(ev.path) || undefined,
      });
      log(job, 'info', `Milestone: loss ${flt(ev.loss).toFixed(1)} at epoch ${int(ev.epoch)} → ${text(ev.path)}`);
      break;
    }
    case 'progress': {
      job.done = int(ev.completed);
      const total = int(ev.total);
      if (total > 0) job.total = total;
      const phase = text(ev.phase);
      if (phase) job.phase = phase;
      // train-dit's §2.2 progress line carries no `failed`, but the guard is
      // kept from the shared shape: relaying it when present costs nothing and
      // its absence must not zero a count some other line set.
      if (ev.failed !== undefined) job.failed = int(ev.failed);
      emitProgress(job);
      break;
    }
    case 'pause': {
      state.pausedAt = int(ev.step);
      pushEvent(job, { type: 'metric', metric: 'milestone', ts: Date.now(), step: state.pausedAt, path: text(ev.path) || undefined });
      log(job, 'info', `Paused at step ${state.pausedAt} of ${int(ev.totalSteps)} for a checkpoint preview`);
      break;
    }
    case 'checkpoint': {
      const step = int(ev.step);
      log(job, 'info', `Checkpoint at step ${step} for a preview`);
      if (step > 0 && text(ev.path)) state.onCheckpoint?.(step, text(ev.path));
      break;
    }
    case 'target_stop': {
      log(job, 'info',
        `Target loss reached (MA5 ${flt(ev.ma5).toFixed(6)} ≤ ${flt(ev.targetLoss)}) at epoch ${int(ev.epoch)} — stopping`);
      break;
    }
    case 'export': {
      log(job, 'info',
        `Wrote ${int(ev.tensors)} tensors (${mb(int(ev.bytes))} MB) → ${text(ev.path)}`);
      break;
    }
    case 'log': {
      const level = ev.level === 'warn' || ev.level === 'error' ? ev.level : 'info';
      log(job, level, text(ev.message));
      break;
    }
    case 'fatal': {
      // Recorded, not thrown from here — the close handler turns it into the
      // job's failure message so the user sees "needs 15882 MB, 8100 free", not
      // "exit 1".
      const reason = text(ev.reason) || 'unknown';
      state.fatalMessage = text(ev.message) || `ace-train failed (${reason})`;
      job.error = state.fatalMessage;
      log(job, 'error', state.fatalMessage);
      break;
    }
    case 'done': {
      // Recorded only — finishJob() emits the terminal status after the engine
      // restart completes, so the UI never sees "done" with the engine still down.
      state.doneSeen = true;
      log(job, 'info',
        `ace-train finished — ${int(ev.epochsRun)} epoch(s), final loss ${flt(ev.finalLoss).toFixed(6)} (${int(ev.ms)} ms)`);
      break;
    }
    default:
      break;   // unknown type — ignore, never fatal
  }
}

/** How many songs the run will see. */
function countTensorFiles(dir: string): number {
  try {
    let n = 0;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (entry.isFile() && entry.name.toLowerCase().endsWith('.safetensors')) n++;
    }
    return n;
  } catch {
    return 0;
  }
}

/**
 * Decide which adapter serves once a run is done: queue calibration when it was
 * asked for and can run, otherwise the new run takes its album presets.
 */
export async function settleDitAdapter(
  job: TrainingJob, opts: ResolvedTrainDitOptions,
  refresh: typeof refreshPresetsForNewRun = refreshPresetsForNewRun,
  calibrate: (datasetId: string, o: LmCalibrateOptions) => Promise<{ id: string }> = async (datasetId, o) =>
    (await import('./labelingQueue.js')).startDitCalibrateJob(datasetId, o),
): Promise<void> {
  const asked = opts.calibrate && opts.stages.includes('export');
  // The eval conditions on the dataset's own codes, so without them the job can only fail.
  const run = asked && fs.existsSync(path.join(opts.tensorsDir, 'lm_codes.jsonl'));
  if (asked && !run) {
    log(job, 'warn', 'Calibration skipped: it needs lm_codes.jsonl, which Planner (LM) training on this preprocess variant makes. The new adapter is saved as usual.');
  }

  // Album presets follow the newest run automatically (Rob, 2026-07-29) —
  // UNLESS calibration is queued: it has the final say on which adapter
  // serves (calibrateRunner PRESET RULE), so a fresh-but-worse run must not
  // capture the preset first.
  if (!run) {
    const presetsTouched = refresh(opts.adapterDir, 'dit');
    if (presetsTouched) {
      pushLog(`[Training] train-dit job ${job.id}: ${presetsTouched} album preset(s) updated to the new run`);
    }
    return;
  }

  // Post-training DiT calibration — OPT-IN since 2026-08-13 (it was default
  // ON from 2026-08-11). Note the consequence above: with calibration off the
  // new run takes this artist's album presets outright, under the older
  // newest-run-wins rule, with no beat-the-previous guard. Same GPU lane, runs
  // after this job's finally has restarted the engine it needs.
  const cal = await calibrate(job.datasetId, {
    newRunDir: opts.adapterDir,
    oldRunDir: opts.initAdapter || '',
    variantKey: opts.variantKey,
    repoint: opts.calibrateRepoint,
  });
  pushLog(`[Training] train-dit job ${job.id}: calibration queued as job ${cal.id}`);
}

/** Names that look like a quantized GGUF (Q4_K_M, q8_0, IQ3_XXS, …). D20: a
 *  quantized layer cannot carry an activation gradient, so the engine refuses
 *  such a base at mirror time — after the engine has already been stopped. */
const QUANTIZED_NAME_RE = /(^|[^a-z])(i?q\d)/i;

export async function runTrainDitJob(job: TrainingJob): Promise<void> {
  if (isCancelled(job)) return;

  const opts = job.opts as ResolvedTrainDitOptions;

  try {
    const ds = getDataset(job.datasetId);
    if (!ds) { finishJob(job, 'failed', 'Dataset not found'); return; }

    job.status = 'running';
    job.startedAt = Date.now();
    job.phase = opts.stages[0] ?? 'train';
    emitJob(job);

    const exe = aceTrainExe();
    if (!exe) throw new Error('ace-train was not found next to ace-server — rebuild the engine');

    // ── 1. output dir ────────────────────────────────────────────────────
    // Created up front so a permission problem fails before the engine is
    // stopped rather than after.
    fs.mkdirSync(path.dirname(opts.adapterDir), { recursive: true });
    fs.mkdirSync(opts.adapterDir, { recursive: true });

    const songCount = countTensorFiles(opts.tensorsDir);
    if (songCount > 0) job.total = songCount;
    emitProgress(job);

    // D20 guard: BF16/F16/F32 bases only. Tested POSITIVELY for a quantization
    // token rather than negatively for "bf16" — unlike the LM sizes, DiT bases
    // here carry free-form names (…-turbo-xl-thirds-BF16, scragvae, …) and a
    // legitimate F32 base would otherwise warn on every run.
    if (opts.ditModel && QUANTIZED_NAME_RE.test(opts.ditModel)) {
      log(job, 'warn',
        `${opts.ditModel} looks like a quantized base — the DiT trainer needs BF16, F16 or F32`);
    }

    // ── 2. checkpoint previews (aceDitPreview.ts) ─────────────────────────
    // YuE2's rule: render alongside training when the card holds both,
    // otherwise pause the trainer at each preview step (exit 3), bring the
    // engine back for the render and resume exactly (dit-pause.h).
    const preview = opts.stages.includes('train') ? opts.preview : undefined;
    let parallel = false;
    let prompt: AceDitPreviewPrompt | undefined;
    if (preview) {
      if (preview.parallel) {
        const vramMB = selectedGpuMemoryMB();
        parallel = vramMB !== null && vramMB >= ACE_PARALLEL_PREVIEW_MIN_VRAM_MB;
        if (!parallel) {
          log(job, 'info', `Previews will pause training: rendering alongside it needs ${ACE_PARALLEL_PREVIEW_MIN_VRAM_MB / 1024} GB of VRAM, this card has ${vramMB === null ? 'an unknown amount' : `${(vramMB / 1024).toFixed(0)} GB`}`);
        }
      }
      try {
        const samples = await buildSamples(ds);
        prompt = ensureAceDitRunPrompt(opts.adapterDir, () => resolveAceDitPreviewPrompt(ds, samples, preview));
        log(job, 'info', `Preview prompt: caption from ${preview.caption ? 'the override' : `"${prompt.track ?? 'the dataset'}"`}; lyrics from ${prompt.lyricsFrom === 'lyric-studio' ? `Lyric Studio generation #${prompt.generationId}` : prompt.lyricsFrom === 'override' ? 'the override' : `"${prompt.track ?? 'the dataset'}"`}`);
      } catch (err: any) {
        log(job, 'warn', `No checkpoint previews: ${err?.message || err}`);
      }
    }
    const previewOn = !!(preview && prompt);
    const paramsFile = path.join(opts.adapterDir, '.params.json');
    const stateFile = path.join(opts.adapterDir, 'pause-state.bin');
    try { fs.unlinkSync(paramsFile); } catch { /* none */ }
    const pace: TrainDitPace = { every: preview?.everySteps ?? 0, parallel, from: 0, rev: 0, paramsFile };
    if (previewOn) trainDitLivePace.set(job.id, pace);
    let previewChain: Promise<void> = Promise.resolve();
    const renderPoint = async (step: number, kind: AceDitPreviewKind, adapterDir: string | null, savedEpoch?: number): Promise<void> => {
      if (!preview || !prompt || isCancelled(job)) return;
      log(job, 'info', `Rendering the ${kind === 'base' ? 'base model' : kind === 'final' ? 'final adapter' : `step ${step}`} preview (${preview.seconds} s, ${preview.takes} take${preview.takes > 1 ? 's' : ''})`);
      try {
        const recs = await runOnGpuLane(() => renderAceDitPreview({
          runDir: opts.adapterDir, step, kind, ditModel: opts.ditPath ? path.basename(opts.ditPath) : opts.ditModel, adapterDir, prompt: prompt!,
          seconds: preview.seconds, seeds: aceDitPreviewSeeds(preview.seed, preview.takes), savedEpoch, signal: job.controller.signal,
        }), { label: 'ACE checkpoint preview' });
        const failed = recs.filter(r => r.status === 'failed');
        if (failed.length) log(job, 'warn', `Preview at step ${step} failed; training goes on: ${failed[0].error}`);
        else log(job, 'info', `Preview at step ${step} rendered in ${((recs.reduce((t, r) => t + (r.renderMs ?? 0), 0)) / 1000).toFixed(1)} s`);
      } catch (err: any) {
        log(job, 'warn', `Preview at step ${step} failed; training goes on: ${err?.message || err}`);
      }
    };

    // ── 3. engine handoff ────────────────────────────────────────────────
    let stopped = false;
    let engineExited = true;
    const stopEngine = opts.stopEngine && !parallel;
    // The untrained base, once, while the engine is still up.
    if (previewOn && preview!.baseline && !aceDitPreviewDone(opts.adapterDir, 0, 'base')) {
      job.phase = 'preview'; emitProgress(job);
      await renderPoint(0, 'base', null);
      if (isCancelled(job)) return;
    }
    // NOT gated on getAceProcess() being non-null: a crashed engine leaves a
    // respawn scheduled 3 s out, and suspendEngines() is what cancels it. Skipping
    // the call would let that timer spawn an engine into the middle of the job
    // and compete for VRAM — which for DiT training is worse than for anything
    // else, because ace-train solves its crop length and trained depth against
    // the free VRAM it measures while the card is empty (§3.7). With no live
    // child the stop is a cheap no-op.
    if (stopEngine) {
      job.phase = 'engine-stop';
      emitProgress(job);
      log(job, 'info', 'Stopping the engine to free VRAM…');
      engineExited = await suspendEngines('Paused for DiT training');
      stopped = true;
    }

    let savedEpoch = 0;
    let lastStep = 0;
    try {
      // Checked INSIDE the try so the `finally` still restores the engine.
      if (!engineExited) {
        throw new Error('The engine did not shut down — DiT training needs its VRAM. Restart the app and try again.');
      }
      let resumeState: string | undefined;
      for (;;) {
        if (isCancelled(job)) return;
        const pauseAt = previewOn && !parallel && pace.every > 0 ? pace.from + pace.every : 0;
        const args = buildTrainDitArgs({ opts, modelsDir: config.aceServer.models, segment: previewOn ? {
          resumeState, pauseAt, checkpointEvery: parallel ? pace.every : 0, paramsFile, paramsRev: pace.rev,
        } : undefined });

        // ── 4. spawn + relay ─────────────────────────────────────────────
        job.phase = 'loading-models';
        emitProgress(job);
        pushLog(`[Training] train-dit job ${job.id}: ace-train ${opts.adapterType} r${opts.rank} → ${opts.adapterDir}${resumeState ? ` (resumed at step ${pace.from})` : ''}`);

        const child = spawn(exe, args, { windowsHide: true, env: buildGpuEnv().env });
        trainerLine(job, `$ ${exe} ${args.join(' ')}`);
        job.child = child;

        const stderrTail: string[] = [];
        const state: RelayState = { fatalMessage: '', doneSeen: false, priorEpochs: 0, pausedAt: 0, savedEpoch: 0, lastStep: 0 };
        if (parallel && previewOn) {
          state.onCheckpoint = (step, dir) => { previewChain = previewChain.then(() => renderPoint(step, 'step', dir)); };
        }
        const watchdog = trainerWatchdog(() => {
          log(job, 'error', `DiT training printed nothing for ${TRAINER_IDLE_MS / 60_000} min. Stopping the trainer.`);
          killJobChild(job);
        });
        const rlErr = readline.createInterface({ input: child.stderr! });
        rlErr.on('line', raw => {
          const line = raw.trim();
          if (!line) return;
          watchdog.line(line);
          trainerLine(job, line);
          state.priorEpochs = parseResumeEpoch(line) || state.priorEpochs;
          stderrTail.push(line);
          if (stderrTail.length > 30) stderrTail.shift();
        });

        const rl = readline.createInterface({ input: child.stdout! });
        rl.on('line', (line) => {
          watchdog.line(line);
          trainerLine(job, line);
          try {
            const ev = JSON.parse(line) as Record<string, unknown>;
            if (ev && typeof ev === 'object') relay(job, ev, state);
          } catch { /* non-JSON noise */ }
        });

        const code: number | null = await new Promise<number | null>((resolve, reject) => {
          child.on('error', err => reject(new Error(`Failed to launch ace-train: ${err.message}`)));
          child.on('close', (c, signal) => resolve(signal ? null : c));
        }).finally(() => {
          watchdog.stop();
          rlErr.close();
          try { rl.close(); } catch { /* already closed */ }
          job.child = undefined;
        });

        if (isCancelled(job)) return;
        if (watchdog.expired) {
          // Checked BEFORE the exit-code branch: a killed child yields code null,
          // which would otherwise surface as "ace-train exited with code null".
          // Every finished epoch is already exported (§3.5.3), so the partial
          // adapter survives this.
          throw new Error(
            `DiT training printed nothing for ${TRAINER_IDLE_MS / 60_000} min and was stopped` +
            (stderrTail.length ? `: ${stderrTail.slice(-3).join(' | ')}` : ''));
        }
        if (state.savedEpoch) savedEpoch = state.savedEpoch;
        if (state.lastStep) lastStep = state.lastStep;
        // Exit 3 with a pause event: the trainer saved its state for a preview.
        if (code === 3 && state.pausedAt > 0 && !state.fatalMessage) {
          job.phase = 'preview';
          emitProgress(job);
          const t0 = Date.now();
          if (stopped) {
            log(job, 'info', 'Restarting the engine for the preview…');
            if (!await resumeEngines()) log(job, 'warn', 'Engine did not answer /health within 90 s; the preview may fail');
          }
          await renderPoint(state.pausedAt, 'step', path.join(opts.adapterDir, 'checkpoints', `step-${state.pausedAt}`));
          if (stopped) {
            job.phase = 'engine-stop';
            emitProgress(job);
            if (!await suspendEngines('Paused for DiT training')) {
              throw new Error('The engine did not shut down after a preview — DiT training needs its VRAM. Restart the app and resume.');
            }
          }
          log(job, 'info', `That preview paused training for ${((Date.now() - t0) / 1000).toFixed(1)} s`);
          resumeState = stateFile;
          pace.from = state.pausedAt;
          continue;
        }
        if (code !== 0) {
          throw new Error(state.fatalMessage
            || `ace-train exited with code ${code === null ? 'null (killed)' : code}: ${stderrTail.slice(-5).join(' | ')}`);
        }
        // A structured `fatal` with a zero exit code should not happen, but if it
        // does the reason is the truth and the exit code is the bug.
        if (state.fatalMessage) throw new Error(state.fatalMessage);
        break;
      }
      try { fs.unlinkSync(stateFile); } catch { /* a run that never paused has none */ }
      if (parallel) { job.phase = 'preview'; emitProgress(job); await previewChain; }
      // ── 4. post-check ──────────────────────────────────────────────────
      // LoRA: adapter_config.json is as load-bearing as the weights — without it
      // the engine silently degrades the alpha/rank scale to 1.0 with only a
      // warning (D19), so "wrote the tensors but not the config" is a failure,
      // not a partial success.
      // LoKR: the exporter writes lokr_weights.safetensors and deliberately NO
      // adapter_config.json (that is PEFT-only; alpha rides per-module tensors +
      // __metadata__.lokr_config — lokr-dit-training plan §2.4). Demanding the
      // PEFT pair here failed every successful LoKR job.
      if (opts.stages.includes('export')) {
        const wrote = opts.adapterType === 'lokr'
          ? fs.existsSync(path.join(opts.adapterDir, 'lokr_weights.safetensors'))
          : fs.existsSync(path.join(opts.adapterDir, 'adapter_model.safetensors'))
            && fs.existsSync(path.join(opts.adapterDir, 'adapter_config.json'));
        if (!wrote) {
          throw new Error('ace-train finished but wrote no adapter');
        }
      }
    } finally {
      trainDitLivePace.delete(job.id);
      // ── 5. ALWAYS restore the engine — success, failure, cancel, timeout ─
      if (stopped) {
        job.phase = 'engine-restart';
        emitProgress(job);
        log(job, 'info', 'Restarting the engine…');
        // On a cancel the SSE stream is already closed (cancelJob emits the
        // terminal status and endStream()s synchronously), so everything from
        // here on is written to a job nobody is listening to. Mirror it into the
        // app log or the up-to-90 s restart happens completely invisibly.
        pushLog(`[Training] train-dit job ${job.id}: restarting the engine…`);
        const back = await resumeEngines();
        if (!back) {
          log(job, 'warn',
            'Engine did not answer /health within 90 s — restart the app if generation fails');
          pushLog(`[Training] train-dit job ${job.id}: engine did not answer /health within 90 s`);
        } else {
          pushLog(`[Training] train-dit job ${job.id}: engine is back up`);
        }
      }
    }

    // The adapter the run ships (its best epoch, not its last step), once the
    // engine is back. A failed render loses nothing: the adapter is on disk.
    if (previewOn && opts.stages.includes('export') && !isCancelled(job)) {
      job.phase = 'preview';
      emitProgress(job);
      await renderPoint(lastStep, 'final', opts.adapterDir, savedEpoch || undefined);
      if (isCancelled(job)) return;
    }

    await settleDitAdapter(job, opts);

    pushLog(`[Training] train-dit job ${job.id} finished — adapter at ${opts.adapterDir}`);
    finishJob(job, 'done');
  } catch (err: any) {
    if (isCancelled(job)) return;
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[Training] train-dit job ${job.id} FAILED — ${message}`);
    finishJob(job, 'failed', message);
  }
}
