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
//  - Target mode tests every save against its written score (flashFollowCheck.ts). Two misses in a row stop
//    the LM, and the DiT with it. With `ditScoreStop` off the DiT trains to its own stop by itself, and every saved
//    step is heard with it.

import fs from 'node:fs';
import path from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { execFile } from 'node:child_process';
// @ts-expect-error The eval tool is untyped ESM. The release bundle includes these pure functions.
import * as abcEval from '../../../../tools/flash-abc-eval/features.mjs';
import { config } from '../../config.js';
import { buildGpuEnv, selectedGpuFreeMB } from '../gpuDevices.js';
import { FLASH_DEFAULT_LATENT_ENCODER, FLASH_RERANK_STRENGTH, flashPreparationNeeded, type FlashPassPreset, type FlashDitTarget, type FlashPlanMeterPoint, type FlashPrepareRequest, type FlashPreviewOptions, type FlashRecipe, type FlashFollowMark, type FlashScoreStopBlock } from '../../contracts/flashTraining.js';
import { MELODY, longestShared, type MelodyVoice } from '../backends/flash/abcCopy.js';
import { flashBackend, flashLmScore } from '../backends/flash/index.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { getDataset, listDatasets } from './datasetsRepo.js';
import { buildSamples } from './datasetScan.js';
import { datasetDir } from './paths.js';
import {
  buildFlashPrepareArgs, buildFlashRerankArgs, buildFlashTrainArgs, chooseFlashPlanRung, flashAdapterFile, flashCorpusDir, flashJointDitResumeProblem, flashPlanRecipe, flashStateFile, missingFlashPrepareModels, nextFlashPause,
  FLASH_STOCK_LM, flashTrainingLms, resolveFlashTrainModels, flashLatentEncoders, flashRegistryPath, flashDitRunDir, resolveFlashDitModel, resolveFlashRecipe, flashStepStats,
} from './flashTrain.js';
import { relayFlashDitStep, runFlashDitStage } from './flashDitRunner.js';
import { flashDitTargetAt, parseFlashDitLog } from './flashDitPlateau.js';
import { flashFollowResult, flashFollowStops } from './flashFollow.js';
import { checkFlashStep, flashFollowProblem, followSongs, guardedFlashSong } from './flashFollowCheck.js';
import { flashPrepared, flashUsableSamples, missingFlashSheetModels, updateFlashCorpusScores, flashScoredTrainingSongs, mergeFlashCorpusScores, saveFlashTrainingScores, readFlashCorpusTrigger, writeFlashDatasetJson, writeFlashSource, writeFlashSheetManifest, saveFlashSheetSidecars } from './flashPrepare.js';
import { buildYue2SheetArgs, missingYue2SheetModels, readYue2AbcStatus, seedAbcManifestFromSidecars } from './yue2Sheet.js';
import {
  fixedFlashSong, flashTakeDone, renderFlashTake, resolveFlashPreviewPrompt, savedFlashSong, saveFlashTake, writeFlashScores, type FlashPreviewSong, type FlashTake,
} from './flashPreview.js';
import {
  flashAdapterSteps, flashDitAdapterAt, flashMusicDir, flashPlanAdapter, flashStateSteps, lossAt, quarantineFlashFutureSteps, patchFlashManifest, readFlashLog, readFlashManifest, writeFlashManifest,
  type FlashPlanMeterPrompt, type FlashPlanPhase, type FlashPreviewPrompt, type FlashRunManifest,
} from './flashRuns.js';
import { plainDiskError } from './diskSpace.js';
import type { TrainingDatasetRow, TrainingSample } from './types.js';
import { datasetGenerationLyrics } from './yue2JointTrainRunner.js';
import { log, restartEngineForJob, runYue2AceTrain, stopEngineForJob, YUE2_IDLE_MS, type RelayState } from './yue2TrainRunner.js';
import { emitJob, emitProgress, finishJob, isCancelled, killJobChild, pushEvent, releaseJobCleanup, type TrainingJob } from './labelingQueue.js';

// ── prepare ──────────────────────────────────────────────────────────────

export type FlashPrepareJobOpts = FlashPrepareRequest;

/** `[flash-prepare] a01 12345 tokens (MERT …) 246.8 s audio in 9.1 s`, one per song. */
const RE_SONG = /^\[flash-prepare\]\s+(a\d+)\s+(\d+)\s+tokens/;
const RE_FATAL_PREPARE = /^\[flash-prepare\]\s+(?!a\d+\s+\d+\s+tokens)(.+)$/;
/** `[flash-rerank] a01 1500/6299 (song 1 of 13)` as it goes, `[flash-rerank] a01 6299 tokens, … (song 1 of 13 done)` per song. */
const RE_RERANK = /^\[flash-rerank\]\s+(a\d+)\s.*\(song (\d+) of (\d+)( done)?\)$/;
const RE_FATAL_RERANK = /^\[flash-rerank\]\s+(.*\bcannot\b.*|.*\bfailed\b.*)$/;

// ponytail: one measured pair (RTX 5090, three four-minute songs, model-written plans, MS2 latents): 11.7 GB
// peak together (lead sheets 7.2 GB, tokens 4.9 GB). 16 GB leaves room for longer songs; refit if one runs out.
const FLASH_PREPARE_SIDE_BY_SIDE_MB = 16 * 1024;

/** TF32 off, as MERT and the head were gated; the tool refuses to run otherwise. */
const gpuEnv = (gpuUuid?: string) => ({ ...buildGpuEnv(process.env, gpuUuid).env, NVIDIA_TF32_OVERRIDE: '0' });

async function withFlashPrepareDir<T>(ds: TrainingDatasetRow, use: (dir: string) => Promise<T>): Promise<T> {
  fs.mkdirSync(datasetDir(ds.slug), { recursive: true });
  const dir = fs.mkdtempSync(path.join(datasetDir(ds.slug), 'flash-prepare-'));
  try {
    return await use(dir);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

async function transcribeFlashSheets(job: TrainingJob, ds: TrainingDatasetRow, sheet: ReturnType<typeof writeFlashSheetManifest>,
  gpuUuid: string | undefined, progress: (done: number, total: number) => void): Promise<void> {
  seedAbcManifestFromSidecars(sheet.file);
  log(job, 'info', `Lead sheets: transcribing ${sheet.count} song(s) without a score.`);
  const state: RelayState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: 0 };
  try {
    const run = runYue2AceTrain(job, 'yue2-sheet', buildYue2SheetArgs({ manifest: sheet.file, only: '', force: false, fast: false, datasetSlug: ds.slug }),
      YUE2_IDLE_MS, () => {
        const result = readYue2AbcStatus(sheet.file);
        if (!result) return 'Lead-sheet manifest could not be read';
        return result.sourcesWithAbc + result.sourcesWithError > 0 ? null : 'Lead-sheet transcription produced no scores or notation errors';
      }, line => {
        const m = /^\[yue2-sheet\]\s+(\d+)\/(\d+)\s+(ok|error|FAIL)\b\s*(.*)$/.exec(line);
        if (!m) return;
        if (m[3] === 'FAIL') job.failed++;
        progress(Number(m[1]), Number(m[2]));
        log(job, m[3] === 'FAIL' ? 'error' : 'info', `Lead sheet ${m[1]}/${m[2]}: ${m[4].trim()} (${m[3]})`);
      }, state, gpuEnv(gpuUuid), 'held');
    // Keep the score phase visible while the transcriber loads and reads its first track.
    progress(0, sheet.count);
    await run;
  } finally {
    saveFlashSheetSidecars(sheet.file);
  }
}

/** The base Flash LM re-ranks the tokens of the corpus in `dir`, whose manifest already has every score.
 *  Its own process, with TF32 as the GPU has it: only MERT and the head need it off. */
async function rerankFlashCorpus(job: TrainingJob, dir: string, lm: string, songs: number, gpuUuid?: string): Promise<void> {
  log(job, 'info', `Re-ranking the music tokens of ${songs} song(s) with the base Flash LM (strength ${FLASH_RERANK_STRENGTH}).`);
  const progress = (done: number) => { job.phase = 'reranking'; job.done = done; job.total = songs; emitProgress(job); };
  const run = runYue2AceTrain(job, 'flash-prepare', buildFlashRerankArgs({ lm, corpus: dir }), YUE2_IDLE_MS, () => null, (line, s) => {
    let m: RegExpExecArray | null;
    if ((m = RE_RERANK.exec(line))) {
      job.currentSampleId = m[1];
      progress(m[4] ? Number(m[2]) : Number(m[2]) - 1);
      if (m[4]) log(job, 'info', line.replace('[flash-rerank] ', ''));
    } else if ((m = RE_FATAL_RERANK.exec(line))) s.fatalMessage ||= m[1];
  }, { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: 0 }, buildGpuEnv(process.env, gpuUuid).env, 'held', [0], false);
  // The pass shows as started while the LM loads.
  job.currentSampleId = null; progress(0);
  await run;
}

const missingSheetMessage = (files: string[]) => `SheetSage2 is not installed. Install it from Models (${files.join(', ')}).`;

async function prepareFlashCorpus(job: TrainingJob, ds: TrainingDatasetRow, opts: FlashPrepareJobOpts,
  scoreMode: 'manual' | 'auto' | 'off', keepScoresOnCancel = false): Promise<string | undefined> {
  const st: RelayState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: 0 };
  const models = resolveFlashTrainModels();
  const missing = missingFlashPrepareModels(models);
  if (missing.length) throw new Error(`Flash training models are missing: ${missing.join(', ')}`);
  if (opts.latentEncoderId && !flashLatentEncoders().some(e => e.id === opts.latentEncoderId && e.installed)) throw new Error('Selected Flash latent encoder is not installed');
  if (opts.latentEncoderId === FLASH_DEFAULT_LATENT_ENCODER && !models.decoder) throw new Error('MS2 needs the Flash decoder, install flash-decoder-f16');
  // The stock LM when it is installed, whichever one trains: one corpus serves every training LM.
  const rerankLm = opts.rerank ? flashTrainingLms()[0]?.file : undefined;
  if (opts.rerank && !rerankLm) throw new Error('Re-ranking the music tokens needs a Flash LM. Install one from Models.');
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
  const trigger = ds.customTag.trim();
  let list: ReturnType<typeof writeFlashDatasetJson> | undefined;
  let scoreProblem: string | undefined;
  const stopped = () => isCancelled(job) || job.status === 'failed';
  await withFlashPrepareDir(ds, async scratch => {
    const manifest = scoreMode === 'off' ? undefined : writeFlashSheetManifest(scratch, samples);
    const out = path.join(scratch, 'corpus');
    const missing = manifest?.count ? missingYue2SheetModels() : [];
    if (missing.length) {
      scoreProblem = missingSheetMessage(missing);
      if (scoreMode === 'manual') throw new Error(scoreProblem);
    }
    const sheet = missing.length ? undefined : manifest;
    if (manifest && !manifest.count) log(job, 'info', 'Lead sheets: every usable song already has a score.');

    // Count each pass once it starts, even when both run side by side.
    const p = { sheets: 0, sheetTotal: sheet?.count ?? 0, tokens: 0, tokenTotal: 0, sheetsOn: false, tokensOn: false, counted: { sheets: false, tokens: false } };
    const report = () => {
      job.phase = p.sheetsOn && p.tokensOn ? 'transcribing-encoding' : p.sheetsOn ? 'transcribing' : 'encoding';
      job.done = (p.counted.sheets ? p.sheets : 0) + (p.counted.tokens ? p.tokens : 0);
      job.total = (p.counted.sheets ? p.sheetTotal : 0) + (p.counted.tokens ? p.tokenTotal : 0);
      emitProgress(job);
    };
    const transcribe = async () => {
      if (!sheet?.count) return;
      p.sheetsOn = true; p.counted.sheets = true; report();
      try {
        await transcribeFlashSheets(job, ds, sheet, opts.gpuUuid, (done, total) => {
          p.sheets = done; p.sheetTotal = total;
          job.currentSampleId = null; report();
        });
      } catch (err) {
        if (scoreMode === 'manual') throw err;
        scoreProblem = err instanceof Error ? err.message : String(err);
        log(job, 'warn', `Writing ABC scores ended early. ${scoreProblem}`);
      } finally {
        p.sheetsOn = false;
      }
    };
    // dataset.json is written when this pass starts: after transcription in turn, before it side by side
    // (mergeFlashCorpusScores adds those scores afterwards).
    const encode = async (): Promise<void> => {
      list = writeFlashDatasetJson(ds.slug, samples, trigger);
      if (list.count === 0) throw new Error('The dataset has no usable track: each needs audio on disk and a caption');
      p.tokenTotal = list.count; p.tokensOn = true; p.counted.tokens = true; job.currentSampleId = null; report();
      log(job, 'info', `Turning ${list.count} track(s) into Flash tokens (MERT, then the token head).`);
      try {
        const run = runYue2AceTrain(job, 'flash-prepare', buildFlashPrepareArgs({ dataset: path.dirname(list.file), out, mert: models.mert, head: models.head, planLm,
          ...(opts.latentEncoderId ? { latent: { encoderId: opts.latentEncoderId, registry: flashRegistryPath(), models: config.aceServer.models, decoder: models.decoder || undefined } } : {}) }),
          YUE2_IDLE_MS, () => fs.existsSync(path.join(out, 'manifest.jsonl')) ? null : 'flash-prepare finished but wrote no manifest',
          (line, s) => {
            let m: RegExpExecArray | null;
            if ((m = RE_SONG.exec(line))) { p.tokens++; job.currentSampleId = m[1]; report(); log(job, 'info', line.replace('[flash-prepare] ', '')); return; }
            if ((m = RE_FATAL_PREPARE.exec(line)) && /(cannot|failed|refusing|not found|already exists|no usable)/i.test(m[1])) s.fatalMessage ||= m[1];
          }, st, gpuEnv(opts.gpuUuid), 'held', [0], false);  // no log sinks: the tool claims --out itself
        report();
        await run;
      } finally { p.tokensOn = false; }
    };

    job.status = 'running'; job.startedAt ??= Date.now(); emitJob(job);
    try {
      if (!await stopEngineForJob(job, 'flash-prepare')) throw new Error('The engine did not shut down. Restart the app and try again.');
      if (isCancelled(job)) return;
      const free = sheet?.count ? await selectedGpuFreeMB(opts.gpuUuid) : null;
      if (stopped()) return;
      if (free !== null && free >= FLASH_PREPARE_SIDE_BY_SIDE_MB) {
        log(job, 'info', `Lead sheets and music tokens run side by side (${(free / 1024).toFixed(1)} GB free).`);
        // A pass that fails stops the other: the job fails either way, and the card must not be left busy.
        let first: unknown;
        const stopOthers = (err: unknown) => { first ??= err; killJobChild(job); };
        await Promise.allSettled([transcribe().catch(stopOthers), encode().catch(stopOthers)]);
        if (first !== undefined) throw first;
      } else {
        if (free !== null) log(job, 'info', `Lead sheets first, then music tokens: ${(free / 1024).toFixed(1)} GB free, side by side needs ${FLASH_PREPARE_SIDE_BY_SIDE_MB / 1024} GB.`);
        await transcribe();
        if (!stopped()) await encode();
      }
      if (!stopped() && list) {
        const merged = mergeFlashCorpusScores(ds.slug, samples, list.source, out);
        if (merged) log(job, 'info', `Added ${merged} new lead sheet(s) to the music tokens.`);
        if (rerankLm) await rerankFlashCorpus(job, out, rerankLm, list.count, opts.gpuUuid);
      }
      if (!stopped() && list) {
        // Without a transcriber pass that ran to its end, a later run that wants the scores still has them to write.
        writeFlashSource(ds.slug, list.source, trigger, !sheet || scoreProblem !== undefined, out);
        const corpus = flashCorpusDir(ds.slug);
        const previous = corpus + '-previous-' + randomUUID();
        const replacing = fs.existsSync(corpus);
        if (replacing) fs.renameSync(corpus, previous);
        try {
          fs.renameSync(out, corpus);
        } catch (err) {
          if (replacing) fs.renameSync(previous, corpus);
          throw err;
        }
        if (replacing) fs.rmSync(previous, { recursive: true, force: true });
      } else if (isCancelled(job) && keepScoresOnCancel && sheet?.count) {
        updateFlashCorpusScores(ds.slug, samples, true);
      }
    } finally {
      await restartEngineForJob(job, 'flash-prepare');
    }
  });
  return scoreProblem;
}

async function prepareFlashScores(job: TrainingJob, ds: TrainingDatasetRow, samples: TrainingSample[],
  gpuUuid?: string): Promise<string | undefined> {
  return withFlashPrepareDir(ds, async scratch => {
    const sheet = writeFlashSheetManifest(scratch, samples);
    const missing = sheet.count ? missingYue2SheetModels() : [];
    if (missing.length) return missingSheetMessage(missing);
    if (!sheet.count) {
      updateFlashCorpusScores(ds.slug, samples, false);
      return;
    }
    let scoreProblem: string | undefined;
    try {
      if (!await stopEngineForJob(job, 'flash-prepare')) throw new Error('The engine did not shut down. Restart the app and try again.');
      if (isCancelled(job)) return;
      const report = (done: number, total: number) => {
        job.phase = 'transcribing'; job.done = done; job.total = total;
        emitProgress(job);
      };
      try {
        await transcribeFlashSheets(job, ds, sheet, gpuUuid, report);
      } catch (err) {
        scoreProblem = err instanceof Error ? err.message : String(err);
        log(job, 'warn', `Writing ABC scores ended early. ${scoreProblem}`);
      } finally {
        const merged = updateFlashCorpusScores(ds.slug, samples, isCancelled(job) || scoreProblem !== undefined);
        if (merged) log(job, 'info', `Added ${merged} new lead sheet(s) to the prepared corpus.`);
      }
    } finally {
      await restartEngineForJob(job, 'flash-prepare');
    }
    return scoreProblem;
  });
}

export async function runFlashPrepareJob(job: TrainingJob): Promise<void> {
  job.cleanupPending = true;
  try {
    const ds = getDataset(job.datasetId);
    if (!ds) throw new Error('Dataset not found');
    await prepareFlashCorpus(job, ds, (job.opts ?? {}) as FlashPrepareJobOpts, 'manual');
    if (job.status !== 'failed') finishJob(job, 'done');
  } catch (err) {
    if (!isCancelled(job)) finishJob(job, 'failed', err instanceof Error ? err.message : String(err));
  } finally {
    releaseJobCleanup(job);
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
  fresh?: { recipe: Record<string, unknown>; prepare: FlashPrepareJobOpts; batch: boolean; passPreset?: FlashPassPreset };
}

async function prepareFlashTraining(job: TrainingJob, opts: FlashTrainJobOpts): Promise<void> {
  const fresh = opts.fresh;
  if (opts.resume || !fresh) return;
  job.status = 'running'; job.startedAt ??= Date.now(); emitJob(job);
  const ds = getDataset(job.datasetId);
  if (!ds) throw new Error('Dataset not found');
  const samples = await buildSamples(ds);
  if (isCancelled(job)) return;
  if (!flashUsableSamples(samples).length) throw new Error('The dataset has no usable track. Each track needs audio on disk and a caption.');
  let prepared = flashPrepared(ds.slug, samples, ds.customTag);
  const wantsPlan = (fresh.recipe.planScore as FlashRecipe['planScore'])?.enabled === true;
  // Nothing to write the missing scores with: preparing again would not add any.
  const noSheet = wantsPlan ? missingFlashSheetModels(samples) : [];
  const need = flashPreparationNeeded(prepared, !!opts.manifest.dit, wantsPlan && !noSheet.length, fresh.prepare.rerank === true);
  const scoreProblem = need === 'full'
    // A stopped pass must not add scores to a re-ranked corpus: its tokens were picked without them.
    ? await prepareFlashCorpus(job, ds, fresh.prepare, wantsPlan ? 'auto' : 'off', !!prepared && !prepared.stale && !prepared.rerank)
    : need === 'scores' ? await prepareFlashScores(job, ds, samples, opts.gpuUuid)
    : noSheet.length ? missingSheetMessage(noSheet) : undefined;
  if (isCancelled(job)) return;
  if (need) prepared = flashPrepared(ds.slug, await buildSamples(ds), ds.customTag);
  if (!prepared || prepared.stale) throw new Error('The dataset changed during Prepare. Start training again to prepare the updated tracks.');
  const dit = opts.manifest.dit;
  if (dit && !prepared.latentEncoderId) throw new Error('Prepare did not produce usable DiT latents for every track.');
  const scored = (recipe: Pick<FlashRecipe, 'holdout' | 'window'>) => flashScoredTrainingSongs(flashCorpusDir(ds.slug), recipe);
  let input = fresh.recipe;
  const scoreFailure = wantsPlan && (!prepared.hasAbc || !scored(resolveFlashRecipe(input, prepared, scored, fresh.passPreset))) &&
    (!prepared.hasAbc ? ['No usable ABC scores were written.', scoreProblem].filter(Boolean).join(' ') : 'No usable ABC score is available outside the hold-out.');
  if (scoreFailure) {
    if (!fresh.batch) throw new Error(`Plan & score cannot start. ${scoreFailure}`);
    log(job, 'warn', `Training without Plan & score. ${scoreFailure}`);
    input = { ...input, planScore: { enabled: false } };
  }
  opts.manifest = { ...opts.manifest, recipe: resolveFlashRecipe(input, prepared, scored, fresh.passPreset),
    ...(dit ? { dit: { ...dit, encoderId: prepared.latentEncoderId! } } : {}) };
}

interface FlashState extends RelayState {
  loaded: boolean;
  pausedAt: number;
  resumeState: string;
  cancelledAt: number;
  jointOutputError?: string;
}

const FOLLOW_TEXT: Record<FlashFollowMark, string> = {
  follows: 'follows the score', partly: 'partly follows the score', loses: 'loses the tune', unknown: 'could not be judged',
};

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

/** Keep an interrupted folder if the trainer had yet to commit its first checkpoint. */
function preserveUncheckpointedFlashStage(dir: string): void {
  if (fs.existsSync(dir)) fs.renameSync(dir, dir + '.interrupted-' + randomUUID());
}

type AbcProfile = Partial<Record<MelodyVoice | 'chd', Record<string, number[]> | null>>;
type AbcFeatures = AbcProfile & { tokens: Record<MelodyVoice, string[]> };
const { features, profile, llr } = abcEval as {
  features(abc: string): AbcFeatures;
  profile(rows: readonly AbcProfile[]): AbcProfile;
  llr(song: AbcFeatures, own: AbcProfile, others: AbcProfile): number;
};

interface PlanCorpusSong {
  id: string;
  caption: string;
  lyrics?: string;
  abc?: string;
  plan_bpm?: string | number;
}

const readPlanSongs = (manifest: string): PlanCorpusSong[] => manifest.trim().split(/\r?\n/).map(line => JSON.parse(line));

function planSongFeatures(abc: string | undefined): AbcFeatures | undefined {
  if (abc) {
    try { return features(abc); } catch { /* unreadable score */ }
  }
  return undefined;
}

/** Use the eval tool's contrast set where available, or pool the other prepared artists. */
function flashPlanContrast(ds: TrainingDatasetRow): AbcProfile {
  const artistKey = (d: { artistName?: string; defaultArtist: string; slug: string }) =>
    (d.artistName || d.defaultArtist || d.slug.split('_')[0]).toLowerCase().replace(/[^a-z0-9]/g, '');
  const file = path.join(config.training.dir, 'flash-abc-contrast.json');
  if (fs.existsSync(file)) {
    const { albums } = JSON.parse(fs.readFileSync(file, 'utf8')) as { albums: Array<{ slug: string; artist: string; songs: AbcProfile[] }> };
    const artist = albums.find(a => a.slug === ds.slug)?.artist ?? artistKey(ds);
    const songs = albums.filter(a => a.slug !== ds.slug && a.artist !== artist).flatMap(a => a.songs);
    if (songs.length) return profile(songs);
  }
  const artist = artistKey(ds);
  return profile(listDatasets().filter(a => a.id !== ds.id && artistKey(a) !== artist).flatMap(a => {
    const manifest = path.join(flashCorpusDir(a.slug), 'manifest.jsonl');
    if (!fs.existsSync(manifest)) return [];
    return readPlanSongs(fs.readFileSync(manifest, 'utf8')).flatMap(song => {
      const f = planSongFeatures(song.abc);
      return f ? [f] : [];
    });
  }));
}

const FLASH_PLAN_METER_SEEDS = [1000, 1001];

function flashPlanMeter(corpus: string, planDir: string, ds: TrainingDatasetRow, prior: FlashPlanPhase['target']) {
  const manifest = fs.readFileSync(path.join(corpus, 'manifest.jsonl'), 'utf8');
  const songs = readPlanSongs(manifest);
  const split = JSON.parse(fs.readFileSync(path.join(planDir, 'songs.json'), 'utf8')) as { train: string[]; holdout: string[] };
  const scored = songs.flatMap(song => {
    const f = planSongFeatures(song.abc);
    return f ? [{ id: song.id, f }] : [];
  });
  const contrast = flashPlanContrast(ds);
  if (!Object.keys(contrast).length) throw new Error('Flash target needs ABC scores from another artist for comparison');
  const trained = new Set(split.train);
  const training = scored.filter(s => trained.has(s.id)).map(s => s.f.tokens);
  if (!training.length) throw new Error('Flash target needs readable training scores for the copy guard');
  const tempos = songs.map(s => Number(s.plan_bpm)).filter(n => Number.isFinite(n) && n > 0).sort((a, b) => a - b);
  if (!tempos.length) throw new Error('Flash target needs reference tempos in the prepared album');
  const bpm = tempos[Math.floor(tempos.length / 2)];
  const signature = createHash('sha256').update(manifest).update(JSON.stringify({ split, contrast })).digest('hex');
  if (prior && prior.reference.signature !== signature) throw new Error('Flash target references changed. Restore the original corpus and contrast set to resume');

  const heldOut = split.holdout.flatMap(id => songs.find(song => song.id === id) ?? []).filter(song => song.caption).slice(0, 3);
  const prompts: FlashPlanMeterPrompt[] = prior?.reference.prompts ?? heldOut.map(s => ({ songId: s.id, caption: s.caption, lyrics: s.lyrics ?? '' }));
  if (!prior) {
    const lyrics = datasetGenerationLyrics(ds)?.lyrics;
    const source = heldOut[0] ?? songs.find(s => s.caption);
    if (lyrics && source) prompts.push({ songId: source.id, caption: source.caption, lyrics });
  }
  if (!prompts.length) throw new Error('Flash target needs a held-out song or Lyric Studio lyrics');
  const cases = prompts.flatMap(prompt => {
    const own = profile(scored.filter(s => s.id !== prompt.songId).map(s => s.f));
    if (!Object.keys(own).length) throw new Error('Flash target needs a scored reference song besides the prompt');
    return FLASH_PLAN_METER_SEEDS.map(seed => ({ prompt, own, seed }));
  });
  return { signature, prompts, cases, contrast, training, bpm };
}

async function measureFlashPlan(job: TrainingJob, meter: ReturnType<typeof flashPlanMeter>, lm: string, depth: number, adapter?: string) {
  const signal = job.controller.signal;
  return runOnGpuLane(async () => {
    signal.throwIfAborted();
    await evictOtherFamilies('flash');
    const scores: number[] = [];
    let guard = 0, eligible = true;
    const written = await writeFlashScores(lm, depth, meter.cases, adapter, signal);
    for (const [index, { own }] of meter.cases.entries()) {
      const plan = written[index];
      const f = planSongFeatures(plan?.abc);
      scores.push(f && (f.voc || f.ins) ? llr(f, own, meter.contrast) : NaN);
      if (adapter && f) for (const song of meter.training) for (const v of MELODY) {
        guard = Math.max(guard, longestShared(f.tokens[v], song[v]));
      }
      const bpm = Number(plan?.bpm);
      const octaves = Math.log2(bpm / meter.bpm);
      // Treat half/double time alike. Within a quarter octave of the album's median tempo.
      eligible &&= !!plan?.keyscale && !!plan.timesignature && Number.isFinite(octaves)
        && Math.abs(octaves - Math.round(octaves)) <= 0.25;
    }
    return { scores, guard, eligible };
  }, { label: 'flash plan target evaluation', family: 'flash', priority: 'training-preview' });
}

/** Relay Plan and score losses independently of Music's step series. */
export function relayFlashPlanStep(job: TrainingJob, event: Record<string, unknown>, total: number): boolean {
  const step = Number(event.step), loss = Number(event.loss);
  if (!Number.isFinite(step) || !Number.isFinite(loss) || (event.stage !== 'plan' && event.stage !== 'score')) return false;
  job.done = step;
  pushEvent(job, { type: 'metric', metric: 'step', ts: Date.now(), step, totalSteps: total,
    loss, mode: event.stage === 'plan' ? 'flash-plan' : 'flash-plan-score',
    lr: Number(event.lr), stepMs: Number(event.step_ms), ...flashStepStats(event) });
  emitProgress(job);
  return true;
}

function flashPlanMeterPoint(step: number, measured: Awaited<ReturnType<typeof measureFlashPlan>>, base: number[]): FlashPlanMeterPoint {
  const pairs = measured.scores.map((score, i) => score - base[i]);
  if (pairs.length !== base.length || !pairs.every(Number.isFinite)) {
    return { step, score: null, se: null, guard: measured.guard, eligible: false };
  }
  const score = pairs.reduce((sum, x) => sum + x, 0) / pairs.length;
  const se = Math.sqrt(pairs.reduce((sum, x) => sum + (x - score) ** 2, 0) / (pairs.length * (pairs.length - 1)));
  return { step, score, se, guard: measured.guard, eligible: measured.eligible };
}

export async function runFlashTrainJob(job: TrainingJob): Promise<void> {
  const opts = job.opts as FlashTrainJobOpts | undefined;
  if (!opts?.runDir || !opts.manifest) { finishJob(job, 'failed', 'flash-train job is missing its run'); return; }
  if (opts.fresh && !opts.resume) {
    job.cleanupPending = true;
    try {
      await prepareFlashTraining(job, opts);
      if (isCancelled(job) || job.status === 'failed') { releaseJobCleanup(job); return; }
    } catch (err) {
      if (!isCancelled(job)) finishJob(job, 'failed', err instanceof Error ? err.message : String(err));
      releaseJobCleanup(job);
      return;
    }
  }
  const dir = opts.runDir;
  let manifest = opts.manifest;
  const twoPhase = !!manifest.phases || (!opts.resume && manifest.recipe.planScore?.enabled === true);
  const musicDir = flashMusicDir(dir, twoPhase);
  let ownsRun = opts.resume;
  const planDir = path.join(dir, 'plan');
  let planAdapter: string | undefined;
  let trainerDir = musicDir;
  const lm = opts.manifest.lm || FLASH_STOCK_LM;
  const preview: FlashPreviewOptions = opts.manifest.preview;
  const dit = opts.manifest.dit;
  /** The save the score test stopped the LM at, while the DiT may still have training left. */
  let lmStop = opts.manifest.lmStop;
  /** The DiT stopped there too, short of its own stop. */
  let ditWithLm = dit?.withLm;
  /** Resuming a run the score test stopped, with nothing left to finish: the LM trains on to its budget, untested.
   *  A DiT that stopped with the LM trains on too, or with `ditScoreStop` now off finishes by itself first. */
  const goesOn = opts.resume && lmStop !== undefined
    && (!dit || (dit.withLm !== undefined ? opts.manifest.recipe.ditScoreStop === true : dit.state === 'finished'));
  /** The DiT trains, or finished, by itself after such a stop. It is ahead of the LM, so the two never train side by side again. */
  const apart = opts.resume && !!dit && (dit.alone !== undefined || (lmStop !== undefined && !goesOn));
  if (goesOn) lmStop = ditWithLm = undefined;
  const recipe: FlashRecipe = goesOn ? { ...opts.manifest.recipe, scoreStop: false } : opts.manifest.recipe;
  const joint = dit?.mode === 'together' && !apart;
  const independent = !!dit && !joint && !apart;
  const ditDir = dit ? flashDitRunDir(opts.run) : undefined;
  /** The DiT's last step; the LM may train longer. Target mode lowers it when the DiT's loss levels off. */
  let ditStop = Math.min(recipe.steps, recipe.ditSteps ?? recipe.steps);
  /** Target mode's DiT readings, kept in the manifest beside the DiT's state. Absent when the DiT runs to its budget. */
  let ditTarget: FlashDitTarget | undefined = dit && recipe.stopOn === 'target' ? dit.target ?? { curve: [] } : undefined;
  if (ditTarget?.stop !== undefined) ditStop = Math.min(ditStop, ditTarget.stop);
  /** The step the DiT finished at by itself, once it has. */
  let ditAlone = dit?.alone;
  const ditAt = () => flashStateSteps(ditDir!).at(-1) ?? 0;
  /** `withLm` holds until the DiT has saved past that step, so a resume cut short before then can still train both on. */
  const ditRecord = (state: NonNullable<FlashRunManifest['dit']>['state']) =>
    ({ ...dit!, state, ...(ditTarget ? { target: ditTarget } : {}), ...(ditAlone ? { alone: ditAlone } : {}),
      withLm: ditWithLm !== undefined && ditAt() <= ditWithLm ? ditWithLm : undefined });
  /** Read the DiT's loss at a save it has reached (and the LM too, in a joint run). When the last 500 steps gained little,
   *  the DiT stops here: the next joint segment passes `--dit-steps`, an independent stage trains no further. */
  const decideDitStop = (step: number): void => {
    if (!ditTarget || step >= ditStop) return;
    let text = '';
    try { text = fs.readFileSync(path.join(ditDir!, 'train_log.jsonl'), 'utf8'); } catch { return; }
    const next = flashDitTargetAt(ditTarget, parseFlashDitLog(text), step);
    if (next === ditTarget) return;
    ditTarget = next;
    if (next.stop !== undefined) {
      ditStop = next.stop;
      log(job, 'info', `The DiT's loss has levelled off at step ${step}: it stops here${joint && lmStop === undefined ? ' and the LM goes on' : ''}.`);
    }
    patchFlashManifest(dir, { dit: ditRecord('running') });
  };
  /** The DiT state a joint segment resumes from at LM step `step`: the newest at or before it (the DiT's last when it had stopped). */
  const ditStateAt = (step: number) => step ? flashStateSteps(ditDir!).filter(s => s <= step).at(-1) ?? 0 : 0;
  /** The DiT adapter paired with LM step `step`: its own, the last it saved once it had stopped, or the one it finished alone. */
  const ditAdapterFor = (step: number) => flashDitAdapterAt(ditDir!, Math.max(step, ditAlone ?? 0)) ?? flashAdapterFile(ditDir!, step);
  const mode = independent ? (preview.enabled ? 'pause' : 'off') : opts.previewMode;
  let testing = recipe.stopOn === 'target' && recipe.scoreStop === true && lmStop === undefined;
  let prompt: FlashPreviewPrompt | undefined = opts.manifest.previewPrompt;
  let rungSong: FlashPreviewSong = { seed: preview.seed };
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
    requestFlashStop(job, trainerDir);
    // The save is 375 MB at rank 32; a trainer that has not exited by now is hung.
    killTimer ??= setTimeout(() => killJobChild(job), 120_000);
  };
  let pendingBase: FlashTake | undefined;
  let previewChain: Promise<void> = Promise.resolve();

  const previewDir = () => joint || apart || ditAlone ? ditDir! : dir;
  /** A failed preview never fails training. */
  const renderRung = async (step: number, ditAdapter = joint || apart || ditAlone ? ditAdapterFor(step) : undefined): Promise<void> => {
    if (!prompt || mode === 'off' || isCancelled(job) || flashTakeDone(previewDir(), step, false, rungSong.seed, ditAlone)) return;
    if (mode === 'pause') { job.phase = 'preview'; emitProgress(job); }  // beside training the phase stays `training`
    log(job, 'info', `Rendering the step ${step} preview.`);
    try {
      const take = await runOnGpuLane(async () => {
        await evictOtherFamilies('flash');
        return renderFlashTake({ lm, prompt: prompt!, adapter: flashAdapterFile(musicDir, step), planAdapter, ditAdapter, ditStep: ditAlone, step, ...rungSong, scale: preview.adapterScale,
          depth: recipe.depth, extra: false, loss: lossAt(readFlashLog(musicDir).loss, step), signal: job.controller.signal });
      }, { label: 'flash checkpoint preview', family: 'flash' });
      saveFlashTake(previewDir(), take);
      log(job, 'info', `Step ${step} preview rendered in ${(take.record.ms / 1000).toFixed(0)} s${take.record.endedOnItsOwn === false ? ' (the music hit a length limit)' : ''}.`);
    } catch (err: any) {
      if (!isCancelled(job)) log(job, 'warn', `Preview at step ${step} failed; training goes on: ${err?.message || err}`);
    }
  };

  const onLine = (line: string, s: FlashState): void => {
    consoleLog(musicDir, line);
    if (!line.startsWith('{')) {
      const m = /^(flash-lm-train|flash-dit-train):\s+(.+)$/.exec(line);
      if (m?.[1] === 'flash-lm-train') s.fatalMessage ||= m[2];
      if (joint && m?.[1] === 'flash-dit-train'
        && !/^(?:\d+ songs,|.+every node of a step runs|DiT digest |resumed )|, skipped$/.test(m[2])) s.fatalMessage = m[2];
      return;
    }
    let ev: Record<string, unknown>;
    try { ev = JSON.parse(line); } catch { return; }
    const step = Number(ev.step);
    switch (ev.stage) {
      case 'load': {
        s.loaded = true; loaded.add(job.id);
        s.totalSteps = Number(ev.total) || recipe.steps;
        job.phase = manifest.phases ? 'music-training' : 'training'; job.total = s.totalSteps; job.done = step || 0; emitProgress(job);
        // The trainer has made the folder: now the run is on disk and may say what it is.
        if (!twoPhase && !opts.resume && !readFlashManifest(dir)) {
          ownsRun = true;
          writeFlashManifest(dir, { ...manifest, lm, previewPrompt: prompt });
        }
        if (joint) patchFlashManifest(dir, { dit: ditRecord('running') });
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
      case 'dit':
        if (joint && relayFlashDitStep(job, ev, s.totalSteps) === undefined) s.jointOutputError ??= 'The DiT trainer reported a non-finite loss';
        break;
      case 'holdout':
        pushEvent(job, { type: 'metric', metric: 'eval', ts: Date.now(), step, loss: Number(ev.ce), crops: Number(ev.tokens) });
        log(job, 'info', `Held-out loss ${Number(ev.ce).toFixed(4)} at step ${step}.`);
        break;
      case 'checkpoint': {
        const ditAdapter = joint && typeof ev.dit_adapter === 'string' ? ev.dit_adapter : undefined;
        if (joint && !ditAdapter) {
          s.jointOutputError ??= `Step ${step} did not report a paired DiT adapter`;
          break;
        }
        pushEvent(job, { type: 'metric', metric: 'milestone', ts: Date.now(), step, loss: s.lastLoss, path: String(ev.adapter ?? '') });
        log(job, 'info', `Saved step ${step}.`);
        if (mode === 'parallel') previewChain = previewChain.then(() => renderRung(step, ditAdapter));
        break;
      }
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
    const model = flashTrainingLms().find(candidate => candidate.filename === lm);
    if (!model) throw new Error(`Install ${lm} before training or resuming this run`);
    const corpus = flashCorpusDir(ds.slug);
    if (!fs.existsSync(path.join(corpus, 'manifest.jsonl'))) throw new Error('The Flash corpus is gone: run Prepare again');
    const trigger = readFlashCorpusTrigger(ds.slug);
    if (!opts.resume && trigger !== ds.customTag.trim()) throw new Error('The dataset trigger changed: run Prepare again');
    if (opts.resume) {
      const stored = readFlashManifest(dir);
      if (!stored) throw new Error('The run to resume has no record');
      prompt ??= stored.previewPrompt;
    }
    const needsSongs = mode !== 'off' || (testing && !flashFollowProblem(lm));
    if (needsSongs && !prompt) {
      try { prompt = resolveFlashPreviewPrompt(ds, await buildSamples(ds), preview); }
      catch (err: any) { log(job, 'warn', `No checkpoint previews: ${err?.message || err}`); }
    }
    if (opts.resume) {
      manifest = patchFlashManifest(dir, { lm, recipe, preview, previewMode: mode, ...(prompt ? { previewPrompt: prompt } : {}), lmStop,
        ...(goesOn && dit?.withLm !== undefined ? { dit: ditRecord('pending') } : {}), outcome: undefined, error: undefined }) ?? manifest;
    }
    const ditModel = dit ? resolveFlashDitModel() : undefined;
    if (dit && !ditModel) throw new Error('The Flash DiT model is missing; install the Flash DiT Training Pack');
    if (opts.resume && manifest.phases) {
      manifest = patchFlashManifest(dir, { phases: { ...manifest.phases, music: { steps: recipe.steps } } }) ?? manifest;
    } else if (!opts.resume && twoPhase) {
      const scored = flashScoredTrainingSongs(corpus, recipe);
      if (!scored) throw new Error('Plan & score needs a scored song outside the hold-out');
      manifest = { ...manifest, previewMode: mode, previewPrompt: prompt,
        phases: { plan: { recipe: flashPlanRecipe(scored, recipe) }, music: { steps: recipe.steps } } };
      fs.mkdirSync(path.dirname(dir), { recursive: true });
      fs.mkdirSync(dir);
      ownsRun = true;
      writeFlashManifest(dir, manifest);
    }

    const phases = manifest.phases;
    if (phases) {
      let planPhase = phases.plan;
      const plan = planPhase.recipe;
      const targetMode = plan.stopOn === 'target';
      log(job, 'info', `${opts.resume ? 'Resuming' : 'Starting'} Plan & score: up to ${plan.steps} steps at rank ${plan.rank}`
        + `, saving every ${plan.saveEvery} steps${targetMode ? ' and measuring likeness at each save' : ''}.`);
      const savePlan = (next: FlashPlanPhase) => {
        const updated = patchFlashManifest(dir, { phases: { ...phases, plan: next } });
        if (!updated) throw new Error('The Flash run record is missing');
        planPhase = next;
        manifest = updated;
      };
      planAdapter = flashPlanAdapter(dir, manifest);
      const completed = { ...phases, plan: { ...phases.plan, checkpointStep: plan.steps } };
      const finalState = flashStateFile(planDir, plan.steps);
      if (!targetMode && !planAdapter && opts.resume && fs.existsSync(finalState)) {
        planAdapter = flashPlanAdapter(dir, { phases: completed });
        if (planAdapter) savePlan(completed.plan);
      }
      const keptBase = targetMode && planPhase.checkpointStep === 0;
      if (!planAdapter && !keptBase) {
        if (planPhase.checkpointStep !== undefined) throw new Error('The chosen Plan & score checkpoint is missing');
        trainerDir = planDir;
        let from = flashStateSteps(planDir).at(-1) ?? 0;
        if (opts.resume && !from) preserveUncheckpointedFlashStage(planDir);
        job.total = plan.steps; job.done = from;
        log(job, 'info', 'Training Plan & score before music.');

        let meter: ReturnType<typeof flashPlanMeter> | undefined;
        const evaluate = async (step: number) => {
          job.phase = 'plan-measuring'; job.done = step; emitProgress(job);
          log(job, 'info', `Measuring Plan & score likeness at step ${step}.`);
          const adapter = flashAdapterFile(planDir, step);
          if (!fs.existsSync(adapter)) throw new Error(`Plan & score is missing its step ${step} adapter`);
          meter ??= flashPlanMeter(corpus, planDir, ds, planPhase.target);
          let target = planPhase.target;
          if (!target) {
            const { scores: base } = await measureFlashPlan(job, meter, lm, plan.depth);
            if (isCancelled(job)) return;
            if (!base.every(Number.isFinite)) throw new Error('Flash target could not score every base prompt');
            target = { reference: { signature: meter.signature, prompts: meter.prompts, base }, curve: [] };
            savePlan({ ...planPhase, target });
          }
          const measured = await measureFlashPlan(job, meter, lm, plan.depth, adapter);
          if (isCancelled(job)) return;
          const point = flashPlanMeterPoint(step, measured, target.reference.base);
          const curve = [...target.curve, point];
          const checkpointStep = chooseFlashPlanRung(curve, plan.steps);
          if (checkpointStep) {
            if (!fs.existsSync(flashAdapterFile(planDir, checkpointStep)) || !fs.existsSync(flashStateFile(planDir, checkpointStep))) {
              throw new Error(`The chosen Plan & score step ${checkpointStep} is missing its adapter or state`);
            }
            if (!saveFlashTrainingScores(corpus, planDir)) throw new Error('Could not retain the Plan adapter training scores for the copy guard');
          }
          savePlan({ ...planPhase, checkpointStep, target: { ...target, curve } });
          if (checkpointStep !== undefined) {
            log(job, 'info', `Plan & score keeps ${checkpointStep ? 'step ' + checkpointStep : 'the base plan'} after evaluating step ${step}.`);
          }
        };

        while (planPhase.checkpointStep === undefined) {
          // A stop can write a state between saves. Only the scheduled rungs count toward confirmation.
          if (targetMode && from > 0 && (from === plan.steps || from % plan.saveEvery === 0)
              && !planPhase.target?.curve.some(point => point.step === from)) {
            await evaluate(from);
          }
          if (isCancelled(job)) { patchFlashManifest(dir, { outcome: 'stopped' }); return; }
          if (planPhase.checkpointStep !== undefined) break;

          const pauseAt = targetMode ? nextFlashPause(from, plan.saveEvery, plan.steps) : 0;
          const state: RelayState & { pausedAt?: number } = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: plan.steps };
          const args = buildFlashTrainArgs({ lm: model.file, corpus, out: planDir, recipe: plan, trigger, planScore: true, pauseAt,
            resumeState: from ? flashStateFile(planDir, from) : undefined });
          await runYue2AceTrain(job, 'flash-train', args, YUE2_IDLE_MS, () => null, (line, s) => {
            consoleLog(planDir, line);
            if (!line.startsWith('{')) {
              const fatal = /^flash-lm-train:\s+(.+)$/.exec(line)?.[1];
              if (fatal && /^(?:cannot|no |failed|out of memory|--score-only)/i.test(fatal)) s.fatalMessage ||= fatal;
              return;
            }
            const event = JSON.parse(line);
            if (event.stage === 'load') {
              loaded.add(job.id);
              job.phase = 'plan-score';
              emitProgress(job);
            } else if (event.stage === 'plan' || event.stage === 'score') {
              if (!relayFlashPlanStep(job, event, plan.steps)) s.fatalMessage ||= 'The trainer reported an invalid Plan & score step';
            } else if (event.stage === 'paused') {
              s.pausedAt = Number(event.step);
            } else if (event.stage === 'done') {
              s.doneSeen = true;
            }
          }, state, gpuEnv(opts.gpuUuid), true, [0, 130], false);
          loaded.delete(job.id);
          if (isCancelled(job) || state.exitCode === 130) {
            patchFlashManifest(dir, { outcome: 'stopped' });
            return;
          }
          const saved = pauseAt || plan.steps;
          if ((pauseAt ? state.pausedAt !== saved : !state.doneSeen)
              || !fs.existsSync(flashStateFile(planDir, saved)) || !fs.existsSync(flashAdapterFile(planDir, saved))) {
            throw new Error(`Plan & score ended without its step ${saved} checkpoint`);
          }
          if (targetMode) from = saved;  // The engine is back up. Score this save before starting the next segment.
          else savePlan(completed.plan);
        }
        planAdapter = flashPlanAdapter(dir, manifest);
      }
      if (targetMode) {
        // The choice is on disk first. A retry can finish cleanup without rescoring or changing it.
        const chosen = planPhase.checkpointStep;
        for (const step of flashAdapterSteps(planDir)) {
          if (step !== chosen) fs.rmSync(flashAdapterFile(planDir, step), { force: true });
        }
        for (const step of flashStateSteps(planDir)) {
          if (step !== chosen) fs.rmSync(flashStateFile(planDir, step), { force: true });
        }
      }
      if (planAdapter && !saveFlashTrainingScores(corpus, planDir)) log(job, 'warn', 'Could not keep the training scores beside the Plan adapter; its renders will skip the copy guard.');
      trainerDir = musicDir;
      job.total = recipe.steps; job.done = 0;
    }
    const lmSteps = opts.resume ? flashAdapterSteps(musicDir) : [];
    let from = opts.resume ? flashStateSteps(musicDir).at(-1) ?? 0 : 0;
    if (opts.resume && phases && !from && !lmSteps.length) {
      preserveUncheckpointedFlashStage(musicDir);
      if (joint) preserveUncheckpointedFlashStage(ditDir!);
    }
    // DiT saves first. After an interruption it can have an extra rung beyond the latest committed LM state: set it aside,
    // so a resume that stops the DiT sooner cannot pick it up once the LM catches up.
    if (joint && opts.resume && from > 0 && quarantineFlashFutureSteps(ditDir!, from, randomUUID())) {
      log(job, 'warn', `The DiT had saved past LM step ${from}; those files are set aside and the DiT resumes from its state at or before ${from}.`);
    }
    const pairedSteps = joint && opts.resume ? new Set(flashAdapterSteps(ditDir!)) : undefined;
    // The DiT's state sits at the LM's step, or at its own last step once it had stopped (ditSteps may only fall after that).
    const ditFrom = joint && opts.resume ? ditStateAt(from) : 0;
    if (joint && opts.resume && (!phases || from > 0 || lmSteps.length > 0) && (!from || !lmSteps.includes(from) || !pairedSteps?.has(ditFrom) || !fs.existsSync(flashStateFile(ditDir!, ditFrom)))) {
      throw new Error(`The joint Flash run is missing a paired adapter or state at LM step ${from}`);
    }
    if (joint && opts.resume && from) {
      const problem = flashJointDitResumeProblem(ditStop, from, flashStateSteps(ditDir!));
      if (problem) throw new Error(problem);
    }
    const resumableRungs = pairedSteps ? lmSteps.filter(step => step <= from && [...pairedSteps].some(paired => paired <= step)) : lmSteps;
    const say = (level: 'info' | 'warn', text: string) => log(job, level, text);
    const writesScores = needsSongs && flashLmScore({}, lm, [lm]).abc !== false;
    if (prompt && writesScores) {
      const previous = opts.resume ? savedFlashSong(dir, ditDir) : undefined;
      try {
        if (!manifest.follow) {
          job.phase = 'preview'; emitProgress(job);
          log(job, 'info', 'Choosing the two songs for the score test.');
        }
        const follow = await followSongs({ ...manifest, lm }, prompt, planAdapter, job.controller.signal, say);
        if (!manifest.follow && ownsRun) patchFlashManifest(dir, { follow });
        manifest = { ...manifest, follow };
        rungSong = fixedFlashSong(previous, follow.songs[0], planAdapter) ?? rungSong;
      } catch (err: any) {
        if (isCancelled(job)) return;
        log(job, 'warn', `Could not choose the score test songs: ${err?.message || err}`);
        if (previous) rungSong = previous;
        else prompt = undefined; // Do not render unchecked takes if the score writer failed.
      }
    }
    if (isCancelled(job)) return;
    log(job, 'info', `${opts.resume ? 'Resuming' : 'Starting'} Music: ${recipe.steps} steps at rank ${recipe.rank}, a save every ${recipe.saveEvery}`
      + `${prompt && mode !== 'off' ? `, a full-song preview at every save (${mode === 'parallel' ? 'beside training' : 'pausing training'}).` : ', no previews.'}`);
    /** Bring the DiT to LM step `step` and render the rung, or with `alone` train it to its own stop. */
    const runDit = async (step: number, alone = false) => {
      if (!ditModel) return true;
      const ditManifest = ditRecord('running');
      patchFlashManifest(dir, { dit: ditManifest });
      const done = await runFlashDitStage(job, { out: ditDir!, corpus, dit: ditModel, lm: model.file,
        lmAdapter: flashAdapterFile(musicDir, step), planAdapter, prompt, preview: { ...preview, ...rungSong, enabled: preview.enabled && !alone }, depth: recipe.depth, gpuUuid: opts.gpuUuid,
        recipe: { ...recipe, steps: ditStop, saveEvery: recipe.ditSaveEvery ?? recipe.saveEvery }, target: alone ? ditStop : Math.min(step, ditStop), lmStep: step, trigger,
        ...(ditTarget && ditTarget.stop === undefined ? { onSave: (at: number) => { decideDitStop(at); return ditTarget?.stop !== undefined; } } : {}) });
      if (!done) patchFlashManifest(dir, { outcome: 'stopped', dit: ditRecord('pending') });
      return done;
    };
    /** After the score test stopped the LM: the DiT trains on to its own stop by itself, then every saved step plays with it. */
    const finishDit = async (at: number) => {
      if (ditAt() < ditStop) {
        log(job, 'info', `The DiT trains on by itself, to step ${ditStop} at most.`);
        if (!await runDit(at, true)) return false;
      }
      const last = flashAdapterSteps(ditDir!).at(-1) ?? 0;
      if (last > at) {
        ditAlone = last;
        patchFlashManifest(dir, { dit: ditRecord('running') });
        for (const step of flashAdapterSteps(musicDir)) await renderRung(step);
      }
      return !isCancelled(job);
    };

    // ── the score test ──
    const block = (why: FlashScoreStopBlock, text: string) => {
      patchFlashManifest(dir, { scoreStopBlocked: why });
      log(job, 'warn', `${text} The LM trains to its budget.`);
      testing = why === 'error';  // a failed test may work at the next save; the other reasons last
    };
    /** Test the scheduled saves up to `at`. True when the LM is to stop there. Never throws, never stops on a missing answer. */
    const scoreStops = async (at: number): Promise<boolean> => {
      if (!testing || isCancelled(job)) return false;
      const saves = flashAdapterSteps(musicDir).filter(step => step <= at && (step % recipe.saveEvery === 0 || step === recipe.steps));
      job.phase = 'score-test'; emitProgress(job);
      try {
        const problem = flashFollowProblem(lm);
        if (problem) {
          block(problem, problem === 'transcriber' ? 'The score test needs SheetSage2, which is not installed.' : 'This LM writes no scores, so the score test cannot run.');
          return false;
        }
        for (const step of [0, ...saves]) {
          if (!readFlashManifest(dir)?.follow?.readings[step]) {
            const t0 = Date.now();
            await checkFlashStep(opts.run, step, job.controller.signal, say);
            const mark = flashFollowResult(readFlashManifest(dir)?.follow, [step])?.steps[0]?.mark ?? 'unknown';
            log(job, 'info', `Score test, ${step ? `step ${step} ${FOLLOW_TEXT[mark]}` : 'base LM read'} (${((Date.now() - t0) / 1000).toFixed(0)} s).`);
          }
          if (!step && !flashFollowResult(readFlashManifest(dir)?.follow, [])?.base.some(song => song.judges)) {
            block('base', 'The base LM loses these scores too, so the score test cannot judge this run.');
            return false;
          }
        }
      } catch (err: any) {
        if (!isCancelled(job)) block('error', `The score test at step ${at} failed: ${err?.message || err}.`);
        return false;
      }
      patchFlashManifest(dir, { scoreStopBlocked: undefined });
      return at < recipe.steps && flashFollowStops(flashFollowResult(readFlashManifest(dir)?.follow, saves), saves);
    };
    const stopLm = (at: number) => {
      lmStop = at;
      // The DiT has reached `at` by now, or its own stop before it. One with training left stops here too.
      if (dit && recipe.ditScoreStop && ditAt() < ditStop) ditWithLm = at;
      patchFlashManifest(dir, { lmStop, ...(ditWithLm !== undefined ? { dit: ditRecord('finished') } : {}) });
      const kept = flashFollowResult(readFlashManifest(dir)?.follow, flashAdapterSteps(musicDir))?.lastFollowing;
      log(job, 'info', `Two saves in a row no longer follow the score, so the LM stops at step ${at}${ditWithLm !== undefined ? ', and the DiT with it' : ''}. `
        + (kept ? `Step ${kept} is the last one that follows it: start listening there.` : 'No save followed it on both songs.'));
    };

    const lmAlreadyDone = opts.resume && (lmStop !== undefined || (joint ? from : lmSteps.at(-1) ?? 0) >= recipe.steps);
    if (!lmAlreadyDone) {
    // The base take has no adapters. With a trained Plan it needs its own checked score.
    if (prompt && mode !== 'off' && preview.baseline && (!opts.resume || !flashTakeDone(dir, 0, true, preview.seed))) {
      job.phase = 'preview'; emitProgress(job);
      log(job, 'info', 'Rendering the base model preview.');
      try {
        const base = !planAdapter && manifest.follow ? manifest.follow.songs[0] : writesScores
          ? await guardedFlashSong(manifest, prompt, undefined, job.controller.signal, say, preview.seed) : undefined;
        const take = await runOnGpuLane(async () => {
          await evictOtherFamilies('flash');
          return renderFlashTake({ lm, prompt: prompt!, step: 0, seed: base?.seed ?? preview.seed, score: base?.abc, scale: preview.adapterScale, depth: recipe.depth, extra: false, signal: job.controller.signal });
        }, { label: 'flash base preview', family: 'flash' });
        if (opts.resume) saveFlashTake(dir, take);
        else pendingBase = take;
      } catch (err: any) { if (!isCancelled(job)) log(job, 'warn', `Base preview failed; training goes on: ${err?.message || err}`); }
    }
    if (isCancelled(job)) return;

    // A resume owes the takes a stop cut short: a render in flight when the run was stopped, and any rung saved
    // by the stop itself. Pause mode renders them now (the engine is up); parallel mode queues them beside training.
    if (opts.resume && prompt && mode !== 'off') {
      const owed = resumableRungs.filter(step => !flashTakeDone(previewDir(), step, false, rungSong.seed, ditAlone));
      for (const step of independent ? [] : owed) {
        if (mode === 'parallel') previewChain = previewChain.then(() => renderRung(step));
        else await renderRung(step);
      }
    }
    let resumeState = from ? flashStateFile(musicDir, from) : undefined;
    if (opts.resume && (!phases || lmSteps.length) && (!resumeState || !fs.existsSync(resumeState))) throw new Error('The run has no saved state to resume from');
    if (independent && opts.resume) {
      for (const step of lmSteps.filter(s => s <= from)) {
        if (!await runDit(step)) return;
      }
    }
    // A stop can cut a save's test short, and the row of misses must not lose that save.
    if (opts.resume && from && await scoreStops(from)) stopLm(from);
    while (lmStop === undefined) {
      if (isCancelled(job)) break;
      // Target mode reads the DiT's loss at every save until it stops, so a joint segment ends at each one.
      const deciding = joint && !!ditTarget && ditTarget.stop === undefined && ditStop > from;
      const pauseAt = independent || mode === 'pause' || deciding || testing ? nextFlashPause(from, recipe.saveEvery, recipe.steps, joint ? ditStop : 0) : 0;
      st.loaded = false; st.pausedAt = 0; st.resumeState = ''; st.cancelledAt = 0; st.fatalMessage = ''; st.jointOutputError = undefined; loaded.delete(job.id);
      const jointArgs = joint ? { model: ditModel!, out: ditDir!, resumeState: from ? flashStateFile(ditDir!, ditStateAt(from)) : undefined } : undefined;
      const args = buildFlashTrainArgs({ lm: model.file, corpus, out: musicDir, recipe: joint ? { ...recipe, ditSteps: ditStop } : recipe, resumeState, pauseAt, trigger, jointDit: jointArgs });
      await runYue2AceTrain(job, 'flash-train', args,
        YUE2_IDLE_MS, () => st.exitCode === 0 ? st.jointOutputError ?? null : null, onLine, st, gpuEnv(opts.gpuUuid), mode !== 'parallel', [0, 130], false);
      loaded.delete(job.id);
      if (isCancelled(job) || st.exitCode === 130) break;
      if (st.pausedAt > 0) {
        // The engine is back up (runYue2AceTrain's finally): render the rung, then the next segment stops it again.
        if (independent) { if (!await runDit(st.pausedAt)) return; }
        else {
          decideDitStop(st.pausedAt);
          await renderRung(st.pausedAt);
        }
        resumeState = st.resumeState || flashStateFile(musicDir, st.pausedAt);
        from = st.pausedAt;
        if (await scoreStops(from)) stopLm(from);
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
    if (lmStop === undefined) {
      if (!st.doneSeen) throw new Error(st.fatalMessage || 'The trainer ended without finishing');
      // Pause mode: the last rung renders now that the engine is up (parallel mode queued it at its checkpoint).
      if (independent) { if (!await runDit(recipe.steps)) return; }
      else if (mode === 'pause') await renderRung(recipe.steps);
      await scoreStops(recipe.steps);  // for its mark
    }
    if (isCancelled(job)) { patchFlashManifest(dir, { outcome: opts.manifest.dit ? 'stopped' : 'finished' }); return; }
    }
    if (lmAlreadyDone && !independent && prompt && mode !== 'off') {
      for (const step of resumableRungs) await renderRung(step);
      if (isCancelled(job)) { patchFlashManifest(dir, { outcome: 'stopped' }); return; }
    }
    if (independent && lmAlreadyDone) {
      for (const step of lmSteps) { if (!await runDit(step)) return; }
    }
    if (lmStop !== undefined && dit && (apart || ditWithLm === undefined) && !await finishDit(lmStop)) {
      patchFlashManifest(dir, { outcome: 'stopped', dit: ditRecord('pending') });
      return;
    }
    patchFlashManifest(dir, { outcome: 'finished', ...(dit ? { dit: ditRecord('finished') } : {}) });
    finishJob(job, 'done');
  } catch (err: any) {
    const message = err?.message || String(err);
    // Renders queued beside training are still writing into the run: let them land before the job is released,
    // or a late save could outlive a delete of the run.
    await previewChain.catch(() => undefined);
    if (ownsRun && fs.existsSync(dir)) patchFlashManifest(dir, { outcome: isCancelled(job) ? 'stopped' : 'failed', ...(isCancelled(job) ? {} : { error: plainDiskError(message) }) });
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
