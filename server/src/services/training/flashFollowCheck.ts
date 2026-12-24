// training/flashFollowCheck.ts — the score check: renders a run's saved LM steps on the same two
// written scores, transcribes them and keeps the readings flashFollow.ts marks the steps from.
//
// The two songs start from the preview seed and the next one. Each score is written
// once by the run's Plan adapter (the base LM without one) and then handed to every step, so steps
// differ only in the music. Step 0 is the base LM on the same scores: a song it loses too judges
// nothing. Each step's readings are saved as they land, so a cancelled check keeps what it finished.

import { execFile } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { withFfmpegOnPath } from '../../config.js';
import type { FlashFollowProblem, FlashFollowReading } from '../../contracts/flashTraining.js';
import { flashGuardSeed, guardFlashScore, readFlashTrainingScores, type ScoreTokens } from '../backends/flash/copyGuard.js';
import { flashLmScore } from '../backends/flash/index.js';
import { hasSoundingVocalBar, withoutLyricSectionTags } from '../backends/yue2/scoreHealth.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { buildGpuEnv } from '../gpuDevices.js';
import { aceTrainExe } from './aceTrain.js';
import { getDataset } from './datasetsRepo.js';
import { compareFollow, flashFollowResult, followNotes, type FlashFollowRecord } from './flashFollow.js';
import { flashPreviewDir, flashRunPrompt, flashSongInput, listFlashPreviews, renderFlashTake, writeFlashScore, writeFlashScores } from './flashPreview.js';
import { flashRungAdapters, patchFlashManifest, readFlashManifest, readFlashRun, type FlashPreviewPrompt, type FlashRunInfo, type FlashRunManifest } from './flashRuns.js';
import { flashDitRunDir } from './flashTrain.js';
import { checkFlashWords } from './flashWords.js';
import { emitJob, emitProgress, finishJob, isCancelled, startFlashFollowJob, type TrainingJob } from './labelingQueue.js';
import { log } from './yue2TrainRunner.js';
import { buildYue2SheetArgs, readYue2CoverAbc, resolveYue2SheetModel } from './yue2Sheet.js';

type Log = (level: 'info' | 'warn', text: string) => void;

/** Score rewrites per song. More than a render's three: a song the singer is late to, or never sings, judges nothing,
 *  and some runs write several of those in a row. About 30 s each, once per run. */
const SCORE_RETRIES = 9;

/** Why a run cannot be checked here, or undefined. */
export function flashFollowProblem(lm: string): FlashFollowProblem | undefined {
  if (flashLmScore({}, lm, [lm]).abc === false) return 'no-score';
  return resolveYue2SheetModel() && aceTrainExe() ? undefined : 'transcriber';
}

/** The steps still to test, the base LM (0) first. None once the base LM has lost both songs: they judge no step. */
export function untestedFlashSteps(run: FlashRunInfo): number[] {
  const base = flashFollowResult(run.manifest.follow, [])?.base;
  return base && !base.some(song => song.judges) ? [] : [0, ...run.steps].filter(step => !run.manifest.follow?.readings[step]);
}

const flashLane = <T>(fn: () => Promise<T>, signal: AbortSignal): Promise<T> => runOnGpuLane(async () => {
  signal.throwIfAborted();
  await evictOtherFamilies('flash');
  return fn();
}, { label: 'flash score check', family: 'flash', signal });

/** Keep the score as well as the seed. The guard can fall back to an earlier attempt. */
export async function guardedFlashSong(manifest: FlashRunManifest, prompt: FlashPreviewPrompt, planAdapter: string | undefined,
  signal: AbortSignal, say: Log, start: number, retries?: number) {
  const written = new Map<number, { abc: string; language?: string }>();
  const write = async (seed: number) => {
    const score = await flashLane(() => writeFlashScore(manifest.lm, manifest.recipe.depth, prompt, seed, planAdapter, signal, manifest.preview.adapterScale), signal);
    const abc = score?.abc;
    if (!abc?.trim()) throw new Error('The model could not write a score');
    const language = score?.flash_plan?.language;
    written.set(seed, { abc, ...(language ? { language } : {}) });
    return abc;
  };
  const { seed } = await guardFlashScore({ seed: start, lyrics: prompt.lyrics, write, retries,
    training: planAdapter ? readFlashTrainingScores(planAdapter) : null, log: (level, text) => say(level === 'INFO' ? 'info' : 'warn', text) });
  // With no sung words or training scores the guard skips writing altogether.
  if (!written.has(seed)) await write(seed);
  return { seed, ...written.get(seed)! };
}

type WrittenFollowScore = { abc?: string; language?: string } | undefined;

/** Batch speculative rewrites, but let the existing guard consume them in its original order. */
export async function guardedFlashFollowSongs(starts: number[], lyrics: string, training: readonly ScoreTokens[] | null,
  write: (seeds: number[]) => Promise<WrittenFollowScore[]>, say: Log, retries = SCORE_RETRIES) {
  const batches: WrittenFollowScore[][] = starts.map(() => []);
  const first = await write(starts);
  starts.forEach((_, i) => { batches[i][0] = first[i]; });
  const songs: Array<{ seed: number; abc: string; language?: string }> = [];
  for (const [i, start] of starts.entries()) {
    let next = 0;
    const consume = async (seed: number) => {
      const k = next++;
      if (k >= batches[i].length) {
        const seeds = Array.from({ length: Math.min(4, retries + 1 - k) }, (_, j) => flashGuardSeed(start, k + j));
        batches[i].push(...await write(seeds));
        // Missing results are errors when consumed, not a reason to retry the same case.
        batches[i].length = Math.max(batches[i].length, k + seeds.length);
      }
      const score = batches[i][k];
      if (!score?.abc?.trim()) throw new Error('The model could not write a score');
      return score.abc;
    };
    const pick = await guardFlashScore({ seed: start, lyrics, training, retries, write: consume,
      log: (level, text) => say(level === 'INFO' ? 'info' : 'warn', text) });
    if (pick.attempts === 0) await consume(start);
    const k = Array.from({ length: next }, (_, n) => flashGuardSeed(start, n)).indexOf(pick.seed);
    const score = batches[i][k]!;
    songs.push({ seed: pick.seed, abc: score.abc!, ...(score.language ? { language: score.language } : {}) });
  }
  return songs;
}

/** The caller saves these once it owns the run directory. A fresh Music trainer creates it on load. */
export async function followSongs(manifest: FlashRunManifest, prompt: FlashPreviewPrompt, planAdapter: string | undefined, signal: AbortSignal, say: Log): Promise<FlashFollowRecord> {
  if (manifest.follow) return manifest.follow;
  const starts = [manifest.preview.seed, (manifest.preview.seed + 1) % 2 ** 32];
  const songs = await guardedFlashFollowSongs(starts, prompt.lyrics, planAdapter ? readFlashTrainingScores(planAdapter) : null,
    async seeds => (await flashLane(() => writeFlashScores(manifest.lm, manifest.recipe.depth,
      seeds.map(seed => ({ prompt, seed })), planAdapter, signal, manifest.preview.adapterScale), signal))
      .map(score => score && ({ abc: score.abc, language: score.language })), say);
  return { songs, readings: {} };
}

/** SheetSage2 on each file. Pinned to the standard transcriber: the pass lines were set with it. */
async function transcribe(dir: string, files: string[], signal: AbortSignal): Promise<Array<{ abc: string } | { error: string }>> {
  const manifest = path.join(dir, 'sheet.json');
  const name = (i: number) => `song${i + 1}.wav`;
  fs.writeFileSync(manifest, JSON.stringify({ sources: files.map((source, i) => ({ name: name(i), source })) }), 'utf8');
  const exe = aceTrainExe();
  if (!exe || !resolveYue2SheetModel()) throw new Error('The SheetSage2 transcriber is not installed');
  await runOnGpuLane(async () => {
    signal.throwIfAborted();
    await evictOtherFamilies('yue2');
    await promisify(execFile)(exe, buildYue2SheetArgs({ manifest, only: '', force: false, fast: false, datasetSlug: '', refined: false }),
      { signal, timeout: 10 * 60_000, maxBuffer: 10 * 1024 * 1024, windowsHide: true, env: withFfmpegOnPath(buildGpuEnv().env) });
  }, { label: 'flash score check', family: 'yue2', signal });
  return files.map((_, i) => {
    try { return { abc: readYue2CoverAbc(manifest, name(i)) }; }
    catch (err) { return { error: err instanceof Error ? err.message : String(err) }; }
  });
}

/** Test one saved step (0 = the base LM) on the run's two songs and keep the readings. The engine must be up. */
export async function checkFlashStep(runName: string, step: number, signal: AbortSignal, say: Log): Promise<FlashFollowReading[]> {
  const run = readFlashRun(runName), ds = run && getDataset(run.manifest.datasetId);
  if (!run || !ds) throw new Error('The run is gone');
  const { manifest } = run;
  const prompt = await flashRunPrompt(ds, run);
  const adapters = flashRungAdapters(runName, run.dir, manifest, step);
  const planAdapter = adapters.flashPlanAdapter || undefined;
  const follow = await followSongs(manifest, prompt, planAdapter, signal, say);
  if (!manifest.follow) patchFlashManifest(run.dir, { follow });
  const { songs } = follow;
  // A fallback score can still be previewed, but an instrumental match cannot judge a singer.
  if (withoutLyricSectionTags(prompt.lyrics).trim() && !songs.some(song => hasSoundingVocalBar(song.abc))) {
    throw new Error('Neither saved score has singing in it, so there is nothing to check');
  }
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'hotstep-flash-follow-'));
  try {
    const ditAdapter = step ? adapters.flashDitAdapter || undefined : undefined;
    const takesDir = manifest.dit ? flashDitRunDir(runName) : run.dir;
    const takes = step ? listFlashPreviews(takesDir) : [];
    const files: string[] = [];
    for (const [i, song] of songs.entries()) {
      // The step's own preview already plays this score.
      const heard = takes.find(p => p.step === step && !p.pruned && p.seed === song.seed && p.abc === song.abc);
      if (heard) { files.push(path.join(flashPreviewDir(takesDir), heard.file)); continue; }
      const { wav } = await flashLane(() => renderFlashTake({ lm: manifest.lm, prompt, adapter: step ? adapters.flashLmAdapter : undefined,
        planAdapter, ditAdapter, step, ...flashSongInput(song, planAdapter), scale: manifest.preview.adapterScale,
        depth: manifest.recipe.depth, extra: true, signal }), signal);
      const file = path.join(temp, `render${i + 1}.wav`);
      fs.writeFileSync(file, wav);
      files.push(file);
    }
    const heard = await transcribe(temp, files, signal);
    const readings = songs.map(({ seed, abc }, i): FlashFollowReading => {
      const sheet = heard[i];
      if ('error' in sheet) return { seed, vocal: null, instruments: null, late: null, error: sheet.error };
      return { seed, ...compareFollow(followNotes(abc), followNotes(sheet.abc)) };
    });
    // A run already checked against an older base has no word counts to compare with.
    for (const [i, song] of songs.entries()) {
      if (step && !follow.readings[0]?.[i]?.words) continue;
      const language = prompt.language && !/^(unknown|auto|und)$/i.test(prompt.language) ? prompt.language : song.language;
      readings[i].words = await checkFlashWords(files[i], temp, prompt.lyrics, language, signal);
    }
    const latest = readFlashManifest(run.dir)?.follow;
    if (!latest) throw new Error('The run is gone');
    patchFlashManifest(run.dir, { follow: { ...latest, readings: { ...latest.readings, [step]: readings } } });
    return readings;
  } finally {
    fs.rmSync(temp, { recursive: true, force: true });
  }
}

const share = (value: number | null): string => value === null ? 'none' : value.toFixed(2);

/** The check as its own job, so nothing it does can fail or undo the training it follows. */
export async function runFlashFollowJob(job: TrainingJob): Promise<void> {
  const { run: name } = job.opts as { run: string };
  try {
    const run = readFlashRun(name);
    if (!run) throw new Error('The run is gone');
    const steps = untestedFlashSteps(run);
    job.status = 'running'; job.startedAt ??= Date.now(); job.total = steps.length;
    emitJob(job);
    let problem = '';
    for (const step of steps) {
      const now = readFlashRun(name);
      if (now && !untestedFlashSteps(now).length) { log(job, 'info', 'The base LM loses both songs too, so they cannot judge the saved steps.'); break; }
      const label = step ? `Step ${step}` : 'The base LM';
      job.phase = `score-check:${step}`;
      emitProgress(job);
      try {
        const readings = await checkFlashStep(name, step, job.controller.signal, (level, text) => log(job, level, text));
        log(job, 'info', `${label}: ${readings.map(r => r.error ? `seed ${r.seed} not transcribed (${r.error})`
          : `seed ${r.seed} vocal ${share(r.vocal)} (${share(r.late)} allowing a late line), instruments ${share(r.instruments)}`).join('; ')}.`);
      } catch (err: any) {
        if (isCancelled(job)) return;
        if (!step) throw err;  // without the base LM's readings no step can be judged
        problem = err?.message || String(err);
        job.failed++;
        log(job, 'warn', `${label} was not checked: ${problem}`);
      }
      job.done++;
      emitProgress(job);
    }
    if (job.failed && job.failed === steps.filter(Boolean).length) throw new Error(problem);
    finishJob(job, 'done');
  } catch (err: any) {
    if (!isCancelled(job)) finishJob(job, 'failed', err?.message || String(err));
  }
}

/** After training with previews on: check the new steps, when this PC can. Never throws. */
export function startFlashFollowAfterTraining(datasetId: string, runName: string): void {
  try {
    const run = readFlashRun(runName);
    if (run?.manifest.preview.enabled && untestedFlashSteps(run).length && !flashFollowProblem(run.manifest.lm)) startFlashFollowJob(datasetId, { run: runName });
  } catch (err: any) {
    console.warn(`[Training] Flash score check for ${runName} not started: ${err?.message || err}`);
  }
}
