// training/flashLadder.ts — a Flash LM run's checkpoint ladder: the takes saved per rung, a
// render on demand, scores, and "Use this rung", which applies the Music, Plan and
// DiT adapters to the generation panel and the dataset's album presets.
//
// The UI draws it with the same ladder review as MM3's and YuE2's. Rungs are the run's
// saved adapters. Nothing here picks or badges a rung by loss: held-out loss ranked rungs
// opposite to the ears on two albums.

import fs from 'node:fs';
import path from 'node:path';
import { z } from 'zod/v4';
import type { FlashLadderPreview, FlashLadderResponse, FlashPreviewScoreResponse } from '../../contracts/flashTraining.js';
import { getDb } from '../../db/database.js';
import { getSetting, setSetting } from '../../db/lireekDb.js';
import { engineReady } from '../../engineState.js';
import { isEngineSuspended } from '../aceEngineProcess.js';
import { flashBackend, flashLmScore } from '../backends/flash/index.js';
import { hasSoundingVocalBar, withoutLyricSectionTags } from '../backends/yue2/scoreHealth.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { getDataset } from './datasetsRepo.js';
import { activeJobForDataset, gpuPreviewReserved, reserveGpuForPreview, runReservedPreview, startFlashFollowJob, type TrainingJob } from './labelingQueue.js';
import { hasActivePipeline } from './pipelineRunner.js';
import { withReviewMutation } from './review/operations.js';
import { acceptTrainingSnapshot, registerTrainingOperations, trainingOp, TrainingOperationFailure } from './operations.js';
import { setYue2ReviewComplete, setYue2RunFinished, withYue2RunLock, yue2ReviewComplete, yue2RunFinished } from './yue2AitkRuns.js';
import type { Yue2CleanupItem } from './yue2Cleanup.js';
import { flashFollowResult } from './flashFollow.js';
import { flashFollowProblem, guardedFlashSong, untestedFlashSteps } from './flashFollowCheck.js';
import { flashAdapterFile, flashAdapterRoot, flashDitRunDir } from './flashTrain.js';
import {
  flashBlindLabels, flashMusicAdapterStep, flashPairedDit, flashPlanAdapter, flashRungAdapters, flashRunLiveOnWorker, flashRunState, flashTargetResult, lossAt, listFlashRuns, patchFlashManifest, readFlashLog, readFlashRun, thin, type FlashRunInfo,
} from './flashRuns.js';
import {
  extraSeed, fixedFlashSong, flashPreviewDir, flashRunPrompt, flashSongInput, flashTakeDone, listFlashPreviews, renderFlashTake, savedFlashSong, saveFlashTake,
} from './flashPreview.js';
import {
  flashPresetRefs, flashRunBytes, getFlashAlbumScore, listFlashRungScores, planFlashCleanup, runFlashCleanup, scoreFlashAlbum, scoreFlashRung,
} from './flashReview.js';
import { removeSync } from '../fsRemove.js';
import { pointFlashPresetsAt } from './lyricStudioExport.js';

const fail = (status: 400 | 404 | 409 | 503, error: string) => new TrainingOperationFailure(status, { error });
const PREVIEW_BUSY = 'A checkpoint preview is rendering; try again when it ends.';
const lockOf = (run: string) => `flash:${run}`;

// ── which rung the dataset uses ──────────────────────────────────────────

const LINK_SETTING = 'flash_lm_linked';
function readLinks(): Record<string, string> {
  try { return JSON.parse(getSetting(LINK_SETTING, '{}')) as Record<string, string>; } catch { return {}; }
}
/** The adapter file "Use this rung" last chose for the dataset, while it still exists. */
export function flashLinkedRef(datasetId: string): string | null {
  const ref = readLinks()[datasetId];
  return ref && fs.existsSync(ref) ? ref : null;
}
function setLink(datasetId: string, ref: string | null): void {
  const links = readLinks();
  if (ref) links[datasetId] = ref; else delete links[datasetId];
  setSetting(LINK_SETTING, JSON.stringify(links));
}
const sameRef = (a: string | null, b: string) => !!a && path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();

// ── lookup ───────────────────────────────────────────────────────────────

/** The dataset's live flash-train job's run folder name, or null. */
export function liveFlashRun(datasetId: string): string | null {
  const job = activeJobForDataset(datasetId);
  return job?.kind === 'flash-train' ? (job.opts as { run?: string } | undefined)?.run ?? null : null;
}

/** The score check is queued or running on this run. */
function flashFollowing(datasetId: string, run: string): boolean {
  const job = activeJobForDataset(datasetId);
  return job?.kind === 'flash-follow' && (job.opts as { run?: string } | undefined)?.run === run;
}

function runOf(datasetId: string, runName: string) {
  const ds = getDataset(datasetId);
  if (!ds) throw fail(404, 'Dataset not found');
  const run = readFlashRun(runName);
  if (!run || run.manifest.datasetId !== ds.id) throw fail(404, 'No such training run for this dataset');
  return { ds, run, running: liveFlashRun(ds.id) === run.run || flashRunLiveOnWorker(run.run) };
}

// ── the ladder ───────────────────────────────────────────────────────────

export const flashPreviewUrl = (run: string, file: string, stage: 'lm' | 'dit' = 'lm') =>
  `/api/training/flash/preview?run=${encodeURIComponent(run)}&file=${encodeURIComponent(file)}${stage === 'dit' ? '&stage=dit' : ''}`;

/** With DiT trained alongside, a rung's take is rendered by the DiT stage with LM rung N and DiT
 *  rung N together, into the DiT run folder; the LM folder then holds only the base take. */
const ditTakesDir = (run: FlashRunInfo): string | null => run.manifest.dit ? flashDitRunDir(run.run) : null;

function listedFlashPreviews(run: FlashRunInfo) {
  const ditDir = ditTakesDir(run);
  return [
    ...listFlashPreviews(run.dir).map(record => ({ record, stage: 'lm' as const })),
    ...(ditDir ? listFlashPreviews(ditDir).filter(p => !p.base).map(record => ({ record, stage: 'dit' as const })) : []),
  ];
}

function previewSummary(run: FlashRunInfo, { abc, ...preview }: ReturnType<typeof saveFlashTake>, stage: 'lm' | 'dit',
  follow = flashFollowResult(run.manifest.follow, run.steps)): FlashLadderPreview {
  const hasScore = typeof abc === 'string' && !!abc.trim();
  const sung = withoutLyricSectionTags(run.manifest.previewPrompt?.lyrics ?? '').trim();
  const judged = follow?.steps.find(s => s.step === preview.step)?.songs;
  const counted = run.manifest.follow?.songs.filter((_, i) => judged?.[i]?.judges);
  return {
    ...preview, hasScore,
    ...(hasScore && sung && !hasSoundingVocalBar(abc) ? { noVocalNotes: true } : {}),
    ...(hasScore && counted?.length && !counted.some(s => s.seed === preview.seed && s.abc === abc) ? { differentTestSong: true } : {}),
    audioUrl: preview.pruned ? '' : flashPreviewUrl(run.run, preview.file, stage),
  };
}

/** Read the score recorded for a listed take, including takes copied back from a worker. */
export function flashPreviewScore(datasetId: string, runName: string, takeId: string): FlashPreviewScoreResponse {
  const { run } = runOf(datasetId, runName);
  const take = listedFlashPreviews(run).find(({ record }) => record.id === takeId)?.record;
  if (!take) throw fail(404, 'Preview take not found');
  if (typeof take.abc !== 'string' || !take.abc.trim()) throw fail(404, 'No ABC score was saved for this take');
  return { abc: take.abc };
}

/** GET /datasets/:id/flash-previews?run= */
export function flashLadder(datasetId: string, runName: string): FlashLadderResponse {
  const { ds, run, running } = runOf(datasetId, runName);
  const log = readFlashLog(run.musicDir);
  const linked = flashLinkedRef(ds.id);
  const planAdapter = flashPlanAdapter(run.dir, run.manifest);
  const follow = flashFollowResult(run.manifest.follow, run.steps);
  const followProblem = flashFollowProblem(run.manifest.lm);
  return {
    ...(follow ? { follow } : {}), ...(followProblem ? { followProblem } : {}), ...(flashFollowing(ds.id, run.run) ? { following: true } : {}),
    ...(planAdapter ? { planAdapter } : {}),
    dataset: { id: ds.id, revision: ds.updatedAt }, datasetName: ds.name, run: run.run, running, createdAt: run.manifest.createdAt,
    reviewComplete: yue2ReviewComplete(run.dir),
    inUse: linked && run.steps.some(s => sameRef(linked, flashAdapterFile(run.musicDir, s))) ? linked : null,
    checkpoints: run.steps.map(step => ({ step, ref: flashAdapterFile(run.musicDir, step), loss: lossAt(log.loss, step) })),
    previews: listedFlashPreviews(run).map(({ record, stage }) => previewSummary(run, record, stage, follow))
      .sort((a, b) => a.step - b.step || Number(a.extra) - Number(b.extra) || a.ts - b.ts),
    blindLabels: flashBlindLabels(run.dir, run.run, run.steps),
    scores: listFlashRungScores(ds.id, run.run),
    album: getFlashAlbumScore(run.run),
    loss: thin(log.loss, 600), holdout: log.holdout, recipe: run.manifest.recipe,
    ...(flashTargetResult(run.manifest, flashRunState(run, running) === 'finished', run.steps) ? { target: flashTargetResult(run.manifest, flashRunState(run, running) === 'finished', run.steps) } : {}),
  };
}

/** POST /datasets/:id/flash-previews/render — one more take of a saved step (0 = the base model).
 *  The rung's first take uses the run's fixed seed so it compares with the other rungs; later takes
 *  use a random one. Holds the run's lock to the end, so no delete or cleanup removes the adapter or
 *  the previews folder while the render reads and writes them. */
export function renderFlashLadderTake(datasetId: string, runName: string, step: number): Promise<FlashLadderPreview[]> {
  return withYue2RunLock(lockOf(runName), () => renderLocked(datasetId, runName, step));
}

async function renderLocked(datasetId: string, runName: string, step: number): Promise<FlashLadderPreview[]> {
  const { ds, run, running } = runOf(datasetId, runName);
  if (running) throw fail(409, 'This run is still training; its previews render at each save.');
  if (step !== 0 && !run.steps.includes(step)) throw fail(400, 'That run has no saved checkpoint at that step');
  if (isEngineSuspended() || !engineReady) throw fail(503, 'The engine is not running; previews need it up');
  const { preview, recipe } = run.manifest;
  const prompt = await flashRunPrompt(ds, run).catch(err => { throw fail(400, err?.message || 'No preview prompt could be built for this run'); });
  const base = step === 0;
  // A rung of a run that trained DiT alongside is heard as its rungs were, LM and DiT together.
  const ditDir = ditTakesDir(run);
  // A rung past the DiT's stop is heard with the DiT's last adapter, as its automatic preview was.
  const ditAdapter = !base && run.manifest.dit ? flashPairedDit(run.run, run.manifest.dit, step) : undefined;
  const ditStep = ditAdapter ? run.manifest.dit?.alone : undefined;
  const takeDir = ditAdapter ? ditDir! : run.dir;
  const extra = flashTakeDone(takeDir, step, base, preview.seed, ditStep);
  if (!reserveGpuForPreview()) throw fail(409, 'The GPU is busy with a training job or another preview; previews wait until it ends.');
  return runReservedPreview(() => runOnGpuLane(async () => {
    await evictOtherFamilies('flash');
    const lm = run.manifest.lm || String((await flashBackend.models!()).defaults?.lm ?? '');
    const planAdapter = base ? undefined : flashPlanAdapter(run.dir, run.manifest);
    const previous = base ? undefined : savedFlashSong(run.dir, ditDir ?? undefined);
    const first = base && run.manifest.phases ? undefined : run.manifest.follow?.songs[0];
    const fixed = fixedFlashSong(previous, first, planAdapter);
    const seed = extra ? extraSeed(fixed?.seed ?? preview.seed) : preview.seed;
    let song = extra ? undefined : fixed;
    if (!song && flashLmScore({}, lm, [lm]).abc !== false) {
      const picked = await guardedFlashSong({ ...run.manifest, lm }, prompt, planAdapter, new AbortController().signal,
        (level, text) => console[level](`[Training] Flash preview ${runName} ${text}`), seed);
      song = flashSongInput(picked, planAdapter);
    }
    const take = await renderFlashTake({
      lm, prompt, adapter: base ? undefined : flashAdapterFile(run.musicDir, step),
      planAdapter, ditAdapter, ditStep, step, ...(song ?? { seed }), scale: preview.adapterScale,
      depth: recipe.depth, extra, loss: base ? undefined : lossAt(readFlashLog(run.musicDir).loss, step),
    });
    return [previewSummary(run, saveFlashTake(takeDir, take), ditAdapter ? 'dit' : 'lm')];
  }, { label: 'flash checkpoint preview', family: 'flash' }));
}

/** POST /datasets/:id/flash-follow — check the run's untested steps against their scores. */
export function startFlashFollow(datasetId: string, runName: string): TrainingJob {
  const { ds, run, running } = runOf(datasetId, runName);
  if (running || activeJobForDataset(ds.id)) throw fail(409, 'A job is running for this dataset; check the steps when it ends.');
  if (gpuPreviewReserved()) throw fail(409, PREVIEW_BUSY);
  if (!run.steps.length) throw fail(400, 'That run has no saved steps');
  const problem = flashFollowProblem(run.manifest.lm);
  if (problem) throw fail(409, problem === 'transcriber' ? 'Install SheetSage2 from Models to check the steps.' : 'This run\'s LM writes no scores, so there is nothing to check.');
  if (!untestedFlashSteps(run).length) throw fail(409, 'Every saved step is already checked.');
  return startFlashFollowJob(ds.id, { run: run.run });
}

// ── schemas ──────────────────────────────────────────────────────────────

export const flashSelectSchema = z.object({ datasetId: z.string().min(1), runName: z.string().min(1), step: z.number().int().positive() });
export const flashCleanupSchema = flashSelectSchema.extend({
  blindLabel: z.string().optional(),
  choice: z.object({ caches: z.boolean().optional(), otherCheckpoints: z.boolean().optional(),
    otherRuns: z.boolean().optional(), resume: z.boolean().optional(), otherPreviews: z.boolean().optional() }),
});
const rating = z.number().int().min(1).max(5).nullable().optional();
const scoreSchema = z.object({ datasetId: z.string(), runName: z.string(), step: z.number().int().positive(),
  likeness: rating, corruption: rating, notes: z.string().optional(), blind: z.boolean().optional(), blindLabel: z.string().optional() });
const direction = z.enum(['under', 'right', 'over']).nullable().optional();
const albumSchema = z.object({ datasetId: z.string(), runName: z.string(),
  score: rating, instruments: direction, vocals: direction, notes: z.string().optional() });

function parse<T extends z.ZodType>(schema: T, body: unknown): z.infer<T> {
  const r = schema.safeParse(body);
  if (!r.success) throw fail(400, r.error.issues.map(i => `${i.path.join('.')}: ${i.message}`).join('; '));
  return r.data;
}

/** The chosen rung's adapter file, or a 409 when it is gone. */
function chosenRef(run: FlashRunInfo, step: number): string {
  if (!run.steps.includes(step)) throw fail(409, 'That checkpoint is no longer on disk; reload the ladder');
  return flashAdapterFile(run.musicDir, step);
}

// ── the dataset's other runs ─────────────────────────────────────────────

/** Runs of the dataset that cleanup may delete: never the one kept, one training now, one the
 *  dataset uses, or one already finished (picked and cleaned up). */
function otherRuns(dsId: string, keep: string): FlashRunInfo[] {
  const live = liveFlashRun(dsId);
  const linked = flashLinkedRef(dsId);
  const refs = flashPresetRefs();
  return listFlashRuns(dsId).filter(r => r.run !== keep && r.run !== live && !flashRunLiveOnWorker(r.run) && !yue2RunFinished(r.dir)
    && !(linked && r.steps.some(s => sameRef(linked, flashAdapterFile(r.musicDir, s))))
    && ![r.dir, flashDitRunDir(r.run)].some(dir => [...refs].some(ref => {
      const relative = path.relative(dir, ref);
      return relative && relative !== '..' && !relative.startsWith('..' + path.sep) && !path.isAbsolute(relative);
    })));
}
const otherRunsItem = (runs: FlashRunInfo[]): Yue2CleanupItem =>
  ({ count: runs.length, bytes: runs.reduce((s, r) => s + flashRunBytes(r), 0), detail: runs.map(r => r.run) });

/** Remove a run folder for good, under its lock, after the guard re-checked what may have changed while waiting. */
async function removeRunFolder(run: string, guard: () => void): Promise<void> {
  const dir = path.join(flashAdapterRoot(), run);
  await withYue2RunLock(lockOf(run), async () => {
    guard();
    if (!fs.existsSync(dir)) return;
    if (path.dirname(path.resolve(dir)) !== path.resolve(flashAdapterRoot()) || path.basename(dir) !== run) throw new Error(`Refusing to delete outside the Flash adapters folder: ${dir}`);
    if (fs.lstatSync(dir).isSymbolicLink()) throw new Error(`Refusing to delete a linked run folder: ${dir}`);
    const ditDir = flashDitRunDir(run);
    if (fs.existsSync(ditDir) && fs.lstatSync(ditDir).isSymbolicLink()) throw new Error(`Refusing to delete a linked DiT run folder: ${ditDir}`);
    if (fs.existsSync(ditDir)) removeSync(ditDir, { recursive: true, force: true });
    removeSync(dir, { recursive: true, force: true });
  });
}

function assertRemovable(dsId: string, runName: string): void {
  if (gpuPreviewReserved()) throw fail(409, PREVIEW_BUSY);
  if (liveFlashRun(dsId) === runName) throw fail(409, 'That run is still training; stop it first');
  if (flashFollowing(dsId, runName)) throw fail(409, 'The score check is reading that run; cancel it first');
}

/** DELETE /datasets/:id/flash-runs/:run — the run folder (its rung and album scores stay, as the UI says) and, if it held the dataset's rung, that choice. */
export function deleteFlashRun(datasetId: string, runName: string): Promise<{ run: string; unlinked: boolean; removedDirs: string[] }> {
  return withReviewMutation(datasetId, async () => {
    const { run } = runOf(datasetId, runName);
    const linked = readLinks()[datasetId];
    const unlinked = !!linked && flashMusicAdapterStep(run.musicDir, linked) !== undefined;
    await removeRunFolder(run.run, () => {
      assertRemovable(datasetId, run.run);
      if (flashRunLiveOnWorker(run.run)) throw fail(409, 'That run is still training on a worker');
    });
    const removedDirs = [run.dir, flashDitRunDir(run.run)];
    getDb().transaction(() => {
      if (unlinked) setLink(datasetId, null);
      pointFlashPresetsAt({}, removedDirs, null);
    })();
    return { run: run.run, unlinked, removedDirs };
  });
}

/** POST /datasets/:id/flash-review-complete — mark a ladder reviewed without scoring every rung. */
export function setFlashReviewComplete(datasetId: string, runName: string, complete: boolean): { reviewComplete: boolean } {
  const { run } = runOf(datasetId, runName);
  setYue2ReviewComplete(run.dir, complete);
  return { reviewComplete: yue2ReviewComplete(run.dir) };
}

// ── operations: /api/training/ops/flash/... ──────────────────────────────

registerTrainingOperations('flash', (router, deps) => {
  /** One rung's likeness, corruption or notes; a field not sent keeps its value. */
  router.post('/score', trainingOp(async req => {
    const { datasetId, runName, ...input } = parse(scoreSchema, req.body);
    const { ds, run } = runOf(datasetId, runName);
    try { return { score: scoreFlashRung(ds, run, input) }; }
    catch (err) { throw fail(400, err instanceof Error ? err.message : String(err)); }
  }));
  /** The run's album verdict. */
  router.post('/album', trainingOp(async req => {
    const { datasetId, runName, ...input } = parse(albumSchema, req.body);
    const { ds, run } = runOf(datasetId, runName);
    return { score: scoreFlashAlbum(ds, run.run, input) };
  }));
  /** Record the dataset's pick and return its adapters and cleanup plan. */
  router.post('/select', trainingOp(async req => {
    const { snapshot } = await acceptTrainingSnapshot(req.body, flashSelectSchema, 'review', deps);
    const pick = snapshot.payload;
    if (snapshot.dataset?.id !== pick.datasetId) throw fail(409, 'Dataset selection changed');
    return withReviewMutation(pick.datasetId, () => withYue2RunLock(lockOf(pick.runName), async () => {
      const { ds, run, running } = runOf(pick.datasetId, pick.runName);
      // The score check only reads the run, so it does not hold up a pick.
      const active = activeJobForDataset(ds.id);
      if (running || (active && active.kind !== 'flash-follow')) throw fail(409, 'A job is running for this dataset; pick a checkpoint when it ends.');
      const ref = chosenRef(run, pick.step);
      const adapters = flashRungAdapters(run.run, run.dir, run.manifest, pick.step);
      return getDb().transaction(() => {
        setLink(ds.id, ref);
        pointFlashPresetsAt(ds, listFlashRuns(ds.id).map(r => r.dir), adapters);
        const plan = planFlashCleanup(run, pick.step, otherRunsItem(otherRuns(ds.id, run.run)));
        return { ref, plan };
      })();
    }));
  }));
  /** Cleanup around the chosen step, only while it is still the dataset's rung and nothing runs for it. */
  router.post('/cleanup', trainingOp(async req => {
    const { snapshot } = await acceptTrainingSnapshot(req.body, flashCleanupSchema, 'review', deps);
    const pick = snapshot.payload;
    if (snapshot.dataset?.id !== pick.datasetId) throw fail(409, 'Dataset selection changed');
    return withReviewMutation(pick.datasetId, async () => {
      const { ds, run, result } = await withYue2RunLock(lockOf(pick.runName), async () => {
        const { ds, run, running } = runOf(pick.datasetId, pick.runName);
        if (running || activeJobForDataset(ds.id) || hasActivePipeline()) throw fail(409, 'A job or pipeline is active for this dataset');
        if (gpuPreviewReserved()) throw fail(409, PREVIEW_BUSY);
        if (!sameRef(flashLinkedRef(ds.id), chosenRef(run, pick.step))) throw fail(409, 'This checkpoint is no longer the dataset\'s adapter');
        if (pick.blindLabel && pick.blindLabel !== flashBlindLabels(run.dir, run.run, run.steps)[pick.step]) throw fail(409, 'Blind label no longer identifies the selected rung');
        return { ds, run, result: runFlashCleanup(run, pick.step, pick.choice) };
      });
      const candidates = pick.choice.otherRuns ? otherRuns(ds.id, run.run) : [];
      const bytes = new Map(candidates.map(r => [r.run, flashRunBytes(r)]));
      let removed = 0;
      for (const r of candidates) {
        try {
          await removeRunFolder(r.run, () => { assertRemovable(ds.id, r.run); if (!otherRuns(ds.id, run.run).some(o => o.run === r.run)) throw fail(409, 'it changed since the plan'); });
          removed++; result.freedBytes += bytes.get(r.run) ?? 0;
        } catch (err) { result.done.push(`kept ${r.run} (${err instanceof TrainingOperationFailure ? (err.body as { error?: string }).error : err instanceof Error ? err.message : String(err)})`); }
      }
      if (removed) result.done.push(`${removed} other run(s)`);
      // As YuE2's and MM3's: a picked and cleaned-up run has nothing left to review.
      setYue2RunFinished(run.dir, { pickedStep: pick.step, pickedBlind: !!pick.blindLabel, pickedLabel: pick.blindLabel ?? '' });
      return result;
    });
  }));
});

