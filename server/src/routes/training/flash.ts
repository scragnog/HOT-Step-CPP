// routes/training/flash.ts — Training Studio's Flash LM routes (contracts/flashTraining.ts),
// mounted by routes/training.ts under /api/training. The listening-test operations (score,
// album, select, cleanup) are registered by services/training/flashLadder.ts under /ops/flash.

import fs from 'node:fs';
import path from 'node:path';
import type { Request, Response, Router } from 'express';
import { FLASH_DEFAULT_LATENT_ENCODER, FLASH_JOINT_TRAIN_MIN_VRAM_MB, FLASH_PRESET_PASSES, flashJointTrainingFits, flashLatentEncoderFor, flashPreparationNeeded, flashRerankDiffers, type FlashPassPreset, type FlashDitMode, type FlashReviewRow, type FlashTrainStarted } from '../../contracts/flashTraining.js';
import { selectedGpuMemoryMB } from '../../services/gpuDevices.js';
import * as repo from '../../services/training/datasetsRepo.js';
import { buildSamples } from '../../services/training/datasetScan.js';
import * as queue from '../../services/training/labelingQueue.js';
import { hasActivePipeline } from '../../services/training/pipelineRunner.js';
import { trainingOp, TrainingOperationFailure } from '../../services/training/operations.js';
import { flashPrepared, flashScore, flashUsableSamples, missingFlashSheetModels, readFlashCorpusTrigger } from '../../services/training/flashPrepare.js';
import { deleteFlashRun, flashLadder, flashPreviewScore, renderFlashLadderTake, setFlashReviewComplete, startFlashFollow } from '../../services/training/flashLadder.js';
import { flashRunLiveOnWorker, flashRunSummary, flashStateSteps, listFlashRunsByDataset, readFlashRun } from '../../services/training/flashRuns.js';
import { flashRunOrigin } from '../../services/training/yue2Mirror.js';
import { yue2ReviewComplete, yue2RunFinished } from '../../services/training/yue2AitkRuns.js';
import { flashStatus, flashTrainability } from '../../services/training/flashStatus.js';
import { adapterDiskShortfall, flashDiskNeed } from '../../services/training/diskSpace.js';
import type { FlashPrepareJobOpts, FlashTrainJobOpts } from '../../services/training/flashRunner.js';
import {
  FLASH_STOCK_LM, flashPreviewMode, flashRunDir, flashTrainingLms, missingFlashPrepareModels, newFlashRunName, resolveFlashPreview, resolveFlashRecipe, resumePreview, resumeRecipe,
  flashCorpusDir, flashJointDitResumeProblem, flashLatentEncoders, resolveFlashDitModel, resolveFlashTrainModels, flashDitRunDir,
} from '../../services/training/flashTrain.js';
import type { TrainingDatasetRow } from '../../services/training/types.js';

const bad = (error: string) => new TrainingOperationFailure(400, { error });
const conflict = (error: string) => new TrainingOperationFailure(409, { error });

/** Shared admission for the two starts; throws the reason, or returns. */
function admit(ds: TrainingDatasetRow, need: 'prepare' | 'train'): void {
  if (queue.activeJobForDataset(ds.id) || hasActivePipeline()) throw conflict('A job or pipeline is queued or running for this dataset.');
  if (queue.gpuPreviewReserved()) throw conflict('A checkpoint preview is rendering; training waits until it ends.');
  const t = flashTrainability();
  if (!t.trainable) throw conflict(t.blockedReason!);
  const missing = need === 'prepare' ? missingFlashPrepareModels() : [];
  if (missing.length) throw conflict(`Flash training models are missing: ${missing.join(', ')}`);
}

const object = (body: unknown, what: string): Record<string, unknown> => {
  if (body === undefined || body === null) return {};
  if (typeof body !== 'object' || Array.isArray(body)) throw bad(`${what} must be an object`);
  return body as Record<string, unknown>;
};

function gpuUuidOf(b: Record<string, unknown>): string | undefined {
  if (b.gpuUuid === undefined) return undefined;
  if (typeof b.gpuUuid !== 'string' || !b.gpuUuid) throw bad('gpuUuid must be a GPU UUID');
  return b.gpuUuid;
}

function admitDitMode(mode: FlashDitMode | undefined, vramMb: number | null, resume: boolean): void {
  if (mode !== 'together' || flashJointTrainingFits(vramMb)) return;
  const minimum = FLASH_JOINT_TRAIN_MIN_VRAM_MB / 1024;
  throw conflict(`Training both Flash models together requires a GPU with at least ${minimum} GB of VRAM. `
    + (resume ? 'Select a GPU with enough memory to resume, or start a new run with Train both models independently.'
      : 'Select Train both models independently or use a GPU with enough memory.'));
}

export function mountFlashTrainingRoutes(router: Router): void {
  const dataset = (req: Request): TrainingDatasetRow => {
    const ds = repo.getDataset(String(req.params.id));
    if (!ds) throw new TrainingOperationFailure(404, { error: 'Dataset not found' });
    return ds;
  };

  /** GET /datasets/:id/flash — readiness, the prepared corpus, defaults, runs. */
  router.get('/datasets/:id/flash', trainingOp(async req => flashStatus(dataset(req))));

  /** POST /datasets/:id/flash-prepare — body FlashPrepareRequest. */
  router.post('/datasets/:id/flash-prepare', trainingOp(async (req, res) => {
    const ds = dataset(req);
    const b = object(req.body, 'Options');
    if (b.latentEncoderId !== undefined && (typeof b.latentEncoderId !== 'string' || !flashLatentEncoders().some(e => e.id === b.latentEncoderId && e.installed))) throw bad('Selected Flash latent encoder is not installed');
    if (b.modelWrittenPlans !== undefined && typeof b.modelWrittenPlans !== 'boolean') throw bad('modelWrittenPlans must be a boolean');
    if (b.rerank !== undefined && typeof b.rerank !== 'boolean') throw bad('rerank must be a boolean');
    const opts: FlashPrepareJobOpts = {
      gpuUuid: gpuUuidOf(b), latentEncoderId: b.latentEncoderId as string | undefined, modelWrittenPlans: b.modelWrittenPlans, rerank: b.rerank !== false,
    };
    admit(ds, 'prepare');
    const job = queue.startFlashPrepareJob(ds.id, opts);
    res.status(202).json({ jobId: job.id, job: queue.toSummary(job) });
  }));

  /** POST /datasets/:id/flash-train — body FlashTrainRequest: a new run, or `resumeRun` to continue one. */
  router.post('/datasets/:id/flash-train', trainingOp(async (req, res) => {
    const ds = dataset(req);
    const b = object(req.body, 'Options');
    const gpuUuid = gpuUuidOf(b);
    if (b.ditMode !== undefined && b.ditMode !== 'together' && b.ditMode !== 'independent') throw bad('ditMode must be together or independent');
    const customTag = b.resumeRun === undefined ? ds.customTag : readFlashCorpusTrigger(ds.slug);
    const samples = await buildSamples(ds);
    const prepared = flashPrepared(ds.slug, samples, customTag);
    admit(ds, 'train');
    if (b.lm !== undefined && (typeof b.lm !== 'string' || !b.lm)) throw bad('lm must be an installed Flash LM filename');
    const lms = flashTrainingLms();
    let run: string, opts: FlashTrainJobOpts;
    try {
      let vramMb: number | null;
      try { vramMb = selectedGpuMemoryMB(gpuUuid); } catch (err: any) { throw bad(err.message); }
      if (b.resumeRun !== undefined) {
        const stored = typeof b.resumeRun === 'string' ? readFlashRun(b.resumeRun) : null;
        if (!stored || stored.manifest.datasetId !== ds.id) throw new TrainingOperationFailure(404, { error: 'No such run to resume for this dataset' });
        const lm = stored.manifest.lm || FLASH_STOCK_LM;
        if (b.lm !== undefined && b.lm !== lm) throw bad('A resumed run must keep its original Flash LM');
        if (!lms.some(model => model.filename === lm)) throw conflict(`Install ${lm} to resume this run`);
        if (!stored.stateSteps.length && (!stored.manifest.phases || stored.steps.length)) throw conflict('That run has no saved state to resume from');
        if (stored.manifest.dit && (!prepared || prepared.stale || prepared.latentEncoderId !== stored.manifest.dit.encoderId)) throw conflict('The prepared DiT latents changed; restore the original corpus before resuming');
        if (prepared && flashRerankDiffers(prepared, stored.manifest.recipe.rerank === true)) throw conflict('The dataset was prepared again with the other re-ranking setting. Prepare it with the setting this run used, or start a new run.');
        if (stored.manifest.dit && !resolveFlashDitModel()) throw conflict('Install the Flash DiT Training Pack first');
        if (stored.manifest.dit && fs.existsSync(flashDitRunDir(stored.run))) {
          const requested = object(b.recipe, 'recipe');
          if (requested.steps !== undefined && requested.steps !== stored.manifest.recipe.steps) throw conflict('The LM step budget is pinned once the DiT stage has started');
        }
        const ditMode = stored.manifest.dit ? stored.manifest.dit.mode ?? 'independent' : undefined;
        if (b.ditMode !== undefined && b.ditMode !== ditMode) throw bad('A resumed run must keep its original Flash DiT mode');
        admitDitMode(ditMode, vramMb, true);
        const preview = resumePreview(stored.manifest.preview, object(b.preview, 'preview'));
        const previewMode = flashPreviewMode(preview, vramMb, ditMode, stored.manifest.recipe);
        const manifest = { ...stored.manifest, lm, recipe: resumeRecipe(stored.manifest.recipe, object(b.recipe, 'recipe')), preview, previewMode };
        const ditProblem = ditMode === 'together' && stored.stateSteps.length
          ? flashJointDitResumeProblem(Math.min(manifest.recipe.ditSteps ?? manifest.recipe.steps, stored.manifest.dit?.target?.stop ?? Infinity), stored.stateSteps.at(-1)!, flashStateSteps(flashDitRunDir(stored.run))) : undefined;
        if (ditProblem) throw conflict(ditProblem);
        run = stored.run;
        opts = { run, runDir: stored.dir, manifest, resume: true, previewMode, gpuUuid };
      } else {
        if (b.trainDit !== undefined && typeof b.trainDit !== 'boolean') throw bad('trainDit must be true or false');
        if (b.trainDit && !resolveFlashDitModel()) throw conflict('Install the Flash DiT Training Pack first');
        const usable = flashUsableSamples(samples);
        if (!usable.length) throw bad('The dataset has no usable track. Each track needs audio on disk and a caption.');
        const batch = b.batchPrepare !== undefined;
        const prepare = object(b.batchPrepare, 'batchPrepare');
        const prepareGpuUuid = gpuUuidOf(prepare) ?? gpuUuid;
        if (prepare.modelWrittenPlans !== undefined && typeof prepare.modelWrittenPlans !== 'boolean') throw bad('modelWrittenPlans must be a boolean');
        if (prepare.latentEncoderId !== undefined && typeof prepare.latentEncoderId !== 'string') throw bad('latentEncoderId must be an installed Flash latent encoder');
        const requested = object(b.recipe, 'recipe');
        const input = batch && requested.planScore === undefined ? { ...requested, planScore: { enabled: true } } : requested;
        if (b.passPreset !== undefined && (typeof b.passPreset !== 'string' || !Object.hasOwn(FLASH_PRESET_PASSES, b.passPreset))) throw bad('passPreset must be fast, balanced or thorough');
        const passPreset = b.passPreset as FlashPassPreset | undefined;
        const wantsPlan = (input.planScore as { enabled?: unknown } | undefined)?.enabled === true;
        const rerank = input.rerank !== false;
        const noSheet = wantsPlan ? missingFlashSheetModels(samples) : [];
        const need = flashPreparationNeeded(prepared, b.trainDit === true, wantsPlan && !noSheet.length, rerank);
        const recipe = resolveFlashRecipe(input, need === 'full' || !prepared ? null : { ...prepared, hasAbc: prepared.hasAbc || wantsPlan }, undefined, passPreset);
        if (!batch && noSheet.length && !usable.some(sample => !!flashScore(sample))) {
          throw conflict('Plan & score needs ABC scores. Install SheetSage2 from Models to write them.');
        }
        const encoders = flashLatentEncoders();
        const defaultEncoder = flashLatentEncoderFor(encoders);
        const encoderId = prepare.latentEncoderId as string | undefined
          ?? (b.trainDit || encoders.some(e => e.id === defaultEncoder && e.installed) ? defaultEncoder : undefined);
        if (need === 'full') {
          admit(ds, 'prepare');
          if (encoderId && !encoders.some(e => e.id === encoderId && e.installed)) throw conflict('Install a Flash latent encoder from Models to prepare the dataset.');
          if (encoderId === FLASH_DEFAULT_LATENT_ENCODER && !resolveFlashTrainModels().decoder) throw conflict('MS2 needs the Flash decoder. Install flash-decoder-f16 from Models.');
        }
        const preview = resolveFlashPreview(b.preview);
        const ditMode = b.trainDit ? b.ditMode ?? 'independent' : undefined;
        admitDitMode(ditMode, vramMb, false);
        const previewMode = flashPreviewMode(preview, vramMb, ditMode, recipe);
        run = newFlashRunName(ds.slug);
        if (fs.existsSync(flashRunDir(run))) throw conflict('A run with that name already exists; try again in a second');
        if (b.trainDit && fs.existsSync(flashDitRunDir(run))) throw conflict('A DiT run with that name already exists; try again in a second');
        const lm = b.lm === undefined ? lms[0] : lms.find(model => model.filename === b.lm);
        if (!lm) throw conflict(b.lm === undefined
          ? 'Install a Flash LM in Model Manager before training'
          : 'The selected Flash training LM is not installed');
        opts = {
          run, runDir: flashRunDir(run), resume: false, previewMode, gpuUuid,
          fresh: { recipe: input, passPreset, batch, prepare: { gpuUuid: prepareGpuUuid, latentEncoderId: encoderId, modelWrittenPlans: prepare.modelWrittenPlans !== false, rerank } },
          manifest: { version: 1, run, datasetId: ds.id, datasetSlug: ds.slug, datasetName: ds.name, createdAt: Date.now(), recipe, preview,
            previewMode, lm: lm.filename,
            ...(ditMode ? { dit: { encoderId: prepared?.latentEncoderId ?? encoderId!, mode: ditMode, state: 'pending' as const } } : {}) },
        };
      }
    } catch (err) {
      if (err instanceof TrainingOperationFailure) throw err;
      throw bad(err instanceof Error ? err.message : String(err));
    }
    const from = opts.resume ? readFlashRun(run)?.stateSteps.at(-1) ?? 0 : 0;
    const full = adapterDiskShortfall(flashDiskNeed(opts.manifest.recipe, !!opts.manifest.dit, from));
    if (full) throw conflict(full);
    const job = queue.startFlashTrainJob(ds.id, opts);
    const started: FlashTrainStarted = { jobId: job.id, run, previewMode: opts.previewMode };
    res.status(202).json({ ...started, job: queue.toSummary(job) });
  }));

  /** GET /flash-review — every dataset's Flash runs with a saved rung, newest first: the Review page. */
  router.get('/flash-review', trainingOp(async () => {
    const rows: FlashReviewRow[] = [];
    for (const [datasetId, runs] of listFlashRunsByDataset()) {
      const ds = repo.getDataset(datasetId);
      if (!ds) continue;
      const job = queue.activeJobForDataset(ds.id);
      const live = job?.kind === 'flash-train' ? (job.opts as { run?: string } | undefined)?.run : undefined;
      for (const r of runs) {
        if (!r.steps.length) continue;
        const s = flashRunSummary(r, r.run === live || flashRunLiveOnWorker(r.run));
        rows.push({ datasetId: ds.id, datasetName: ds.name || ds.slug, run: r.run, state: s.state, step: s.step, steps: s.steps,
          checkpoints: s.checkpoints, ditCheckpoints: s.dit ? s.dit.checkpoints.length : null, createdAt: r.manifest.createdAt,
          origin: flashRunOrigin(r.run), reviewed: yue2ReviewComplete(r.dir), finished: yue2RunFinished(r.dir) });
      }
    }
    return { rows: rows.sort((a, b) => b.createdAt - a.createdAt) };
  }));

  /** GET /datasets/:id/flash-previews?run= */
  router.get('/datasets/:id/flash-previews', trainingOp(async req => flashLadder(String(req.params.id), String(req.query.run || ''))));

  /** GET /datasets/:id/flash-previews/score?run=&take= */
  router.get('/datasets/:id/flash-previews/score', trainingOp(async req =>
    flashPreviewScore(String(req.params.id), String(req.query.run || ''), String(req.query.take || ''))));

  /** POST /datasets/:id/flash-previews/render — body { run, step }; step 0 = the base model. */
  router.post('/datasets/:id/flash-previews/render', trainingOp(async req => {
    const b = object(req.body, 'Options');
    const step = Number(b.step);
    if (!Number.isSafeInteger(step) || step < 0) throw bad('step must be a whole number');
    return { previews: await renderFlashLadderTake(String(req.params.id), String(b.run || ''), step) };
  }));

  /** POST /datasets/:id/flash-follow — body { run }: check which saved steps still follow the written score. */
  router.post('/datasets/:id/flash-follow', trainingOp(async (req, res) => {
    const job = startFlashFollow(String(req.params.id), String(object(req.body, 'Options').run || ''));
    res.status(202).json({ jobId: job.id, job: queue.toSummary(job) });
  }));

  /** DELETE /datasets/:id/flash-runs/:run */
  router.delete('/datasets/:id/flash-runs/:run', trainingOp(async req => deleteFlashRun(String(req.params.id), String(req.params.run))));

  /** POST /datasets/:id/flash-review-complete — body { run, complete }. */
  router.post('/datasets/:id/flash-review-complete', trainingOp(async req =>
    setFlashReviewComplete(String(req.params.id), String(req.body?.run || ''), req.body?.complete !== false)));

  /** GET /flash/preview?run=&file= — one rendered preview WAV. Both parts come from the browser:
   *  anything with a separator or dot-segment is refused outright. */
  router.get('/flash/preview', (req: Request, res: Response) => {
    const run = String(req.query.run || ''), file = String(req.query.file || '');
    if (!/^[A-Za-z0-9._-]{1,128}$/.test(run) || run.includes('..') || !/^[A-Za-z0-9._-]+\.wav$/.test(file) || file.includes('..')) {
      res.status(400).json({ error: 'bad preview reference' }); return;
    }
    const stage = String(req.query.stage || 'lm');
    if (stage !== 'lm' && stage !== 'dit') { res.status(400).json({ error: 'bad preview stage' }); return; }
    const full = path.join(stage === 'dit' ? flashDitRunDir(run) : flashRunDir(run), 'previews', file);
    if (!fs.existsSync(full)) { res.status(404).json({ error: 'preview not found' }); return; }
    res.setHeader('Cache-Control', 'no-store');
    res.type('audio/wav').sendFile(full, { dotfiles: 'allow' });  // a data folder may sit under a dot directory
  });
}
