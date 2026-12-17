// routes/training/flash.ts — Training Studio's Flash LM routes (contracts/flashTraining.ts),
// mounted by routes/training.ts under /api/training. The listening-test operations (score,
// album, select, cleanup) are registered by services/training/flashLadder.ts under /ops/flash.

import fs from 'node:fs';
import path from 'node:path';
import type { Request, Response, Router } from 'express';
import type { FlashReviewRow, FlashTrainStarted } from '../../contracts/flashTraining.js';
import { selectedGpuMemoryMB } from '../../services/gpuDevices.js';
import * as repo from '../../services/training/datasetsRepo.js';
import { buildSamples } from '../../services/training/datasetScan.js';
import * as queue from '../../services/training/labelingQueue.js';
import { hasActivePipeline } from '../../services/training/pipelineRunner.js';
import { trainingOp, TrainingOperationFailure } from '../../services/training/operations.js';
import { flashPrepared, readFlashCorpusTrigger } from '../../services/training/flashPrepare.js';
import { deleteFlashRun, flashLadder, renderFlashLadderTake, setFlashReviewComplete } from '../../services/training/flashLadder.js';
import { flashRunLiveOnWorker, flashRunSummary, listFlashRunsByDataset, readFlashRun } from '../../services/training/flashRuns.js';
import { flashRunOrigin } from '../../services/training/yue2Mirror.js';
import { yue2ReviewComplete, yue2RunFinished } from '../../services/training/yue2AitkRuns.js';
import { flashStatus, flashTrainability } from '../../services/training/flashStatus.js';
import type { FlashPrepareJobOpts } from '../../services/training/flashRunner.js';
import type { FlashTrainJobOpts } from '../../services/training/flashRunner.js';
import {
  flashPreviewMode, flashRunDir, missingFlashModels, newFlashRunName, resolveFlashPreview, resolveFlashRecipe, resumePreview, resumeRecipe,
  resolveFlashTrainModels, flashLatentEncoders, resolveFlashDitModel, flashDitRunDir,
} from '../../services/training/flashTrain.js';
import type { TrainingDatasetRow } from '../../services/training/types.js';

const bad = (error: string) => new TrainingOperationFailure(400, { error });
const conflict = (error: string) => new TrainingOperationFailure(409, { error });

/** Shared admission for the two starts; throws the reason, or returns. */
function admit(ds: TrainingDatasetRow, need: 'prepare' | 'train' | 'sheet'): void {
  if (queue.activeJobForDataset(ds.id) || hasActivePipeline()) throw conflict('A job or pipeline is queued or running for this dataset.');
  if (queue.gpuPreviewReserved()) throw conflict('A checkpoint preview is rendering; training waits until it ends.');
  const t = flashTrainability();
  if (!t.trainable) throw conflict(t.blockedReason!);
  const missing = need === 'sheet' ? [] : missingFlashModels(need);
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
    if (b.sheetOnly !== undefined && typeof b.sheetOnly !== 'boolean') throw bad('sheetOnly must be a boolean');
    if (b.sheetOnly && (b.latentEncoderId !== undefined || b.modelWrittenPlans)) throw bad('sheetOnly cannot prepare tokens or plans');
    const opts: FlashPrepareJobOpts = {
      gpuUuid: gpuUuidOf(b), latentEncoderId: b.latentEncoderId as string | undefined, modelWrittenPlans: b.modelWrittenPlans, sheetOnly: b.sheetOnly,
    };
    admit(ds, b.sheetOnly ? 'sheet' : 'prepare');
    const job = queue.startFlashPrepareJob(ds.id, opts);
    res.status(202).json({ jobId: job.id, job: queue.toSummary(job) });
  }));

  /** POST /datasets/:id/flash-train — body FlashTrainRequest: a new run, or `resumeRun` to continue one. */
  router.post('/datasets/:id/flash-train', trainingOp(async (req, res) => {
    const ds = dataset(req);
    const b = object(req.body, 'Options');
    const gpuUuid = gpuUuidOf(b);
    admit(ds, 'train');
    const customTag = b.resumeRun === undefined ? ds.customTag : readFlashCorpusTrigger(ds.slug);
    const prepared = flashPrepared(ds.slug, await buildSamples(ds), customTag);
    let run: string, opts: FlashTrainJobOpts;
    try {
      let vramMb: number | null;
      try { vramMb = selectedGpuMemoryMB(gpuUuid); } catch (err: any) { throw bad(err.message); }
      if (b.resumeRun !== undefined) {
        const stored = typeof b.resumeRun === 'string' ? readFlashRun(b.resumeRun) : null;
        if (!stored || stored.manifest.datasetId !== ds.id) throw new TrainingOperationFailure(404, { error: 'No such run to resume for this dataset' });
        if (!stored.stateSteps.length) throw conflict('That run has no saved state to resume from');
        if (stored.manifest.dit && (!prepared || prepared.stale || prepared.latentEncoderId !== stored.manifest.dit.encoderId)) throw conflict('The prepared DiT latents changed; restore the original corpus before resuming');
        if (stored.manifest.dit && !resolveFlashDitModel()) throw conflict('Install the Flash DiT Training Pack first');
        if (stored.manifest.dit && fs.existsSync(flashDitRunDir(stored.run))) {
          const requested = object(b.recipe, 'recipe');
          if (requested.steps !== undefined && requested.steps !== stored.manifest.recipe.steps) throw conflict('The LM step budget is pinned once the DiT stage has started');
        }
        const preview = resumePreview(stored.manifest.preview, object(b.preview, 'preview'));
        const manifest = { ...stored.manifest, recipe: resumeRecipe(stored.manifest.recipe, object(b.recipe, 'recipe')), preview,
          previewMode: flashPreviewMode(preview, vramMb) };
        run = stored.run;
        opts = { run, runDir: stored.dir, manifest, resume: true, previewMode: flashPreviewMode(preview, vramMb), gpuUuid };
      } else {
        if (!prepared) throw bad('Dataset has no prepared Flash tokens: run Prepare first');
        if (prepared.stale) throw bad('The dataset changed since it was prepared: run Prepare again');
        if (b.trainDit !== undefined && typeof b.trainDit !== 'boolean') throw bad('trainDit must be true or false');
        if (b.trainDit && !prepared.latentEncoderId) throw bad('Prepare all songs with a latent encoder before training DiT');
        if (b.trainDit && !resolveFlashDitModel()) throw conflict('Install the Flash DiT Training Pack first');
        const recipe = resolveFlashRecipe(b.recipe, prepared);
        const preview = resolveFlashPreview(b.preview);
        run = newFlashRunName(ds.slug);
        if (fs.existsSync(flashRunDir(run))) throw conflict('A run with that name already exists; try again in a second');
        if (b.trainDit && fs.existsSync(flashDitRunDir(run))) throw conflict('A DiT run with that name already exists; try again in a second');
        const models = resolveFlashTrainModels();
        opts = {
          run, runDir: flashRunDir(run), resume: false, previewMode: flashPreviewMode(preview, vramMb), gpuUuid,
          manifest: { version: 1, run, datasetId: ds.id, datasetSlug: ds.slug, datasetName: ds.name, createdAt: Date.now(), recipe, preview,
            previewMode: flashPreviewMode(preview, vramMb), lm: path.basename(models.lm),
            ...(b.trainDit ? { dit: { encoderId: prepared.latentEncoderId!, state: 'pending' as const } } : {}) },
        };
      }
    } catch (err) {
      if (err instanceof TrainingOperationFailure) throw err;
      throw bad(err instanceof Error ? err.message : String(err));
    }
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

  /** POST /datasets/:id/flash-previews/render — body { run, step }; step 0 = the base model. */
  router.post('/datasets/:id/flash-previews/render', trainingOp(async req => {
    const b = object(req.body, 'Options');
    const step = Number(b.step);
    if (!Number.isSafeInteger(step) || step < 0) throw bad('step must be a whole number');
    return { previews: await renderFlashLadderTake(String(req.params.id), String(b.run || ''), step) };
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
