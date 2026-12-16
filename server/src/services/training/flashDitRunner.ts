// Flash DiT stage: the trainer owns its output directory and its state files.
// Previews pause the trainer, so rendering never competes with its VRAM.
import fs from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { buildGpuEnv } from '../gpuDevices.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { buildFlashDitTrainArgs, flashAdapterFile, flashStateFile } from './flashTrain.js';
import { flashAdapterSteps, flashStateSteps, type FlashPreviewPrompt } from './flashRuns.js';
import { flashTakeDone, renderFlashTake, saveFlashTake } from './flashPreview.js';
import type { FlashPreviewOptions, FlashRecipe } from '../../contracts/flashTraining.js';
import { emitProgress, isCancelled, killJobChild, pushEvent, type TrainingJob } from './labelingQueue.js';
import { runYue2AceTrain, YUE2_IDLE_MS, type RelayState } from './yue2TrainRunner.js';

interface DitState extends RelayState { loaded: boolean; pausedAt: number; resumeState: string }
export interface FlashDitStageOptions {
  out: string; corpus: string; dit: string; lm: string; lmAdapter: string;
  prompt?: FlashPreviewPrompt; preview: FlashPreviewOptions; depth: number; gpuUuid?: string;
  recipe: Pick<FlashRecipe, 'steps' | 'saveEvery'>; target: number;
}

/** Returns false on stop. A later call picks up the newest saved state and owed previews. */
export async function runFlashDitStage(job: TrainingJob, o: FlashDitStageOptions): Promise<boolean> {
  const st: DitState = { fatalMessage: '', doneSeen: false, lastStep: 0, totalSteps: o.recipe.steps, loaded: false, pausedAt: 0, resumeState: '' };
  let timer: ReturnType<typeof setTimeout> | undefined;
  const previousCancel = job.cancelChild;
  job.cancelChild = () => {
    if (!st.loaded) { killJobChild(job); return; }
    try { fs.writeFileSync(path.join(o.out, 'STOP'), 'x\n'); } catch { killJobChild(job); }
    timer ??= setTimeout(() => killJobChild(job), 120_000);
  };
  const render = async (step: number) => {
    if (!o.preview.enabled || !o.prompt || isCancelled(job) || flashTakeDone(o.out, step, false, o.preview.seed)) return;
    job.phase = 'preview'; emitProgress(job);
    try {
      const take = await runOnGpuLane(async () => {
        await evictOtherFamilies('flash');
        return renderFlashTake({ prompt: o.prompt!, adapter: o.lmAdapter, ditAdapter: flashAdapterFile(o.out, step), step,
          seed: o.preview.seed, scale: o.preview.adapterScale, depth: o.depth, extra: false, signal: job.controller.signal });
      }, { label: 'flash DiT checkpoint preview', family: 'flash' });
      saveFlashTake(o.out, take);
    } catch (err: any) {
      if (!isCancelled(job)) throw new Error(`DiT step ${step} preview failed; resume to retry it: ${err?.message || err}`);
    }
  };
  const onLine = (line: string, s: DitState) => {
    if (!line.startsWith('{')) {
      const m = /^flash-dit-train:\s+(.+)$/.exec(line);
      if (m) s.fatalMessage ||= m[1];
      return;
    }
    let ev: Record<string, unknown>;
    try { ev = JSON.parse(line); } catch { return; }
    const step = Number(ev.step);
    switch (ev.stage) {
      case 'load': s.loaded = true; job.phase = 'training'; job.total = Number(ev.total) || o.recipe.steps; job.done = step || 0; emitProgress(job); break;
      case 'dit': {
        const loss = Number(ev.loss);
        if (!Number.isFinite(loss)) { s.fatalMessage ||= 'The DiT trainer reported a non-finite loss'; break; }
        s.lastStep = step; s.lastLoss = loss; job.done = step; emitProgress(job);
        pushEvent(job, { type: 'metric', metric: 'step', ts: Date.now(), step, totalSteps: job.total, narMse: loss,
          ma5: Number(ev.avg), mode: 'flash-dit', lr: Number(ev.lr), stepMs: Number(ev.step_ms) });
        break;
      }
      case 'checkpoint': pushEvent(job, { type: 'metric', metric: 'milestone', ts: Date.now(), step, loss: s.lastLoss, path: String(ev.adapter ?? '') }); break;
      case 'paused': s.pausedAt = step; s.resumeState = String(ev.resume ?? ''); break;
      case 'cancelled': s.resumeState = String(ev.resume ?? ''); break;
      case 'done': s.doneSeen = true; s.lastStep = step || s.lastStep; break;
    }
  };
  try {
    const states = flashStateSteps(o.out);
    let from = states.at(-1) ?? 0;
    let resumeState = states.length ? flashStateFile(o.out, from) : undefined;
    if (fs.existsSync(o.out) && !resumeState) {
      if (flashAdapterSteps(o.out).length) throw new Error('The DiT run folder exists without a resume state');
      // The trainer claims a fresh directory itself. Preserve the interrupted run's logs.
      fs.renameSync(o.out, `${o.out}.interrupted-${randomUUID()}`);
    }
    if (from >= o.target) { if (flashAdapterSteps(o.out).includes(o.target)) await render(o.target); return !isCancelled(job); }
    for (;;) {
      if (isCancelled(job)) return false;
      const pauseAt = o.target < o.recipe.steps ? o.target : 0;
      st.loaded = false; st.pausedAt = 0; st.resumeState = ''; st.doneSeen = false;
      const env = { ...buildGpuEnv(process.env, o.gpuUuid).env, NVIDIA_TF32_OVERRIDE: '0' };
      await runYue2AceTrain(job, 'flash-train', buildFlashDitTrainArgs({ ...o, resumeState, pauseAt }),
        YUE2_IDLE_MS, () => null, onLine, st, env, true, [0, 130], false);
      st.loaded = false;
      if (isCancelled(job) || st.exitCode === 130) return false;
      if (st.pausedAt) {
        await render(st.pausedAt);
        from = st.pausedAt; resumeState = st.resumeState || flashStateFile(o.out, from);
        if (from >= o.target) return !isCancelled(job);
        continue;
      }
      if (!st.doneSeen) throw new Error(st.fatalMessage || 'The DiT trainer ended without finishing');
      await render(o.recipe.steps);
      return !isCancelled(job);
    }
  } finally { clearTimeout(timer); job.cancelChild = previousCancel; }
}
