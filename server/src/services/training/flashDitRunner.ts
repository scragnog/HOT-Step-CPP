// Flash DiT stage: the trainer owns its output directory and its state files.
// Previews pause the trainer, so rendering never competes with its VRAM.
import fs from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { buildGpuEnv } from '../gpuDevices.js';
import { runOnGpuLane } from '../generation/gpuLane.js';
import { evictOtherFamilies } from '../generation/residency.js';
import { buildFlashDitTrainArgs, flashAdapterFile, flashStateFile, flashStepStats } from './flashTrain.js';
import { flashAdapterSteps, flashStateSteps, type FlashPreviewPrompt } from './flashRuns.js';
import { flashTakeDone, renderFlashTake, saveFlashTake, type FlashPreviewSong } from './flashPreview.js';
import type { FlashPreviewOptions, FlashRecipe } from '../../contracts/flashTraining.js';
import { emitProgress, isCancelled, killJobChild, pushEvent, type TrainingJob } from './labelingQueue.js';
import { runYue2AceTrain, YUE2_IDLE_MS, type RelayState } from './yue2TrainRunner.js';

export function relayFlashDitStep(job: TrainingJob, ev: Record<string, unknown>, totalSteps: number): number | undefined {
  const loss = Number(ev.loss);
  if (!Number.isFinite(loss)) return undefined;
  pushEvent(job, { type: 'metric', metric: 'step', ts: Date.now(), step: Number(ev.step), totalSteps, narMse: loss,
    ma5: Number(ev.avg), mode: 'flash-dit', lr: Number(ev.lr), stepMs: Number(ev.step_ms), ...flashStepStats(ev) });
  return loss;
}

interface DitState extends RelayState { loaded: boolean; pausedAt: number; resumeState: string }
export interface FlashDitStageOptions {
  out: string; corpus: string; dit: string; lm: string; lmAdapter: string; planAdapter?: string; trigger?: string;
  prompt?: FlashPreviewPrompt; preview: FlashPreviewOptions & FlashPreviewSong; depth: number; gpuUuid?: string;
  recipe: Pick<FlashRecipe, 'steps' | 'saveEvery' | 'adapterType' | 'lokrDim' | 'lokrFactor' | 'ditAlpha'>; target: number;
  /** The LM rung this stage serves: its preview is keyed by it, so a rung past the DiT's stop renders with the DiT it kept. Default `target`. */
  lmStep?: number;
  /** Target mode: the trainer pauses at each of its own saves and this reads the loss there. True once the DiT is to stop at that step. */
  onSave?: (step: number) => boolean;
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
  /** The take for LM rung `step`, with the DiT adapter saved at `ditStep` (the same step unless the DiT had stopped). */
  const render = async (step: number, ditStep = step) => {
    const { seed, score, basePlan } = o.preview;
    if (!o.preview.enabled || !o.prompt || isCancelled(job) || flashTakeDone(o.out, step, false, seed)) return;
    job.phase = 'preview'; emitProgress(job);
    try {
      const take = await runOnGpuLane(async () => {
        await evictOtherFamilies('flash');
        return renderFlashTake({ lm: path.basename(o.lm), prompt: o.prompt!, adapter: o.lmAdapter, planAdapter: o.planAdapter, ditAdapter: flashAdapterFile(o.out, ditStep), step,
          seed, score, basePlan, scale: o.preview.adapterScale, depth: o.depth, extra: false, signal: job.controller.signal });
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
        const loss = relayFlashDitStep(job, ev, job.total);
        if (loss === undefined) { s.fatalMessage ||= 'The DiT trainer reported a non-finite loss'; break; }
        s.lastStep = step; s.lastLoss = loss; job.done = step; emitProgress(job);
        break;
      }
      case 'checkpoint': break; // LM milestones own the LM chart's markers.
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
    if (from >= o.target) { if (flashAdapterSteps(o.out).includes(o.target)) await render(o.lmStep ?? o.target, o.target); return !isCancelled(job); }
    for (;;) {
      if (isCancelled(job)) return false;
      // With a decision at each save the trainer stops at every one of its saves on the way to the target.
      const next = Math.min(o.target, o.onSave ? (Math.floor(from / o.recipe.saveEvery) + 1) * o.recipe.saveEvery : Infinity);
      const pauseAt = next < o.recipe.steps ? next : 0;
      st.loaded = false; st.pausedAt = 0; st.resumeState = ''; st.doneSeen = false;
      const env = { ...buildGpuEnv(process.env, o.gpuUuid).env, NVIDIA_TF32_OVERRIDE: '0' };
      await runYue2AceTrain(job, 'flash-train', buildFlashDitTrainArgs({ ...o, resumeState, pauseAt }),
        YUE2_IDLE_MS, () => null, onLine, st, env, true, [0, 130], false);
      st.loaded = false;
      if (isCancelled(job) || st.exitCode === 130) return false;
      if (st.pausedAt) {
        from = st.pausedAt; resumeState = st.resumeState || flashStateFile(o.out, from);
        const stopped = !!o.onSave?.(from);  // the target's own save is read too, so the next rung's stage sees a stop there
        if (from >= o.target || stopped) {
          await render(o.lmStep ?? from, from);
          return !isCancelled(job);
        }
        continue;
      }
      if (!st.doneSeen) throw new Error(st.fatalMessage || 'The DiT trainer ended without finishing');
      await render(o.lmStep ?? o.recipe.steps, o.recipe.steps);
      return !isCancelled(job);
    }
  } finally { clearTimeout(timer); job.cancelChild = previousCancel; }
}
