// training/flashStatus.ts — GET /datasets/:id/flash, and the Flash block of the dataset asset chips.

import {
  FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, FLASH_PREVIEW_DEFAULTS, FLASH_RECIPE_DEFAULTS,
  type FlashDatasetAssets, type FlashStatusResponse,
} from '../../contracts/flashTraining.js';
import { selectedGpuMemoryMB } from '../gpuDevices.js';
import { aceTrainExe, engineGpuBackend, engineSupportsFlashTraining } from './aceTrain.js';
import { buildSamples } from './datasetScan.js';
import { flashPrepared, flashUsableSamples, readFlashCorpus } from './flashPrepare.js';
import { readAbcSidecar } from './abcSidecar.js';
import { missingYue2SheetModels, resolveYue2SheetModel } from './yue2Sheet.js';
import path from 'node:path';
import { flashPreviewSongs } from './flashPreview.js';
import { flashDatasetOnWorker, flashRunLiveOnWorker, flashRunSummary, listFlashRuns, type FlashRunInfo } from './flashRuns.js';
import { flashLatentEncoders, missingFlashModels, resolveFlashDitModel } from './flashTrain.js';
import { activeJobForDataset } from './labelingQueue.js';
import type { TrainingDatasetRow } from './types.js';

/** CUDA and Metal builds: the trainer's backward ops exist there (Metal since HOTSTEP-1584). */
export function flashTrainability(): { trainable: boolean; blockedReason?: string; engineBackend: string } {
  const engineBackend = engineGpuBackend();
  if (!engineSupportsFlashTraining(engineBackend)) {
    return { trainable: false, engineBackend, blockedReason: `Flash LM training needs a CUDA or Metal engine build (this one is ${engineBackend}).` };
  }
  if (!aceTrainExe()) return { trainable: false, engineBackend, blockedReason: 'ace-train was not found next to ace-server: rebuild the engine.' };
  return { trainable: true, engineBackend };
}

function vramMb(): number | null {
  try { return selectedGpuMemoryMB(); } catch { return null; }
}

export async function flashStatus(ds: TrainingDatasetRow): Promise<FlashStatusResponse> {
  const samples = await buildSamples(ds);
  const job = activeJobForDataset(ds.id);
  const live = job?.kind === 'flash-train' ? (job.opts as { run?: string } | undefined)?.run ?? null : null;
  const mb = vramMb();
  const usable = flashUsableSamples(samples);
  const scored = usable.filter(s => !!readAbcSidecar(s.audioPath)).length;
  return {
    ...flashTrainability(),
    missingModels: missingFlashModels(),
    latentEncoders: flashLatentEncoders(),
    sheets: { total: usable.length, scored, missing: usable.length - scored,
      model: path.basename(resolveYue2SheetModel()) || 'SheetSage2', missingModels: missingYue2SheetModels() },
    prepared: flashPrepared(ds.slug, samples, ds.customTag),
    defaults: FLASH_RECIPE_DEFAULTS,
    previewDefaults: FLASH_PREVIEW_DEFAULTS,
    parallel: { minVramMb: FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB, vramMb: mb, supported: mb !== null && mb >= FLASH_PARALLEL_PREVIEW_MIN_VRAM_MB },
    runs: listFlashRuns(ds.id).map(r => flashRunSummary(r, r.run === live || flashRunLiveOnWorker(r.run))),
    activeRun: live,
    remoteActive: flashDatasetOnWorker(ds.id),
    ditModelInstalled: !!resolveFlashDitModel(),
    previewSongs: flashPreviewSongs(samples),
  };
}

/** The chips' block: cheap on purpose (no source scan; it runs for every row of the dataset list). */
export function readFlashDatasetAssets(ds: TrainingDatasetRow, runs: readonly FlashRunInfo[] = listFlashRuns(ds.id)): FlashDatasetAssets {
  const corpus = readFlashCorpus(ds.slug);
  return { prepared: !!corpus, songs: corpus?.songs ?? 0, trained: runs.some(r => r.steps.length > 0), runs: runs.length };
}
