// training/diskSpace.ts — free room on the drive that holds the adapters.
//
// A full drive used to surface as the trainer's bare "cannot write …", once per
// queued dataset. Runs are now refused before they start, and a write failure
// on a full drive says what happened. The batch runner pauses on both, by the
// DISK_FULL prefix.

import fs from 'node:fs';
import path from 'node:path';
import { config } from '../../config.js';
import type { FlashRecipe } from '../../contracts/flashTraining.js';

export const DISK_FULL = 'Disk full:';

const GiB = 1024 ** 3;
/** Under this, a failed write is put down to the drive: no file a save writes is bigger. */
const FULL_BYTES = 2 * GiB;
/** ponytail: one floor for the YuE2, HeartMuLa and MM3 queues. Size them per recipe, as Flash is, if it pauses too late. */
export const BATCH_MIN_FREE_BYTES = 5 * GiB;

/** A Flash run keeps an adapter and a resume state at every save: at rank 64 about
 *  1 GiB for the LM and 0.3 GiB for the DiT (a 1,000-step run wrote 6.6 GB). The
 *  extra 2 GiB covers Plan & score and the takes. */
export function flashDiskNeed(recipe: Pick<FlashRecipe, 'steps' | 'saveEvery' | 'rank' | 'ditSteps'>, dit: boolean, fromStep = 0): number {
  const saves = (to: number) => Math.ceil(Math.max(0, to - fromStep) / recipe.saveEvery);
  const atRank64 = saves(recipe.steps) + (dit ? 0.3 * saves(recipe.ditSteps ?? recipe.steps) : 0);
  return (atRank64 * recipe.rank / 64 + 2) * GiB;
}

/** null when the drive cannot be read: an unknown reading never blocks a run. */
function adapterFreeBytes(): number | null {
  let dir = path.resolve(config.aceServer.adapters);
  while (!fs.existsSync(dir) && path.dirname(dir) !== dir) dir = path.dirname(dir);
  try { const s = fs.statfsSync(dir); return s.bavail * s.bsize; } catch { return null; }
}

const gb = (bytes: number) => `${(bytes / GiB).toFixed(1)} GB`;

/** Why a run needing `needBytes` cannot start, or null when there is room. */
export function adapterDiskShortfall(needBytes: number): string | null {
  const free = adapterFreeBytes();
  if (free === null || free >= needBytes) return null;
  return `${DISK_FULL} the drive holding ${config.aceServer.adapters} has ${gb(free)} free, and training needs about ${gb(needBytes)}. Free some space, then try again or press Resume.`;
}

/** A write failure on a full adapter drive, in plain words. Anything else unchanged. */
export function plainDiskError(message: string): string {
  if (message.startsWith(DISK_FULL) || !/ENOSPC|no space left|disk full|cannot write|write failed/i.test(message)) return message;
  const free = adapterFreeBytes();
  if (free === null || free >= FULL_BYTES) return message;
  return `${DISK_FULL} the drive holding ${config.aceServer.adapters} has only ${gb(free)} free. Free some space, then try again or press Resume. (${message})`;
}
