// A queued job names its adapters when it is submitted. By its turn they may have
// moved, and the engine fails such a job without saying which file it wanted
// (GH #532). Backends call this before anything loads.
import fs from 'node:fs';
import path from 'node:path';

export interface AdapterFile {
  /** What the user picked it as: LM, DiT, AR, NAR... */
  slot: string;
  path: string | undefined;
}

/** The weights the engine looks for in an adapter folder (hot-step-server.cpp). */
const FOLDER_WEIGHTS = ['adapter_model.safetensors', 'lokr_weights.safetensors'];

function isFile(file: string): boolean {
  try { return fs.statSync(file).isFile(); } catch { return false; }
}

/** Throws, naming every adapter that is gone. A registry name or a relative path
 *  is the engine's to resolve, so only absolute paths are checked. */
export function requireAdapterFiles(engine: string, adapters: readonly AdapterFile[]): void {
  const missing = adapters.filter(({ path: p }) => p
    // win32 also accepts POSIX roots, and catches a Windows path no Docker mapping covers.
    && path.win32.isAbsolute(p)
    && !isFile(p) && !FOLDER_WEIGHTS.some(name => isFile(path.join(p, name))));
  if (!missing.length) return;
  throw new Error(missing.map(({ slot, path: p }) =>
    `${engine} ${slot} adapter not found: ${path.win32.basename(p!)} (${p})`).join('; ')
    + '. It may have been moved, renamed or deleted. Pick it again and resubmit.');
}
