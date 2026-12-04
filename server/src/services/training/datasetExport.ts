import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { buildDataset } from './datasetBuilder.js';
import { buildSamples, scanAudioFiles } from './datasetScan.js';
import { isInside, slugify, stemPathFor } from './paths.js';
import type { TrainingDatasetRow } from './types.js';
import { streamZip, type ZipEntry } from '../library/exportZip.js';
import type { Response } from 'express';

/** Plan only source audio and its text sidecars, never prepared caches. */
export async function planDatasetExport(ds: TrainingDatasetRow): Promise<{ entries: ZipEntry[]; cleanup: () => void }> {
  const root = fs.realpathSync(ds.sourceDir);
  const entries: ZipEntry[] = [];
  const names = new Set<string>();
  const add = (file: string, name: string) => {
    const stat = fs.lstatSync(file);
    if (!stat.isFile() || stat.isSymbolicLink()) throw new Error('Dataset contains an unsupported file');
    const key = name.toLowerCase();
    if (names.has(key)) return;
    names.add(key);
    entries.push({ file, name, size: stat.size });
  };
  for (const audio of scanAudioFiles(root, ds.recursive)) {
    const real = fs.realpathSync(audio.absPath);
    if (!isInside(root, real)) throw new Error('Dataset audio is outside its source folder');
    add(audio.absPath, audio.relPath);
    const stem = stemPathFor(audio.absPath);
    for (const suffix of ['.txt', '.caption.txt', '.lyrics.txt', '.mm3.txt', '.yue2.txt', '.abc']) {
      const sidecar = stem + suffix;
      if (fs.existsSync(sidecar)) add(sidecar, path.relative(root, sidecar).split(path.sep).join('/'));
    }
  }
  if (!entries.length) throw new Error('Dataset has no source audio');
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'hotstep-dataset-export-'));
  const cleanup = () => fs.rmSync(temp, { recursive: true, force: true });
  try {
    const manifest = path.join(temp, 'dataset.json');
    const existing = ds.datasetJsonPath || path.join(root, 'dataset.json');
    if (fs.existsSync(existing)) fs.copyFileSync(existing, manifest);
    else await buildDataset(ds, await buildSamples(ds), manifest);
    add(manifest, 'dataset.json');
    return { entries, cleanup };
  } catch (error) {
    cleanup();
    throw error;
  }
}

/** Stream without buffering the archive; release the manifest snapshot on disconnect. */
export async function streamDatasetExport(ds: TrainingDatasetRow, res: Response): Promise<void> {
  const plan = await planDatasetExport(ds);
  res.setHeader('Content-Type', 'application/zip');
  res.setHeader('Content-Disposition', `attachment; filename="${slugify(ds.slug)}.zip"`);
  streamZip(res, plan.entries, error => console.error('[Training] Dataset export failed:', error.message));
  res.once('close', () => {
    setImmediate(() => {
      try { plan.cleanup(); } catch (error) { console.warn('[Training] Could not remove export snapshot:', error); }
    });
  });
}
