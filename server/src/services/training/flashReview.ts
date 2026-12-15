// training/flashReview.ts — the listening test on a Flash LM run's ladder, the same one MM3
// and YuE2 have: blind rung letters (flashRuns.ts), likeness and corruption scores with notes
// per checkpoint, one album verdict per run, and cleanup once a rung is chosen.
//
// Scores live in their own tables (flash_rung_scores, flash_album_scores), so one family's
// verdicts never feed another's calibration. The routes (flashLadder.ts) hold the dataset's
// review lock and the stale checks.

import fs from 'node:fs';
import path from 'node:path';
import { getDb } from '../../db/database.js';
import type { FlashAlbumScore, FlashRungScore, FlashTrainedDirection } from '../../contracts/flashTraining.js';
import { removeSync } from '../fsRemove.js';
import { flashAdapterFile, flashStateFile } from './flashTrain.js';
import { flashBlindLabels, lossAt, readFlashLog, type FlashRunInfo } from './flashRuns.js';
import { flashPreviewDir, listFlashPreviews } from './flashPreview.js';
import { dirBytes, type Yue2CleanupChoice, type Yue2CleanupItem, type Yue2CleanupPlan } from './yue2Cleanup.js';

type Ds = { id: string; slug: string };

const rungRow = (r: Record<string, unknown>): FlashRungScore => ({
  run: r.run as string, step: r.step as number, checkpointDir: r.checkpoint_dir as string, loss: r.loss as number | null,
  likeness: r.likeness as number | null, corruption: r.corruption as number | null, notes: (r.notes as string) ?? '',
  blind: r.blind === 1, blindLabel: (r.blind_label as string) ?? '', updatedAt: r.updated_at as string,
});
const clamp = (v: unknown) => { const n = Number(v); return Number.isInteger(n) && n >= 1 && n <= 5 ? n : null; };
const direction = (v: unknown): FlashTrainedDirection | null => v === 'under' || v === 'right' || v === 'over' ? v : null;
const note = (v: unknown) => String(v).slice(0, 4000);

/** A rung's score key: the adapter file, which is unique per run and step. */
const rungKey = (run: Pick<FlashRunInfo, 'dir'>, step: number) => flashAdapterFile(run.dir, step);

export function listFlashRungScores(datasetId: string, runName: string): FlashRungScore[] {
  return (getDb().prepare('SELECT * FROM flash_rung_scores WHERE dataset_id = ? AND run = ? ORDER BY step')
    .all(datasetId, runName) as Array<Record<string, unknown>>).map(rungRow);
}

/** Upsert the judgement on one checkpoint. A field the client did not send keeps its stored value;
 *  a blind rating must name the step's own letter. */
export function scoreFlashRung(ds: Ds, run: FlashRunInfo,
  input: { step: number; likeness?: number | null; corruption?: number | null; notes?: string; blind?: boolean; blindLabel?: string }): FlashRungScore {
  if (!run.steps.includes(input.step)) throw new Error(`No checkpoint at step ${input.step}`);
  const key = rungKey(run, input.step);
  const db = getDb();
  const prior = db.prepare('SELECT * FROM flash_rung_scores WHERE checkpoint_dir = ?').get(key) as Record<string, unknown> | undefined;
  const was = prior ? rungRow(prior) : null;
  const rated = input.likeness !== undefined || input.corruption !== undefined;
  if (rated && input.blind === true && (!input.blindLabel || input.blindLabel !== flashBlindLabels(run.dir, run.run, run.steps)[input.step]))
    throw new Error('Blind label does not match this checkpoint');
  const blind = rated ? input.blind === true : !!was?.blind;
  db.prepare(`INSERT INTO flash_rung_scores (checkpoint_dir, dataset_id, dataset_slug, run, step, loss, likeness, corruption, notes, blind, blind_label)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(checkpoint_dir) DO UPDATE SET loss = excluded.loss, likeness = excluded.likeness, corruption = excluded.corruption,
      notes = excluded.notes, blind = excluded.blind, blind_label = excluded.blind_label, updated_at = datetime('now')`)
    .run(key, ds.id, ds.slug, run.run, input.step, lossAt(readFlashLog(run.dir).loss, input.step) ?? null,
      input.likeness === undefined ? (was?.likeness ?? null) : clamp(input.likeness),
      input.corruption === undefined ? (was?.corruption ?? null) : clamp(input.corruption),
      input.notes === undefined ? (was?.notes ?? '') : note(input.notes),
      blind ? 1 : 0, rated ? (blind ? input.blindLabel! : '') : (was?.blindLabel ?? ''));
  return rungRow(db.prepare('SELECT * FROM flash_rung_scores WHERE checkpoint_dir = ?').get(key) as Record<string, unknown>);
}

export function deleteFlashRunScores(datasetId: string, runName: string): void {
  const db = getDb();
  db.prepare('DELETE FROM flash_rung_scores WHERE dataset_id = ? AND run = ?').run(datasetId, runName);
  db.prepare('DELETE FROM flash_album_scores WHERE run = ?').run(runName);
}

export function getFlashAlbumScore(runName: string): FlashAlbumScore | null {
  const r = getDb().prepare('SELECT * FROM flash_album_scores WHERE run = ?').get(runName) as Record<string, unknown> | undefined;
  return r ? { run: r.run as string, score: r.score as number | null, instruments: direction(r.instruments), vocals: direction(r.vocals),
    notes: (r.notes as string) ?? '', updatedAt: r.updated_at as string } : null;
}

export function scoreFlashAlbum(ds: Ds, runName: string,
  input: { score?: number | null; instruments?: string | null; vocals?: string | null; notes?: string }): FlashAlbumScore {
  const prior = getFlashAlbumScore(runName);
  getDb().prepare(`INSERT INTO flash_album_scores (run, dataset_id, dataset_slug, score, instruments, vocals, notes) VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(run) DO UPDATE SET score = excluded.score, instruments = excluded.instruments, vocals = excluded.vocals, notes = excluded.notes, updated_at = datetime('now')`)
    .run(runName, ds.id, ds.slug,
      input.score === undefined ? (prior?.score ?? null) : clamp(input.score),
      input.instruments === undefined ? (prior?.instruments ?? null) : direction(input.instruments),
      input.vocals === undefined ? (prior?.vocals ?? null) : direction(input.vocals),
      input.notes === undefined ? (prior?.notes ?? '') : note(input.notes));
  return getFlashAlbumScore(runName)!;
}

// ── cleanup ──────────────────────────────────────────────────────────────

const inside = (root: string, p: string): boolean => {
  const rel = path.relative(path.resolve(root), path.resolve(p));
  return !!rel && !rel.startsWith('..') && !path.isAbsolute(rel);
};

/** Every file cleanup may remove for the chosen step: the other rungs' adapters and states (375 MB
 *  each at rank 32), this run's chosen state (the run can no longer be continued), and the
 *  other rungs' takes (the base take stays: the reference every rung is heard against). */
function parts(run: FlashRunInfo, step: number) {
  if (!run.steps.includes(step)) throw new Error(`No checkpoint at step ${step}`);
  if (fs.lstatSync(run.dir).isSymbolicLink()) throw new Error(`Refusing to clean up a linked run folder: ${run.dir}`);
  const files = (steps: number[]) => steps.flatMap(s => [flashAdapterFile(run.dir, s), flashStateFile(run.dir, s)]).filter(f => fs.existsSync(f));
  const others = files(run.steps.filter(s => s !== step));
  // A state with no adapter of its own step (a pause that lost its adapter) is still another rung's.
  const strayStates = run.stateSteps.filter(s => s !== step && !run.steps.includes(s)).map(s => flashStateFile(run.dir, s)).filter(f => fs.existsSync(f));
  const resume = [flashStateFile(run.dir, step)].filter(f => fs.existsSync(f));
  const previewsDir = flashPreviewDir(run.dir);
  const previews = listFlashPreviews(run.dir).filter(v => !v.base && v.step !== step && !v.pruned);
  for (const f of [...others, ...strayStates, ...resume, ...previews.map(v => path.join(previewsDir, v.file))]) {
    if (!inside(run.dir, f) || fs.lstatSync(f).isSymbolicLink()) throw new Error(`Refusing to clean up a path outside the run folder: ${f}`);
  }
  return { others: [...others, ...strayStates], resume, previewsDir, previews };
}

const size = (files: string[]) => files.reduce((s, f) => { try { return s + fs.statSync(f).size; } catch { return s; } }, 0);

export function planFlashCleanup(run: FlashRunInfo, step: number, otherRuns: Yue2CleanupItem): Yue2CleanupPlan {
  const { others, resume, previews, previewsDir } = parts(run, step);
  return {
    run: run.run, step, keep: flashAdapterFile(run.dir, step),
    caches: { count: 0, bytes: 0 },
    otherCheckpoints: { count: others.length, bytes: size(others), detail: others.map(f => path.basename(f)) },
    otherRuns,
    resume: { count: resume.length, bytes: size(resume) },
    otherPreviews: { count: previews.length, bytes: size(previews.map(v => path.join(previewsDir, v.file))) },
  };
}

/** Delete what `choice` names (other runs are the route's: each is re-checked under its own lock). */
export function runFlashCleanup(run: FlashRunInfo, step: number, choice: Yue2CleanupChoice): { freedBytes: number; done: string[] } {
  const { others, resume, previews, previewsDir } = parts(run, step);
  let freed = 0; const done: string[] = [];
  if (choice.otherCheckpoints && others.length) {
    freed += size(others); for (const f of others) removeSync(f, { force: true });
    done.push(`${others.length} other checkpoint file(s)`);
  }
  if (choice.otherPreviews && previews.length) {
    for (const v of previews) {
      const wav = path.join(previewsDir, v.file);
      freed += size([wav]);
      const { audioUrl: _url, ...rec } = v;
      fs.writeFileSync(`${wav}.json`, JSON.stringify({ ...rec, pruned: true }, null, 2), 'utf8');
      removeSync(wav, { force: true });
    }
    done.push(`${previews.length} other preview(s)`);
  }
  if (choice.resume && resume.length) {
    freed += size(resume); for (const f of resume) removeSync(f, { force: true });
    done.push('resume state');
  }
  return { freedBytes: freed, done };
}

/** Bytes of a whole run folder, for the other-runs item. */
export const flashRunBytes = (run: Pick<FlashRunInfo, 'dir'>): number => dirBytes(run.dir);
