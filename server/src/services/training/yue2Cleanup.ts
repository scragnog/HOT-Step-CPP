// yue2Cleanup.ts — after a refinement rung is chosen as the final adapter,
// reclaim the disk around it: prepared caches, the run's other checkpoints,
// the dataset's other joint runs, the chosen resume file, and the
// other rungs' previews. Never source audio, sidecars, labels or captions
// (preparedDataReset already draws that line), and never the chosen rung's
// adapter files.
import fs from 'fs';
import { randomUUID } from 'node:crypto';
import path from 'path';
import { listPreparedCaches, clearPreparedCaches } from './preparedDataReset.js';
import { listYue2AitkRuns, yue2RunFinished, setYue2RunFinished, withYue2RunLock } from './yue2AitkRuns.js';
import { listYue2JointPreviews, pruneYue2JointPreviews } from './yue2JointPreview.js';
import { archiveYue2TrainLogs, noteYue2TrainLog } from './datasetProfile.js';
import { refreshYue2PresetsForJointCheckpoint } from './lyricStudioExport.js';
import { deleteYue2Run } from './yue2Mirror.js';

export interface Yue2CleanupItem { count: number; bytes: number; detail?: string[] }
export interface Yue2CleanupPlan {
  run: string; step: number; keep: string;
  caches: Yue2CleanupItem;
  otherCheckpoints: Yue2CleanupItem;
  otherRuns: Yue2CleanupItem;
  resume: Yue2CleanupItem;
  otherPreviews: Yue2CleanupItem;
}
export interface Yue2CleanupSteps { arStep?: number; narStep?: number }
type Dataset = { id: string; slug: string; sourceDir: string; lyricsSetId?: number };
type CleanupPick = Yue2CleanupSteps & { blind?: boolean; blindLabel?: string; revalidate?: () => void };

export interface Yue2CleanupChoice { caches?: boolean; otherCheckpoints?: boolean; otherRuns?: boolean; resume?: boolean; otherPreviews?: boolean }

export function dirBytes(p: string): number {
  let total = 0;
  try {
    for (const e of fs.readdirSync(p, { withFileTypes: true })) {
      const f = path.join(p, e.name);
      if (e.isDirectory()) total += dirBytes(f);
      else if (e.isFile()) { try { total += fs.statSync(f).size; } catch { /* vanished */ } }
    }
  } catch { /* missing */ }
  return total;
}

function weightInode(file: string): string {
  const st = fs.lstatSync(file, { bigint: true });
  if (!st.isFile() || st.ino === 0n) throw new Error('Checkpoint weight is not an identifiable regular file');
  return `${st.dev}:${st.ino}`;
}

export function sameYue2Weight(a: string, b: string): boolean {
  try { return weightInode(a) === weightInode(b); } catch { return false; }
}

/** A hard-linked file frees space only when the last name is removed. A
 * selected inode can also gain a surviving name when we assemble the pair. */
export function freedBytes(targets: string[], retained = new Set<string>()): number {
  const links = new Map<string, { size: number; nlink: bigint; seen: bigint }>();
  let total = 0;
  const walk = (p: string): void => {
    try {
      const st = fs.lstatSync(p, { bigint: true });
      if (st.isDirectory()) {
        for (const name of fs.readdirSync(p)) walk(path.join(p, name));
      } else if (st.isFile()) {
        const id = `${st.dev}:${st.ino}`;
        if (retained.has(id)) return;
        if (st.nlink <= 1n) { total += Number(st.size); return; }
        const hit = links.get(id) ?? { size: Number(st.size), nlink: st.nlink, seen: 0n };
        hit.seen += 1n; links.set(id, hit);
      }
    } catch { /* vanished */ }
  };
  for (const target of new Set(targets.map(p => path.resolve(p)))) walk(target);
  for (const hit of links.values()) if (hit.seen === hit.nlink) total += hit.size;
  return total;
}
const fileBytes = (p?: string) => { try { return p ? fs.statSync(p).size : 0; } catch { return 0; } };

function locate(ds: Dataset, runId: string, step: number, { arStep = step, narStep = step }: Yue2CleanupSteps) {
  const runs = listYue2AitkRuns(ds.id, ds.slug);
  const run = runs.find(r => r.jobId === runId);
  if (!run) throw new Error('Unknown run');
  const checkpoint = (at: number) => {
    const c = run.checkpoints.find(c => c.step === at);
    if (!c?.arPath || !c.narPath) throw new Error(`No complete checkpoint at step ${at}`);
    return { ...c, arPath: c.arPath, narPath: c.narPath };
  };
  const anchor = checkpoint(step);
  const ar = arStep === step ? anchor : checkpoint(arStep);
  const nar = narStep === step ? anchor : checkpoint(narStep);
  const retained = new Set<string>();
  let replaceAr = false;
  if (arStep !== narStep) {
    const arId = weightInode(ar.arPath);
    retained.add(arId);
    retained.add(weightInode(nar.narPath));
    replaceAr = arId !== weightInode(nar.arPath);
  }
  const otherDirs = run.checkpoints.filter(c => c.step !== narStep).map(c => c.dir);
  // A different planner invalidates the decoder rung's resumable training state.
  const resumePath = replaceAr ? undefined : nar.optimizerPath;
  const extraFiles = replaceAr ? [nar.arPath, ...(nar.optimizerPath ? [nar.optimizerPath] : [])] : [];
  const otherRuns = runs.filter(r => r.jobId !== runId && r.status !== 'running' && !yue2RunFinished(r.output));
  return { run, runs, ar, nar, replaceAr, retained, resumePath, otherDirs, extraFiles, otherRuns };
}

export function planYue2Cleanup(ds: Dataset, runId: string, step: number, steps: Yue2CleanupSteps = {}): Yue2CleanupPlan {
  return buildPlan(ds, runId, step, locate(ds, runId, step, steps));
}

function buildPlan(ds: Dataset, runId: string, step: number, target: ReturnType<typeof locate>): Yue2CleanupPlan {
  const { run, nar, retained, otherDirs, extraFiles, otherRuns, resumePath } = target;
  const caches = listPreparedCaches(ds.slug, ds.sourceDir);
  const previews = listYue2JointPreviews(run.output).filter(p => p.step !== nar.step);
  const previewBytes = previews.reduce((s, p) => s + (p.file ? fileBytes(path.join(run.output, 'previews', p.file)) : 0), 0);
  return {
    run: runId, step, keep: nar.dir,
    caches: { count: caches.length, bytes: caches.reduce((s, c) => s + c.bytes, 0), detail: caches.map(c => c.name) },
    otherCheckpoints: { count: otherDirs.length, bytes: freedBytes([...otherDirs, ...extraFiles], retained) },
    otherRuns: { count: otherRuns.length, bytes: freedBytes(otherRuns.map(r => r.output)), detail: otherRuns.map(r => path.basename(r.output)) },
    resume: { count: resumePath ? 1 : 0, bytes: resumePath ? freedBytes([resumePath]) : 0 },
    otherPreviews: { count: previews.length, bytes: previewBytes },
  };
}

/** Holds the run's lock throughout, so a mirror pass never copies files back
 *  into a run while cleanup is deleting them. */
export function runYue2Cleanup(ds: Dataset, runId: string, step: number, choice: Yue2CleanupChoice,
  pick: CleanupPick = {}): Promise<{ freedBytes: number; done: string[]; finishError?: string }> {
  return withYue2RunLock(runId, () => cleanupLocked(ds, runId, step, choice, pick));
}

async function cleanupLocked(ds: Dataset, runId: string, step: number, choice: Yue2CleanupChoice,
  pick: CleanupPick): Promise<{ freedBytes: number; done: string[]; finishError?: string }> {
  pick.revalidate?.();
  const keepingEverything = !Object.values(choice).some(Boolean);
  const target = locate(ds, runId, step, keepingEverything ? {} : pick);
  const { run, runs, ar, nar, replaceAr, retained, resumePath, otherDirs, extraFiles, otherRuns } = target;
  if (run.status === 'running') throw new Error('This run is still training');
  if (pick.blind && (!pick.blindLabel || pick.blindLabel !== run.blindLabels?.[step])) throw new Error('Blind label does not match the chosen checkpoint');
  const plan = buildPlan(ds, runId, step, target);
  const checkpointTargets = choice.otherCheckpoints ? [...otherDirs, ...extraFiles] : [];
  const runTargets = choice.otherRuns ? otherRuns.map(r => r.output) : [];
  let freed = freedBytes([...checkpointTargets, ...runTargets, ...(choice.resume && resumePath ? [resumePath] : [])], retained);
  const done: string[] = [];
  if (ar.step !== step || nar.step !== step) {
    const known = runs.flatMap(r => r.checkpoints).flatMap(c => [c.arPath, c.narPath].filter((v): v is string => !!v));
    const link = (arPath: string) => {
      const result = refreshYue2PresetsForJointCheckpoint(ds, arPath, nar.narPath, known);
      if (!result.linked) throw new Error(`Could not link the selected adapter: ${result.error ?? 'unknown error'}`);
    };
    // Keep the final pair discoverable as one checkpoint. Stage the chosen
    // inode first so a filesystem that refuses the link leaves both rungs
    // and their adapter references alone.
    if (choice.otherCheckpoints && replaceAr) {
      const temporary = path.join(nar.dir, `.cleanup-${randomUUID()}`);
      try {
        fs.linkSync(ar.arPath, temporary);
        link(ar.arPath);
        fs.renameSync(temporary, nar.arPath);
      } finally { fs.rmSync(temporary, { force: true }); }
      if (nar.optimizerPath) fs.rmSync(nar.optimizerPath, { force: true });
    }
    link(choice.otherCheckpoints ? nar.arPath : ar.arPath);
  }
  // The chosen run's loss curve, kept with the dataset: run folders get moved
  // and deleted by hand later, and calibration reads the curve per album.
  let archivedSegs: string[] = [];
  try { archivedSegs = archiveYue2TrainLogs(ds.slug, run.jobId, run.output); }
  catch (err: any) { console.warn(`[Training] YuE2 cleanup: could not archive the loss log of ${runId}: ${err?.message || err}`); }
  try { noteYue2TrainLog(ds.slug, run.jobId, { output: run.output, keptStep: step, status: 'finished', segments: archivedSegs }); }
  catch (err: any) { console.warn(`[Training] YuE2 cleanup: could not note the loss log of ${runId}: ${err?.message || err}`); }
  if (choice.otherRuns) {
    for (const r of otherRuns) await deleteYue2Run(r.jobId);
    done.push(`${plan.otherRuns.count} other run(s)`);
  }
  if (choice.otherCheckpoints) {
    for (const dir of otherDirs) fs.rmSync(dir, { recursive: true, force: true });
    done.push(`${plan.otherCheckpoints.count} other checkpoint(s)`);
  }
  if (choice.otherPreviews) {
    pruneYue2JointPreviews(run.output, nar.step);
    freed += plan.otherPreviews.bytes; done.push(`${plan.otherPreviews.count} other preview(s)`);
  }
  if (choice.resume && resumePath) {
    fs.rmSync(resumePath, { force: true });
    done.push('resume file');
  }
  if (choice.caches) {
    clearPreparedCaches(ds.slug, ds.sourceDir);
    freed += plan.caches.bytes; done.push(`${plan.caches.count} cache folder(s)`);
  }
  // Whatever the choice flags ("Keep everything" included), the ladder ends
  // here: the run stays where it is and is marked finished, which keeps it
  // off the Review page's Finish list and out of later otherRuns sweeps.
  const finished = { pickedStep: step, pickedBlind: pick.blind === true, pickedLabel: pick.blind ? pick.blindLabel! : '',
    ...(ar.step !== step || nar.step !== step ? { arStep: ar.step, narStep: nar.step } : {}) };
  try { setYue2RunFinished(run.output, finished); }
  catch (err: any) {
    const finishError = `Cleanup completed, but the run could not be marked finished: ${err?.message || err}`;
    console.warn(`[Training] YuE2 cleanup: ${finishError}`);
    return { freedBytes: freed, done, finishError };
  }
  return { freedBytes: freed, done };
}
