#!/usr/bin/env npx tsx
// yue2-eval.ts — the YuE2 measurement harness (audit row 0, section 8 of
// docs/dev/yue2-training-audit/README.md).
//
//   npx tsx server/scripts/yue2-eval.ts render <config.json>
//   npx tsx server/scripts/yue2-eval.ts report <experiment-folder>
//   npx tsx server/scripts/yue2-eval.ts scoresheet <experiment-folder>
//
// `render` runs an experiment matrix (arms x panel tracks x takes) through the
// app's own generate path, writes numbered WAVs, results.jsonl, a pinned
// manifest.json, a blinded study.json + ear-test index.html, and then runs the
// report. It is idempotent: a planned render whose WAV and result row already
// exist is skipped, so an interrupted matrix resumes by running it again.
//
// Each render also pulls the planner code sidecar (`/audio/<stem>.semantic.json`)
// into `renders/<id>.semantic.json`; the report compares those code sequences
// with the training manifests' `semantic_tokens` (saved once as
// `training-semantic.json`) and fails a render that replays a training run.
//
// Config (paths are relative to the config file's folder):
//   {
//     id, outDir, panel, tracks?, trainingManifests?,
//     arms: [{ id, label, kind: "base"|"adapter", ar?, nar?, arMeters?, narMeters? }],
//     takes, seedBase, mode: "noise-floor"|"superiority",
//     primary: { arm, reference, minDelta?, maxQualityDrop?, maxNoise? },
//     models?: { lm, vae }, title?, intro?, align?, minDurationSec?, maxDurationSec?
//   }
//
// Needs the app running (Node :3001, engine :8085) with YuE2 as the active
// backend. It changes the YuE2 model picks and restores the user's picks in a
// finally block. The earmarked ear scores are the user's; without scores.json
// the report stops at "incomplete" after the T0 gates and arm summary.
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  analyzeEval, buildStudy, gateReasons, hashPanel, leakageHits, panelTracksFor, pinnedFields,
  plannedRenders, renderId, renderMarkdown, seedFor, sha256Hex, validatePanel, wavStats,
  type DictionScore, type EvalArm, type EvalManifest, type EvalPanel, type EvalPrimary,
  type PanelTrack, type RenderRow, type ScoresFile, type Study, type TrainingCodeSequence,
} from '../src/services/training/yue2EvalReport.js';

const APP = process.env.HOTSTEP_URL || 'http://localhost:3001';
const ENGINE = process.env.ACE_URL || 'http://127.0.0.1:8085';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '../..');
const SCORESHEET_MAKER = path.join(REPO_ROOT, '.claude/skills/ear-test-scoresheet/make-scoresheet.mjs');

interface EvalConfig {
  id: string;
  outDir: string;
  panel: string;
  tracks?: string[];
  trainingManifests?: string[];
  arms: EvalArm[];
  takes?: number;
  seedBase?: number;
  mode?: 'superiority' | 'noise-floor';
  primary: EvalPrimary;
  models?: { lm?: string; vae?: string };
  title?: string;
  intro?: string;
  align?: boolean;
  minDurationSec?: number;
  maxDurationSec?: number;
}

function die(message: string): never {
  console.error(`\nERROR: ${message}`);
  process.exit(1);
}

function resolveFrom(baseDir: string, p: string): string {
  return path.isAbsolute(p) ? p : path.resolve(baseDir, p);
}

function writeAtomic(file: string, data: string | Uint8Array): void {
  const tmp = `${file}.tmp-${process.pid}`;
  fs.writeFileSync(tmp, data);
  fs.renameSync(tmp, file);
}

function readJson<T>(file: string, fallback: T): T {
  try { return JSON.parse(fs.readFileSync(file, 'utf8')) as T; } catch { return fallback; }
}

function readRows(file: string): RenderRow[] {
  if (!fs.existsSync(file)) return [];
  const rows: RenderRow[] = [];
  for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try { rows.push(JSON.parse(trimmed) as RenderRow); } catch { /* torn last line from a crash */ }
  }
  return rows;
}

function writeRows(file: string, rows: Map<string, RenderRow>): void {
  const text = [...rows.values()].map(r => JSON.stringify(r)).join('\n') + (rows.size ? '\n' : '');
  writeAtomic(file, text);
}

const json = async (res: Response): Promise<any> => {
  const text = await res.text();
  if (!res.ok) throw new Error(`${res.status} ${text.slice(0, 300)}`);
  return text ? JSON.parse(text) : null;
};

let token = '';
async function authToken(): Promise<string> {
  if (!token) token = (await json(await fetch(`${APP}/api/auth/auto`))).token;
  return token;
}

const authHeaders = () => ({ Authorization: `Bearer ${token}` });

async function engineReady(): Promise<void> {
  for (let waited = 0; ; waited += 15) {
    const h = await fetch(`${APP}/api/health`).then(r => r.json()).catch(() => null);
    if (h?.engine?.ready) return;
    if (waited % 300 === 0) console.error(`engine not ready (${h?.engine?.bootStatus ?? 'app unreachable'}); waiting`);
    await new Promise(r => setTimeout(r, 15_000));
  }
}

async function selectModels(selection: Record<string, string>): Promise<void> {
  await json(await fetch(`${APP}/api/backends/models`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ backend: 'yue2', selection }),
  }));
}

async function renderOne(title: string, caption: string, lyrics: string, seed: number): Promise<{ jobId: string; bytes: Buffer; name: string }> {
  const { jobId } = await json(await fetch(`${APP}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify({
      prompt: caption, lyrics, seed, randomSeed: false, batchSize: 1,
      title, expectedBackend: 'yue2',
    }),
  }));
  // An engine restart mid-render leaves the app polling a job the new engine
  // never heard of: watch the engine and cap a stalled render (same guards as
  // yue2-ladder.mjs).
  const deadline = Date.now() + 10 * 60_000;
  let enginePaused = false;
  const cancel = () => fetch(`${APP}/api/generate/cancel/${jobId}`, { method: 'POST', headers: authHeaders() }).catch(() => {});
  for (;;) {
    if (Date.now() > deadline) { await cancel(); throw new Error(`render ${jobId} stalled for 10 min; cancelled`); }
    const ready = (await fetch(`${APP}/api/health`).then(r => r.json()).catch(() => null))?.engine?.ready;
    if (!ready) enginePaused = true;
    else if (enginePaused) { await cancel(); throw new Error(`render ${jobId} was cut off by an engine restart; cancelled`); }
    const s = await json(await fetch(`${APP}/api/generate/status/${jobId}`, { headers: authHeaders() }));
    if (s.status === 'succeeded') {
      const url = (s.result?.audioUrls ?? s.audioUrls ?? [])[0];
      if (!url) throw new Error(`render ${jobId} succeeded without audio`);
      const res = await fetch(url.startsWith('http') ? url : `${APP}${url}`, { headers: authHeaders() });
      if (!res.ok) throw new Error(`audio download ${res.status}`);
      return { jobId, bytes: Buffer.from(await res.arrayBuffer()), name: path.basename(String(url).split('?')[0]) };
    }
    if (s.status === 'failed' || s.status === 'cancelled') throw new Error(`render ${jobId} ${s.status}: ${s.error ?? ''}`);
    await new Promise(r => setTimeout(r, 3000));
  }
}

/** Diction from the engine's forced aligner (T3 secondary, never primary). */
async function alignDiction(bytes: Uint8Array, name: string, lyrics: string): Promise<DictionScore> {
  const form = new FormData();
  form.append('audio', new Blob([new Uint8Array(bytes)]), name);
  form.append('lyrics', lyrics);
  const out = await json(await fetch(`${ENGINE}/yue2/align`, { method: 'POST', body: form }));
  const words = Array.isArray(out) ? out : out.words ?? [];
  const scores = words.map((w: { score?: number }) => w.score).filter(Number.isFinite) as number[];
  if (!scores.length) return { words: 0 };
  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  return { words: scores.length, mean: +mean.toFixed(4), low: +(scores.filter(s => s < 0.2).length / scores.length).toFixed(4) };
}

/** Pull the planner code sidecar beside the rendered WAV (never fatal). */
async function saveRenderSemantic(outDir: string, id: string, audioName: string): Promise<{ sha256: string; count: number } | null> {
  const stem = audioName.replace(/\.[^.]+$/, '');
  try {
    const res = await fetch(`${APP}/audio/${encodeURIComponent(stem + '.semantic.json')}`);
    if (!res.ok) return null;
    const codes = JSON.parse(await res.text()) as unknown;
    if (!Array.isArray(codes) || !codes.length || !codes.every(c => Number.isInteger(c))) return null;
    const text = JSON.stringify(codes);
    writeAtomic(path.join(outDir, 'renders', `${id}.semantic.json`), text);
    return { sha256: sha256Hex(text), count: codes.length };
  } catch { return null; }
}

function readTrainingSemantic(outDir: string): TrainingCodeSequence[] {
  const data = readJson<{ items?: Array<{ id?: string; codes?: number[] }> } | null>(path.join(outDir, 'training-semantic.json'), null);
  const out: TrainingCodeSequence[] = [];
  for (const item of data?.items ?? []) {
    if (item?.id && Array.isArray(item.codes) && item.codes.length) out.push({ id: String(item.id), codes: item.codes });
  }
  return out;
}

function readRenderCodes(outDir: string, rows: RenderRow[]): Record<string, number[]> {
  const out: Record<string, number[]> = {};
  for (const row of rows) {
    const rel = row.semanticFile ?? `renders/${row.id}.semantic.json`;
    try {
      const codes = JSON.parse(fs.readFileSync(path.join(outDir, rel), 'utf8'));
      if (Array.isArray(codes) && codes.length && codes.every((c: unknown) => Number.isInteger(c))) out[row.id] = codes as number[];
    } catch { /* no sidecar for this row */ }
  }
  return out;
}

function readMeters(file: string | undefined, baseDir: string, key: 'ar_kl_mean20' | 'nar_drift'): number | null {
  if (!file) return null;
  const full = resolveFrom(baseDir, file);
  try {
    const v = JSON.parse(fs.readFileSync(full, 'utf8'))?.[key];
    return Number.isFinite(v) ? Number(v) : null;
  } catch { return null; }
}

function adapterHash(file: string | undefined, baseDir: string): string | undefined {
  if (!file) return undefined;
  const full = resolveFrom(baseDir, file);
  if (!fs.existsSync(full)) die(`adapter file not found: ${full}`);
  return sha256Hex(fs.readFileSync(full));
}

function writeScoresheet(outDir: string, manifest: EvalManifest): Study {
  const study = buildStudy(manifest);
  const studyPath = path.join(outDir, 'study.json');
  writeAtomic(studyPath, JSON.stringify(study, null, 2) + '\n');
  execFileSync(process.execPath, [SCORESHEET_MAKER, studyPath], { cwd: REPO_ROOT, stdio: 'inherit' });
  return study;
}

function printAnalysis(outDir: string, analysis: ReturnType<typeof analyzeEval>): void {
  console.log(`\n[yue2-eval] ${analysis.id}: ${analysis.status}`);
  console.log(`  ${analysis.verdict.summary}`);
  console.log(`  coverage: ${analysis.coverage.rendered}/${analysis.coverage.planned} rendered, ${analysis.coverage.scored}/${analysis.coverage.planned} fully scored`);
  for (const arm of analysis.arms) {
    console.log(`  arm ${arm.id}: ${arm.renders} renders, ${arm.scored} scored, likeness ${arm.series.likeness ?? '—'}, quality ${arm.series.quality ?? '—'}`);
  }
  const mem = analysis.memorization;
  if (mem.checked) {
    const worst = mem.hits[0];
    console.log(`  memorisation: ${mem.flag} — checked ${mem.checkedRenders} renders, longest replay ${worst ? `${worst.seconds.toFixed(1)}s (${worst.id} vs ${worst.matchId})` : 'none'}`);
  } else {
    console.log('  memorisation: unchecked (no training codes or render code sidecars)');
  }
  console.log(`  report: ${path.join(outDir, 'report.md')}`);
  if (analysis.status === 'incomplete' && fs.existsSync(path.join(outDir, 'index.html'))) {
    console.log(`  score sheet: ${path.join(outDir, 'index.html')} — save scores.json beside it, then run: report ${outDir}`);
  }
}

function writeReport(outDir: string): ReturnType<typeof analyzeEval> {
  const manifest = readJson<EvalManifest | null>(path.join(outDir, 'manifest.json'), null);
  if (!manifest) die(`no manifest.json in ${outDir}`);
  const rows = readRows(path.join(outDir, 'results.jsonl'));
  const scores = readJson<ScoresFile | null>(path.join(outDir, 'scores.json'), null);
  const analysis = analyzeEval({
    manifest, rows, scores,
    trainingCodes: readTrainingSemantic(outDir),
    codesById: readRenderCodes(outDir, rows),
  });
  writeAtomic(path.join(outDir, 'report.json'), JSON.stringify(analysis, null, 2) + '\n');
  writeAtomic(path.join(outDir, 'report.md'), renderMarkdown(analysis, manifest));
  const registry = {
    at: new Date().toISOString(),
    id: manifest.id,
    mode: manifest.mode,
    engineCommit: manifest.engineCommit,
    panelHash: manifest.panelHash,
    pinnedHash: manifest.pinnedHash,
    status: analysis.status,
    verdict: analysis.verdict.summary,
    coverage: analysis.coverage,
  };
  fs.appendFileSync(path.join(outDir, 'registry.jsonl'), JSON.stringify(registry) + '\n');
  printAnalysis(outDir, analysis);
  return analysis;
}

async function cmdRender(configPath: string): Promise<void> {
  const cfgPath = path.resolve(configPath);
  const cfgDir = path.dirname(cfgPath);
  const cfg = JSON.parse(fs.readFileSync(cfgPath, 'utf8')) as EvalConfig;
  if (!cfg.id || !cfg.panel || !Array.isArray(cfg.arms) || !cfg.primary) die('config needs id, panel, arms and primary');
  const outDir = resolveFrom(cfgDir, cfg.outDir || '.');
  fs.mkdirSync(path.join(outDir, 'renders'), { recursive: true });

  const panelPath = resolveFrom(cfgDir, cfg.panel);
  const panel = JSON.parse(fs.readFileSync(panelPath, 'utf8')) as EvalPanel;
  const check = validatePanel(panel, { minTracks: 2 });
  for (const w of check.warnings) console.warn(`[yue2-eval] warning: ${w}`);
  if (check.errors.length) die(`invalid panel ${panelPath}:\n- ${check.errors.join('\n- ')}`);
  let tracks: PanelTrack[] = panel.tracks;
  if (cfg.tracks?.length) {
    const wanted = new Set(cfg.tracks);
    const unknown = cfg.tracks.filter(id => !panel.tracks.some(t => t.id === id));
    if (unknown.length) die(`unknown panel track(s): ${unknown.join(', ')}`);
    tracks = panel.tracks.filter(t => wanted.has(t.id));
  }
  const panelTrackIds = tracks.map(t => t.id);

  if (cfg.trainingManifests?.length) {
    const trainingIds: string[] = [];
    const trainingCodes: TrainingCodeSequence[] = [];
    for (const ref of cfg.trainingManifests) {
      const file = resolveFrom(cfgDir, ref);
      if (!fs.existsSync(file)) die(`training manifest not found: ${file}`);
      const data = JSON.parse(fs.readFileSync(file, 'utf8')) as { items?: Array<{ id?: string; file?: string; semantic_tokens?: number[] }> };
      for (const item of data.items ?? []) {
        const id = String(item.id ?? item.file ?? '');
        trainingIds.push(id);
        if (Array.isArray(item.semantic_tokens) && item.semantic_tokens.length) {
          trainingCodes.push({ id, codes: item.semantic_tokens });
        }
      }
    }
    const hits = leakageHits(panel, trainingIds);
    if (hits.length) {
      die(`panel leakage: ${hits.map(h => `${h.trackId} matches training id "${h.trainingId}"`).join('; ')}`);
    }
    console.log(`[yue2-eval] leakage check: ${trainingIds.length} training ids, ${trainingCodes.length} with code sequences, 0 panel hits`);
    const semPath = path.join(outDir, 'training-semantic.json');
    if (trainingCodes.length && !fs.existsSync(semPath)) {
      writeAtomic(semPath, JSON.stringify({ format: 1, sources: cfg.trainingManifests, items: trainingCodes }) + '\n');
    }
  }

  // The harness runs on the active YuE2 backend and restores the user's picks.
  const backends = await json(await fetch(`${APP}/api/backends`));
  if (backends.activeId !== 'yue2') die(`active backend is "${backends.activeId}", not "yue2" — switch to YuE2 first`);
  await authToken();
  const health = await json(await fetch(`${APP}/api/health`));
  const engineCommit = String(health.commit ?? 'unknown');
  const catalogue = await json(await fetch(`${APP}/api/backends/models?backend=yue2`));
  const defaults = (catalogue?.defaults ?? {}) as Record<string, string>;
  const models: Record<string, string> = { lm: cfg.models?.lm ?? defaults.lm ?? '', vae: cfg.models?.vae ?? defaults.vae ?? '' };

  const armIds = new Set<string>();
  const arms: EvalArm[] = cfg.arms.map(arm => {
    if (!arm.id || !/^[A-Za-z0-9_-]+$/.test(arm.id)) die(`invalid arm id: ${arm.id}`);
    if (armIds.has(arm.id)) die(`duplicate arm id: ${arm.id}`);
    armIds.add(arm.id);
    if (arm.kind !== 'base' && arm.kind !== 'adapter') die(`arm ${arm.id}: kind must be base or adapter`);
    if (arm.kind === 'base') return { id: arm.id, label: arm.label || arm.id, kind: 'base', ar: '', nar: '' };
    const ar = arm.ar ? resolveFrom(cfgDir, arm.ar) : '';
    const nar = arm.nar ? resolveFrom(cfgDir, arm.nar) : '';
    if (!ar && !nar) die(`adapter arm ${arm.id} needs ar or nar`);
    return {
      id: arm.id, label: arm.label || arm.id, kind: 'adapter', ar, nar,
      ...(ar ? { arSha256: adapterHash(ar, cfgDir) } : {}),
      ...(nar ? { narSha256: adapterHash(nar, cfgDir) } : {}),
      ...(arm.arMeters ? { arMeters: resolveFrom(cfgDir, arm.arMeters) } : {}),
      ...(arm.narMeters ? { narMeters: resolveFrom(cfgDir, arm.narMeters) } : {}),
    };
  });
  if (!armIds.has(cfg.primary.arm) || !armIds.has(cfg.primary.reference)) {
    die(`primary arm/reference (${cfg.primary.arm}/${cfg.primary.reference}) must be configured arms`);
  }
  if (cfg.primary.arm === cfg.primary.reference) die('primary arm and reference must differ');

  const takes = Math.max(1, Math.trunc(cfg.takes ?? 2));
  const seedBase = Math.trunc(cfg.seedBase ?? 1000);
  const seeds: Record<string, number> = {};
  arms.forEach((arm, ai) => panel.tracks.forEach((track, ti) => {
    if (!panelTrackIds.includes(track.id)) return;
    for (let take = 1; take <= takes; take++) seeds[renderId(arm.id, track.id, take)] = seedFor(seedBase, ti, ai, take);
  }));
  const promptHashes: Record<string, string> = {};
  for (const t of tracks) promptHashes[t.id] = sha256Hex(`${t.caption}\n\u0000\n${t.lyrics}`);
  const baseManifest = {
    format: 1 as const,
    id: cfg.id,
    title: cfg.title ?? cfg.id,
    intro: cfg.intro ?? 'Play each version, score it 1-5 on every criterion, and save scores.json beside the page.',
    engineCommit,
    panel, panelHash: hashPanel(panel), panelTrackIds,
    arms, takes, seedBase, seeds,
    mode: cfg.mode ?? 'noise-floor',
    primary: cfg.primary,
    models,
    params: { batchSize: 1, randomSeed: false, expectedBackend: 'yue2', maxDurationSec: cfg.maxDurationSec ?? 300 },
    promptHashes,
  };
  const pinned = pinnedFields(baseManifest);
  const manifestPath = path.join(outDir, 'manifest.json');
  const existing = readJson<EvalManifest | null>(manifestPath, null);
  let manifest: EvalManifest;
  if (existing) {
    if (existing.pinnedHash !== pinned) {
      die(`manifest mismatch in ${outDir}: a pinned field changed (panel, arms, models, engine commit or settings). Use a new outDir.`);
    }
    manifest = existing;
    console.log(`[yue2-eval] resuming ${manifest.id} in ${outDir}`);
  } else {
    manifest = { ...baseManifest, createdAt: new Date().toISOString(), pinnedHash: pinned };
    writeAtomic(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
    console.log(`[yue2-eval] started ${manifest.id} in ${outDir}: ${plannedRenders(manifest).length} planned renders`);
  }

  const resultsPath = path.join(outDir, 'results.jsonl');
  const rows = new Map(readRows(resultsPath).map(r => [r.id, r]));
  const planned = plannedRenders(manifest);
  const trackById = new Map(tracks.map(t => [t.id, t]));
  const armById = new Map(manifest.arms.map(a => [a.id, a]));
  const minDurationSec = cfg.minDurationSec ?? 5;
  const maxDurationSec = cfg.maxDurationSec ?? 300;

  const buildRow = async (
    p: (typeof planned)[number], arm: EvalArm, bytes: Buffer, jobId: string | undefined, started: number,
  ): Promise<RenderRow> => {
    const track = trackById.get(p.trackId)!;
    const stats = wavStats(bytes);
    const gateFailures = gateReasons(stats, { minDurationSec, maxDurationSec });
    let diction: DictionScore | undefined;
    if (cfg.align !== false) {
      diction = await alignDiction(bytes, `${p.id}.wav`, track.lyrics).catch((err: Error) => ({ error: String(err.message || err) }));
    }
    return {
      id: p.id, arm: p.arm, trackId: p.trackId, family: p.family, take: p.take, seed: p.seed,
      file: `renders/${p.id}.wav`, sha256: sha256Hex(bytes), bytes: bytes.length,
      durationSec: +stats.durationSec.toFixed(2), peak: +stats.peak.toFixed(4), rms: +stats.rms.toFixed(4),
      clippedSamples: stats.clippedSamples, silent: stats.silent, gateFailures,
      jobId, seconds: Math.round((Date.now() - started) / 1000),
      ar_kl: readMeters(arm.arMeters, cfgDir, 'ar_kl_mean20'),
      nar_drift: readMeters(arm.narMeters, cfgDir, 'nar_drift'),
      ...(diction ? { diction } : {}),
    };
  };

  let rendered = 0, skipped = 0;
  try {
    for (const p of planned) {
      const file = path.join(outDir, 'renders', `${p.id}.wav`);
      const arm = armById.get(p.arm)!;
      const track = trackById.get(p.trackId)!;
      const prior = rows.get(p.id);
      if (prior && fs.existsSync(file)) { skipped++; continue; }
      if (!prior && fs.existsSync(file)) {
        // A crash after the WAV landed but before its row was written.
        const bytes = fs.readFileSync(file);
        const row = await buildRow(p, arm, bytes, undefined, Date.now());
        rows.set(p.id, row);
        writeRows(resultsPath, rows);
        skipped++;
        console.log(`[yue2-eval] adopted ${p.id} (${row.durationSec}s, ${row.gateFailures?.length ? row.gateFailures.join('; ') : 'gates ok'})`);
        continue;
      }
      const started = Date.now();
      let out: { jobId: string; bytes: Buffer; name: string } | undefined;
      for (let attempt = 1; ; attempt++) {
        await engineReady();
        try {
          await selectModels({
            lm: manifest.models.lm ?? '', vae: manifest.models.vae ?? '',
            lmAdapterAr: arm.ar ?? '', lmAdapterNar: arm.nar ?? '',
          });
          out = await renderOne(`${manifest.id} ${p.id}`, track.caption, track.lyrics, p.seed);
          break;
        } catch (err) {
          if (attempt >= 4) throw err;
          console.error(`[yue2-eval] ${p.id} attempt ${attempt} failed (${(err as Error).message}); retrying after 30s`);
          await new Promise(r => setTimeout(r, 30_000));
        }
      }
      writeAtomic(file, out!.bytes);
      const sem = await saveRenderSemantic(outDir, p.id, out!.name);
      const row = await buildRow(p, arm, out!.bytes, out!.jobId, started);
      if (sem) {
        row.semanticFile = `renders/${p.id}.semantic.json`;
        row.semanticSha256 = sem.sha256;
        row.semanticCount = sem.count;
      }
      rows.set(p.id, row);
      writeRows(resultsPath, rows);
      rendered++;
      console.log(`[yue2-eval] ${rendered + skipped}/${planned.length} ${p.id}: ${row.durationSec}s peak ${row.peak} ${row.gateFailures?.length ? `GATE FAIL: ${row.gateFailures.join('; ')}` : 'gates ok'} (${row.seconds}s)`);
    }
  } finally {
    await selectModels({
      lm: defaults.lm ?? '', vae: defaults.vae ?? '',
      lmAdapterAr: defaults.lmAdapterAr ?? '', lmAdapterNar: defaults.lmAdapterNar ?? '',
    }).catch(err => console.error(`restore failed: ${(err as Error).message}`));
  }

  console.log(`[yue2-eval] renders done: ${rendered} new, ${skipped} skipped`);
  writeScoresheet(outDir, manifest);
  writeReport(outDir);
}

function cmdReport(dir: string): void {
  writeReport(path.resolve(dir));
}

function cmdScoresheet(dir: string): void {
  const outDir = path.resolve(dir);
  const manifest = readJson<EvalManifest | null>(path.join(outDir, 'manifest.json'), null);
  if (!manifest) die(`no manifest.json in ${outDir}`);
  writeScoresheet(outDir, manifest);
}

const [cmd = 'render', target = ''] = process.argv.slice(2);
if (!target) die('usage: yue2-eval.ts <render <config.json> | report <folder> | scoresheet <folder>>');
if (cmd === 'render') await cmdRender(target);
else if (cmd === 'report') cmdReport(target);
else if (cmd === 'scoresheet') cmdScoresheet(target);
else die(`unknown command "${cmd}"`);
