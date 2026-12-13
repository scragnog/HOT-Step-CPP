// Unattended Flash DiT LoRA queue for one PC: for each album, prepare tokens and refined latents,
// train an adapter, render the ladder and build the blind sheet. Resumable: finished steps are
// recorded per album in <work>/<album>/steps.json, so a relaunch carries on.
//
//   node overnight-queue.mjs <config.json>      (launch detached: tools\detach.ps1 ...)
//
// Config (a file kept outside the repo; it names the albums and artists):
//   work, flash, python, encoder, head, tok, aceTrain?, ffmpegDir?, ladderSeconds?, listening, deadline (local time,
//   "2026-12-14T09:00:00"), minFreeMiB?, steps?, rank?, lr?,
//   estimate: {refineSecPerAudioSec, trainSecPerStep, renderSec, prepSec},
//   albums: [{id, dataset (dataset.json), artist}]   -- in queue order, extras last.
//
// One GPU job at a time; before each job the runner logs nvidia-smi and waits while UnrealEditor.exe
// is running or free VRAM is under minFreeMiB. An album starts only if its estimated time ends before
// the deadline, and no step starts after it. A failed step is retried once, then the album is
// marked failed and the queue moves on. status.json in <work> holds the per-album summary.
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..', '..', '..');
const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const deadline = new Date(cfg.deadline).getTime();
const est = { refineSecPerAudioSec: 1.2, trainSecPerStep: 2.6, renderSec: 35, prepSec: 600, ...cfg.estimate };
const steps = cfg.steps ?? 2000, rank = cfg.rank ?? 32, lr = cfg.lr ?? '2e-4';
const minFree = cfg.minFreeMiB ?? 12000;
const rungs = [0, steps / 4, steps / 2, steps]; // 0, 500, 1000, 2000 at the 2000-step recipe
const bin = path.join(repo, 'engine', 'build', 'Release');
const aceTrain = cfg.aceTrain ?? path.join(bin, 'ace-train.exe');
const env = { ...process.env, PYTHONIOENCODING: 'utf8' };
if (cfg.ffmpegDir) { // the spread copy has a plain, case-sensitive key: keep Windows' own spelling of PATH
  const key = Object.keys(env).find((k) => k.toUpperCase() === 'PATH') ?? 'PATH';
  env[key] = cfg.ffmpegDir + path.delimiter + (env[key] ?? '');
}
const enc = path.join(here);
const py = (script, ...a) => [cfg.python, [path.join(enc, script), ...a]];

fs.mkdirSync(cfg.work, { recursive: true });
const qlog = path.join(cfg.work, 'queue.log');
const stamp = () => new Date().toISOString().replace('T', ' ').slice(0, 19);
const log = (m) => { const l = `${stamp()} ${m}`; console.log(l); fs.appendFileSync(qlog, l + '\n'); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const statusFile = path.join(cfg.work, 'status.json');
const status = fs.existsSync(statusFile) ? JSON.parse(fs.readFileSync(statusFile, 'utf8')) : {};
const save = () => fs.writeFileSync(statusFile, JSON.stringify(status, null, 1));

function sh(cmd, args) { try { return execFileSync(cmd, args, { encoding: 'utf8', timeout: 30000 }); } catch { return ''; } }
function gpu() {
  const [used, total] = (sh('nvidia-smi', ['--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits']).trim().split(',').map(Number));
  return { used, total, unreal: /UnrealEditor\.exe/i.test(sh('tasklist', ['/FI', 'IMAGENAME eq UnrealEditor.exe', '/NH'])) };
}
async function gate(what) {
  for (let warned = false; ; ) {
    const g = gpu();
    if (!g.unreal && (!g.total || g.total - g.used >= minFree)) { log(`gpu ok for ${what}: ${g.used}/${g.total} MiB used`); return true; }
    if (Date.now() >= deadline) return false;
    if (!warned) { log(`waiting for the GPU before ${what}: ${g.used}/${g.total} MiB used, Unreal ${g.unreal ? 'running' : 'not running'}`); warned = true; }
    await sleep(60000);
  }
}

function run(logFile, cmd, args) {
  return new Promise((resolve) => {
    const out = fs.openSync(logFile, 'a');
    const p = spawn(cmd, args, { env, stdio: ['ignore', out, out], windowsHide: true });
    p.on('error', (e) => { fs.appendFileSync(logFile, `spawn error: ${e}\n`); resolve(-1); });
    p.on('exit', (code) => { fs.closeSync(out); resolve(code ?? -1); });
  });
}

const audioMinutes = (ds) => JSON.parse(fs.readFileSync(ds, 'utf8').replace(/^﻿/, '')).samples
  .filter((s) => !s.excluded && s.caption).reduce((a, s) => a + Number(s.duration || 0), 0) / 60;
const estimateSec = (min) => est.prepSec + min * 60 * est.refineSecPerAudioSec + steps * est.trainSecPerStep + 28 * est.renderSec;

async function album(a, bankOnly = false) {
  const dir = path.join(cfg.work, a.id);
  fs.mkdirSync(dir, { recursive: true });
  const stepsFile = path.join(dir, 'steps.json');
  const done = fs.existsSync(stepsFile) ? JSON.parse(fs.readFileSync(stepsFile, 'utf8')) : {};
  const st = (status[a.id] ??= { artist: a.artist });
  const mark = (name, extra = {}) => { done[name] = { at: stamp(), ...extra }; fs.writeFileSync(stepsFile, JSON.stringify(done, null, 1)); };
  const sheet = path.join(cfg.listening, `2026-12-14-${a.id}-flash-dit-lora`);
  const runDir = path.join(dir, 'run'), ladder = path.join(dir, 'ladder'), manifest = path.join(dir, 'album.jsonl');
  const final = path.join(runDir, `adapter-step${String(steps).padStart(6, '0')}.safetensors`);

  const plan = [
    ['select', false, () => py('prepare_album.py', 'select', '--dataset', a.dataset, '--out', manifest), () => fs.existsSync(manifest) && fs.rmSync(manifest)],
    ['stage', false, () => py('prepare_album.py', 'stage', '--manifest', manifest, '--out', dir)],
    ['mert', true, () => [aceTrain, ['yue2-tokenize', '--manifest', path.join(dir, 'yue2_preprocess.json'), '--tok', cfg.tok, '--dump-mert']]],
    ['tokens', true, () => py('prepare_album.py', 'tokens', '--manifest', manifest, '--dir', dir, '--head', cfg.head)],
    ['latents', true, () => py('prepare_album.py', 'latents', '--manifest', manifest, '--dir', dir, '--weights', cfg.encoder,
      '--source', path.join(cfg.flash, 'source'), '--decoder', path.join(cfg.flash, 'assets', 'decoder'), '--steps', '38', '--lr', '0.02')],
    ['manifest', false, () => py('prepare_album.py', 'manifest', '--manifest', manifest, '--dir', dir)],
    ['train', true, () => [aceTrain, ['flash-dit-train', '--dit', path.join(cfg.flash, 'gguf', 'dit.gguf'), '--lm', path.join(cfg.flash, 'gguf', 'lm.gguf'),
      '--corpus', dir, '--out', runDir, '--rank', String(rank), '--alpha', String(rank), '--lr', String(lr), '--steps', String(steps),
      '--save-every', String(steps / 4), '--window', '768']],
      () => { if (fs.existsSync(runDir)) fs.renameSync(runDir, `${runDir}.partial-${Date.now()}`); }],
    ['ladder', true, () => py('dit-ladder.py', 'render', '--run', runDir, '--out', ladder, '--flash', cfg.flash, '--dataset', a.dataset, '--rungs', rungs.join(','),
      '--seconds', String(cfg.ladderSeconds ?? 60))],
    ['sheet', false, () => py('dit-ladder.py', 'sheet', '--renders', ladder, '--out', sheet, '--dataset', a.dataset, '--artist', a.artist,
      '--rungs', rungs.join(','), '--seed', String([...a.id].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7)))],
  ];
  st.songs = JSON.parse(fs.readFileSync(a.dataset, 'utf8').replace(/^﻿/, '')).samples.filter((s) => !s.excluded && s.caption).length;
  st.state = 'running'; st.started = stamp(); save();
  for (const [name, needsGpu, cmd, cleanup] of plan) {
    if (bankOnly && name === 'train') break;
    if (done[name]) continue;
    if (name === 'train' && fs.existsSync(final)) { mark(name, { note: 'adapter already present' }); continue; }
    if (name === 'sheet' && fs.existsSync(sheet)) fs.rmSync(sheet, { recursive: true, force: true }), fs.rmSync(sheet + '-key', { recursive: true, force: true });
    for (let attempt = 1; ; attempt++) {
      if (Date.now() >= deadline) { st.state = 'stopped'; st.error = `deadline reached before ${name}`; save(); log(`${a.id}: deadline reached before ${name}`); return; }
      if (needsGpu && !(await gate(`${a.id} ${name}`))) { st.state = 'stopped'; st.error = `deadline reached before ${name}`; save(); return; }
      cleanup?.();
      const [cmdPath, args] = cmd();
      const t0 = Date.now();
      log(`${a.id}: ${name} start (attempt ${attempt})`);
      const code = await run(path.join(dir, `${name}.log`), cmdPath, args);
      const sec = Math.round((Date.now() - t0) / 1000);
      if (code === 0) {
        log(`${a.id}: ${name} done in ${sec} s`);
        mark(name, { sec });
        st[`${name}Sec`] = (st[`${name}Sec`] ?? 0) + sec;
        break;
      }
      log(`${a.id}: ${name} failed with exit ${code} after ${sec} s (log ${name}.log)`);
      if (attempt >= 2) { st.state = 'failed'; st.error = `${name} exit ${code}`; save(); return; }
      await sleep(30000);
    }
    save();
  }
  // refresh the estimates from what this PC measured
  const min = audioMinutes(a.dataset);
  if (done.latents?.sec && st.latentsSec) est.refineSecPerAudioSec = Math.max(est.refineSecPerAudioSec * 0.5, st.latentsSec / (min * 60));
  if (done.train?.sec) est.trainSecPerStep = done.train.sec / steps;
  if (done.ladder?.sec) est.renderSec = done.ladder.sec / 28;
  if (bankOnly) { st.state = 'banked'; st.finished = stamp(); save(); log(`${a.id}: tokens and latents banked, training skipped (no time)`); return; }
  st.state = 'done'; st.sheet = sheet; st.finished = stamp(); delete st.error; save();
  log(`${a.id}: finished, sheet ${sheet}`);
}

log(`queue start: ${cfg.albums.length} albums, deadline ${cfg.deadline}, pid ${process.pid}`);
for (const a of cfg.albums) {
  if (status[a.id]?.state === 'done') { log(`${a.id}: already done`); continue; }
  const min = audioMinutes(a.dataset);
  const need = estimateSec(min) * 1000;
  const done = fs.existsSync(path.join(cfg.work, a.id, 'steps.json')) ? Object.keys(JSON.parse(fs.readFileSync(path.join(cfg.work, a.id, 'steps.json'), 'utf8'))) : [];
  const left = done.length ? need * 0.6 : need; // a resumed album has part of its work behind it
  if (Date.now() + left > deadline) {
    const msg = `would end at ${new Date(Date.now() + left).toISOString().slice(11, 16)} UTC, past the deadline`;
    log(`${a.id}: skipped, estimate ${Math.round(left / 60000)} min for ${min.toFixed(0)} min of audio, ${msg}`);
    status[a.id] = { ...status[a.id], artist: a.artist, state: 'skipped', error: msg }; save();
    // bank tokens and latents if that much still fits, so a later run only has to train
    if (Date.now() + (est.prepSec + min * 60 * est.refineSecPerAudioSec) * 1000 > deadline) continue;
    log(`${a.id}: banking tokens and latents only`);
    try { await album(a, true); } catch (e) { log(`${a.id}: crashed: ${e?.stack ?? e}`); }
    continue;
  }
  try { await album(a); } catch (e) { log(`${a.id}: crashed: ${e?.stack ?? e}`); status[a.id] = { ...status[a.id], state: 'failed', error: String(e) }; save(); }
}
log('queue end');
