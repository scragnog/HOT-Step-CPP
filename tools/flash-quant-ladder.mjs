#!/usr/bin/env node
// ACE Music Flash quant ladder: builds the LM and DiT at every level from the F16 files with
// the imatrix, and scores each rung on the oracle fixtures.
//
//   node tools/flash-quant-ladder.mjs build --src <dir> --imatrix <file> --out-dir <dir>
//        [--levels Q8_0,Q6_K,...] [--parts lm,dit] [--jobs N] [--quantize <exe>]
//   node tools/flash-quant-ladder.mjs eval --src <dir> --out-dir <dir> --fixtures <dir>
//        [--levels ...] [--parts lm,dit] [--out report.json]
//
// build: <out-dir>/flash-<part>-<LEVEL>.gguf from <src>/<part>.gguf (the converter's lm.gguf
//   and dit.gguf). Every rung uses the imatrix (engine/tools/flash-quant.cpp --mode collect),
//   recorded in the file as quantize.imatrix*. Outputs whose source, imatrix and output hashes
//   match flash-quant-manifest.json are kept. Failed levels leave no .partial; exit 1 after.
// eval: per rung, flash-lm-probe on <fixtures> (teacher-forced top-1 and KL against the
//   oracle at depths 1-3, music tokens/s) and flash-audio-probe --stage dit on
//   <fixtures>/audio against the F16 DiT's own outputs (written first to <out-dir>/dit-ref),
//   so the SNR is the quantization error alone. F16 rows are the baseline. Prints a JSON line
//   per run and a markdown table at the end. Run with the GPU otherwise idle.
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, createReadStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const [cmd, ...rest] = process.argv.slice(2);
const opt = (name, dflt) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : dflt; };
const ALL = ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M', 'Q4_K_S', 'Q3_K_M', 'IQ4_XS'];
const levels = [...new Set((opt('--levels') ?? ALL.join(',')).split(','))];
const parts = [...new Set((opt('--parts') ?? 'lm,dit').split(','))];
const src = opt('--src'), outDir = opt('--out-dir');
const bin = (name) => [`engine/build/Release/${name}.exe`, `engine/build/${name}`].map((p) => join(root, p)).find(existsSync);
if (!['build', 'eval'].includes(cmd) || !src || !outDir) {
  console.error(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1, 19).join('\n').replace(/^\/\/ ?/gm, ''));
  process.exit(2);
}
const sha = (p) => new Promise((ok, no) => {
  const h = createHash('sha256');
  createReadStream(p).on('data', (d) => h.update(d)).on('error', no).on('end', () => ok(h.digest('hex')));
});
const file = (part, level) => level === 'F16' ? join(src, `${part}.gguf`) : join(outDir, `flash-${part}-${level}.gguf`);
mkdirSync(outDir, { recursive: true });

if (cmd === 'build') {
  const im = opt('--imatrix'), exe = opt('--quantize') ?? bin('quantize');
  if (!im || !existsSync(im) || !exe) { console.error('build needs --imatrix <file> and a quantize binary'); process.exit(2); }
  const jobs = Number(opt('--jobs', 6));
  const mpath = join(outDir, 'flash-quant-manifest.json');
  let m = { rungs: [] };
  try { m = JSON.parse(readFileSync(mpath, 'utf8')); } catch { /* first build */ }
  const imatrix_sha256 = await sha(im);
  const tasks = [];
  for (const part of parts) {
    const s = file(part, 'F16');
    const source_sha256 = await sha(s);
    m.rungs = m.rungs.filter((r) => !(r.part === part && r.level === 'F16')).concat({ part, level: 'F16', bytes: statSync(s).size, source_sha256 });
    for (const level of levels) tasks.push({ part, level, s, source_sha256 });
  }
  // quantize is single-threaded per file, so the speed-up is all in running several at once.
  const run = (args) => new Promise((ok) => {
    let err = '';
    const c = spawn(exe, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    c.stderr.on('data', (d) => { err = (err + d).slice(-3000); });
    c.on('error', (e) => ok({ error: String(e), err }));
    c.on('close', (status) => ok({ status, err }));
  });
  const failed = [];
  const work = async (t) => {
    const out = file(t.part, t.level), tag = `${t.part} ${t.level}`;
    const old = m.rungs.find((r) => r.part === t.part && r.level === t.level);
    if (existsSync(out) && old && old.source_sha256 === t.source_sha256 && old.imatrix_sha256 === imatrix_sha256
        && old.bytes === statSync(out).size && old.output_sha256 === await sha(out)) {
      console.log(`${tag}: kept (hashes match)`);
      return;
    }
    const t0 = Date.now();
    const r = await run([t.s, `${out}.partial`, t.level, '--imatrix', im]);
    if (r.error || r.status !== 0) {
      rmSync(`${out}.partial`, { force: true });
      failed.push(tag);
      console.error(`FAILED ${tag} (${r.error ?? 'exit ' + r.status})\n${r.err}`);
      return;
    }
    renameSync(`${out}.partial`, out);
    const applied = r.err.match(/imatrix applied to (\d+)\/(\d+)/);
    const rung = { part: t.part, level: t.level, bytes: statSync(out).size, source_sha256: t.source_sha256, imatrix: im,
      imatrix_sha256, imatrix_applied: applied ? `${applied[1]}/${applied[2]}` : null, output_sha256: await sha(out) };
    m.rungs = m.rungs.filter((x) => !(x.part === t.part && x.level === t.level)).concat(rung);
    console.log(`${tag}: ${(rung.bytes / 1048576).toFixed(1)} MB, imatrix ${rung.imatrix_applied}, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  };
  const queue = tasks.slice();
  await Promise.all(Array.from({ length: Math.min(jobs, queue.length) }, async () => { for (let t; (t = queue.shift());) await work(t); }));
  writeFileSync(`${mpath}.partial`, JSON.stringify(m, null, 1));
  renameSync(`${mpath}.partial`, mpath);
  if (failed.length) { console.error(`failed: ${failed.join(', ')}`); process.exit(1); }
} else {
  const fixtures = opt('--fixtures');
  if (!fixtures) { console.error('eval needs --fixtures <dir>'); process.exit(2); }
  const lmProbe = bin('flash-lm-probe'), audioProbe = bin('flash-audio-probe');
  const decoder = join(src, 'decoder.gguf');
  const num = (re, text) => { const x = text.match(re); return x ? Number(x[1]) : null; };
  const probe = (exe, args) => {
    const r = spawnSync(exe, args, { encoding: 'utf8', maxBuffer: 1 << 26 });
    return `${r.stdout}\n${r.stderr}`;
  };
  // The F16 DiT's outputs, laid out the way --expected reads them.
  const ref = join(outDir, 'dit-ref');
  if (parts.includes('dit') && !existsSync(join(ref, 'full.npy'))) {
    mkdirSync(join(ref, 'first_eval'), { recursive: true });
    probe(audioProbe, ['--fixtures', join(fixtures, 'audio'), '--dit', file('dit', 'F16'), '--decoder', decoder, '--stage', 'dit', '--out', ref]);
    copyFileSync(join(ref, 'first_velocity.npy'), join(ref, 'first_eval', 'velocity.npy'));
  }
  const rows = [];
  for (const level of ['F16', ...levels]) {
    if (parts.includes('lm')) {
      const t = probe(lmProbe, [file('lm', level), fixtures]);
      const row = { part: 'lm', level, mb: num(/Loaded \d+ tensors, ([\d.]+) MB/, t) };
      for (const d of [1, 2, 3]) {
        row[`d${d}_top1`] = num(new RegExp(`LOGITS d${d}: \\w+\\s+top-1 ([\\d.]+)%`), t);
        row[`d${d}_kl`] = num(new RegExp(`LOGITS d${d}:.*mean KL ([\\d.e+-]+)`), t);
      }
      row.greedy_music = num(/GREEDY music: \w+\s+(\d+) \//, t);
      row.music_tps = num(/SPEED music: .*= ([\d.]+) tokens\/s/, t);
      row.cpu_nodes_ok = !/CPU nodes: (?!none)/.test(t);
      rows.push(row);
      console.log(JSON.stringify(row));
    }
    if (parts.includes('dit')) {
      const t = probe(audioProbe, ['--fixtures', join(fixtures, 'audio'), '--dit', file('dit', level), '--decoder', decoder,
        '--stage', 'dit', '--expected', ref]);
      const row = { part: 'dit', level, mb: num(/Loaded \d+ tensors, ([\d.]+) MB/, t) };
      for (const g of ['first_eval', 'window1', 'window2', 'full']) row[`${g}_db`] = num(new RegExp(`gate ${g}\\s+snr=\\s*([-\\d.inf]+) dB`), t);
      row.sec_per_eval = num(/\(([\d.]+) s per evaluation\)/, t);
      row.cpu_nodes = (t.match(/cpu_nodes=(\d+)/g) ?? []).map((x) => Number(x.split('=')[1])).reduce((a, b) => a + b, 0);
      rows.push(row);
      console.log(JSON.stringify(row));
    }
  }
  if (opt('--out')) writeFileSync(opt('--out'), JSON.stringify(rows, null, 1));
  const bytes = (part, level) => { try { return (statSync(file(part, level)).size / 1e9).toFixed(2); } catch { return '?'; } };
  console.log('\n| Part | Rung | GB | top-1 d1 / d2 / d3 | KL d2 | music tok/s |\n|---|---|---|---|---|---|');
  for (const r of rows.filter((x) => x.part === 'lm')) {
    console.log(`| LM | ${r.level} | ${bytes('lm', r.level)} | ${r.d1_top1} / ${r.d2_top1} / ${r.d3_top1} | ${r.d2_kl} | ${r.music_tps} |`);
  }
  console.log('\n| Part | Rung | GB | SNR first eval / window 1 / window 2 / full (dB vs F16) | s per eval |\n|---|---|---|---|---|');
  for (const r of rows.filter((x) => x.part === 'dit')) {
    console.log(`| DiT | ${r.level} | ${bytes('dit', r.level)} | ${r.first_eval_db} / ${r.window1_db} / ${r.window2_db} / ${r.full_db} | ${r.sec_per_eval} |`);
  }
}
