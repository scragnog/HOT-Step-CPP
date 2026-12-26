import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { PassThrough } from 'node:stream';
import { setTimeout as delay } from 'node:timers/promises';
import { promisify } from 'node:util';
import os from 'node:os';
import path from 'node:path';

// #438: a label job with a LOCAL captioner + local lyrics must commit captions
// while the lyrics batch is still queued behind the caption batch, and the late
// lyrics fill must never overwrite lyrics the user edited in the meantime.
//
// The scratch environment is set BEFORE anything imports config, so the label
// job runs against a fake ace-caption that keeps the real CLI's output
// contract (one "[MOSS] <mode> -> <file> (Ns)" line per written file on
// stderr), letting the REAL batch queue, Pass-B lane and sidecar writes run.

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'label-lyrics-'));
const dataDir = path.join(root, 'data');
const audioDir = path.join(root, 'audio');
const fakeDir = path.join(root, 'fake');
const modelsDir = path.join(root, 'models');
const batches: { family: string; paths: string[] }[] = [];
fs.mkdirSync(dataDir, { recursive: true });
fs.mkdirSync(audioDir, { recursive: true });
fs.mkdirSync(fakeDir, { recursive: true });
// resolveMossPaths only checks the binary and the weight files' existence.
for (const m of ['moss', 'flamingo']) {
  fs.mkdirSync(path.join(modelsDir, m), { recursive: true });
  fs.writeFileSync(path.join(modelsDir, m, `${m}-lm-q8_0.gguf`), '');
  fs.writeFileSync(path.join(modelsDir, m, `${m}-aud-f16.gguf`), '');
}
process.env.HOT_STEP_PROFILE_DIR = path.join(root, 'profile');
process.env.DATA_DIR = dataDir;
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.ACESTEPCPP_EXE = path.join(fakeDir, 'ace-server');
process.env.ACESTEPCPP_MODELS = modelsDir;
const binSuffix = process.platform === 'win32' ? '.exe' : '';
const fakeExe = path.join(fakeDir, 'ace-caption' + binSuffix);
fs.writeFileSync(fakeExe, '');
const realExecFile = childProcess.execFile;
const realExecFileSync = childProcess.execFileSync;
const realSpawn = childProcess.spawn;

// The other two models of a label job, and the card they share. SheetSage2 is a
// real child process, so a cancel kills it the way it kills ace-train.
const fakeMidi = path.join(fakeDir, 'ace-midi' + binSuffix);
const fakeTrain = path.join(fakeDir, 'ace-train' + binSuffix);
const fakeSheet = path.join(fakeDir, 'sheet.mjs');
const beatDir = path.join(modelsDir, 'muscriptor', 'beat-this');
fs.mkdirSync(beatDir, { recursive: true });
fs.mkdirSync(path.join(modelsDir, 'yue2'), { recursive: true });
for (const file of [fakeMidi, fakeTrain, path.join(beatDir, 'model.safetensors'), path.join(beatDir, 'config.json'),
  path.join(modelsDir, 'yue2', 'sheetsage2-f16.gguf'), path.join(modelsDir, 'yue2', 'sheetsage2-refined-f16.gguf')]) {
  fs.writeFileSync(file, '');
}
fs.writeFileSync(fakeSheet, `
import fs from 'node:fs';
const manifest = process.argv[process.argv.indexOf('--manifest') + 1];
if (process.env.FAKE_SHEET_FAIL) { console.error('[yue2-sheet] out of memory'); process.exit(1); }
const j = JSON.parse(fs.readFileSync(manifest, 'utf8'));
for (const [i, s] of j.sources.entries()) {
  await new Promise(r => setTimeout(r, 300));
  s.abc = 'X:1\\nM:4/4\\nL:1/4\\nQ:1/4=120\\nK:Am\\nA B c d|';
  fs.writeFileSync(manifest, JSON.stringify(j));
  console.error('[yue2-sheet] ' + (i + 1) + '/' + j.sources.length + ' ok ' + s.name);
}
`);
process.env.MUSCRIPTOR_MODELS_DIR = path.join(modelsDir, 'muscriptor');
process.env.ESSENTIA_BIN = path.join(fakeDir, 'no-essentia');
/** Free VRAM the fake nvidia-smi reports; null = no nvidia-smi. */
let freeMB: number | null = null;
const smi = (args: string[]): string => {
  if (freeMB === null) throw new Error('no nvidia-smi');
  return args.some(a => a.includes('memory.free')) ? '0, GPU-fake, ' + freeMB + '\n' : '0, GPU-fake, Fake GPU, 12288\n';
};
type Run = { model: 'sheet' | 'beat' | 'caption'; start: number; end: number };
let runs: Run[] = [];
const began = (model: Run['model']): Run => {
  const run = { model, start: performance.now(), end: Infinity };
  runs.push(run);
  return run;
};
childProcess.execFileSync = ((file: string, args: string[], options: object) =>
  file === 'nvidia-smi' ? smi(args) : realExecFileSync(file, args, options)) as typeof childProcess.execFileSync;
childProcess.spawn = ((file: string, args: string[], options: object) => {
  if (file !== fakeTrain) return realSpawn(file, args, options);
  const run = began('sheet');
  const child = realSpawn(process.execPath, [fakeSheet, ...args], options);
  child.on('close', () => { run.end = performance.now(); });
  return child;
}) as typeof childProcess.spawn;
process.env.OPENAI_API_KEY = 'fake-for-test';
childProcess.execFile = ((file: string, args: string[], options: object,
  done: (error: Error | null, stdout: string, stderr: string) => void) => {
  if (file === fakeMidi) {
    const run = began('beat');
    setTimeout(() => {
      fs.writeFileSync(args[args.indexOf('--beats-out') + 1], JSON.stringify({ grid: { bpm: 120 } }));
      run.end = performance.now();
      done(null, '', '');
    }, 60);
    return {};
  }
  if (file !== fakeExe) return realExecFile(file, args, options, done);
  const run = began('caption');
  const arg = (flag: string) => args[args.indexOf(flag) + 1];
  const family = arg('--family');
  const modes = arg('--mode').split(',');
  const rows = args.includes('--src-list')
    ? fs.readFileSync(arg('--src-list'), 'utf8').split('\n').map(row => row.split('\t'))
    : [[arg('--src-audio'), arg('-o')]];
  batches.push({ family, paths: rows.map(([audio]) => audio) });
  const stderr = new PassThrough();
  void (async () => {
    for (const [, base] of rows) {
      await delay(family === 'flamingo' ? 50 : 350);
      for (const mode of modes) {
        const output = !args.includes('--src-list') && modes.length === 1
          ? base : base + '.' + mode + '.txt';
        fs.writeFileSync(output, 'fake ' + family + ' ' + mode + ' text\n');
        const tag = family === 'flamingo' ? 'Flamingo' : 'MOSS';
        stderr.write('[' + tag + '] ' + mode + ' -> ' + output + ' (0.1s)\n');
      }
    }
    stderr.end();
    run.end = performance.now();
    done(null, '', '');
  })().catch(error => done(error, '', ''));
  return { stderr };
}) as typeof childProcess.execFile;
Object.defineProperty(childProcess.execFile, promisify.custom, {
  value: async (file: string, args: string[], options: object) =>
    file === 'nvidia-smi' ? { stdout: smi(args), stderr: '' } : promisify(realExecFile)(file, args, options),
});
syncBuiltinESMExports();

/** Minimal valid WAV: 0.5 s of 16-bit PCM silence, 44.1 kHz mono. */
function writeWav(file: string): void {
  const sr = 44100;
  const data = Buffer.alloc(Math.floor(sr * 0.5) * 2);
  const header = Buffer.alloc(44);
  header.write('RIFF', 0); header.writeUInt32LE(36 + data.length, 4); header.write('WAVE', 8);
  header.write('fmt ', 12); header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22); header.writeUInt32LE(sr, 24); header.writeUInt32LE(sr * 2, 28);
  header.writeUInt16LE(2, 32); header.writeUInt16LE(16, 34);
  header.write('data', 36); header.writeUInt32LE(data.length, 40);
  fs.writeFileSync(file, Buffer.concat([header, data]));
}

test.after(async () => {
  const { closeDb } = await import('../../db/database.js');
  closeDb();
  childProcess.execFile = realExecFile;
  childProcess.execFileSync = realExecFileSync;
  childProcess.spawn = realSpawn;
  syncBuiltinESMExports();
  fs.rmSync(root, { recursive: true, force: true });
});

test('a local captioner + local lyrics commit before the lyrics batch starts, and the late fill never overwrites a user edit', async t => {
  const q = await import('./labelingQueue.js');
  const repo = await import('./datasetsRepo.js');
  const { initDb } = await import('../../db/database.js');
  const { buildSamples } = await import('./datasetScan.js');
  const { readSidecar, writeSidecar } = await import('./sidecarIO.js');
  const { readLabel } = await import('./labelStore.js');
  initDb();

  const tracks = ['alpha.wav', 'beta.wav', 'gamma.wav', 'delta.wav'];
  for (const t of tracks) writeWav(path.join(audioDir, t));
  repo.insertDataset({
    id: 'lyrics-ds', slug: 'lyrics-ds', name: 'lyrics-ds', sourceDir: audioDir,
    recursive: false, customTag: '', tagPosition: 'prepend', genreRatio: 0,
    defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: 'en',
    sampleCount: tracks.length, labeledCount: 0, excludedCount: 0, status: 'draft',
    builtAt: '', datasetJsonPath: '', albumName: '',
    createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(),
  });
  const ds = repo.getDataset('lyrics-ds')!;
  const samples = await buildSamples(ds, { withDuration: false });
  assert.equal(samples.length, tracks.length);
  const byName = new Map(samples.map(s => [path.basename(s.audioPath), s]));

  const job = q.startLabelJob('lyrics-ds', samples.map(s => s.sampleId), {
    useEssentia: false,     // skip beat_this/Essentia entirely
    keySource: 'essentia',  // (and with useEssentia off, no SheetSage2 lane)
    useGenius: false,
    mergePolicy: 'overwrite_lyrics',
    localLyrics: true,      // the default that stalls (#438)
    useCaption: true,
    caption: { provider: 'moss' },  // LOCAL captioner: the stall's precondition
  });

  const started = (family: string) => batches.some(batch => batch.family === family);
  const waitFor = async (cond: () => boolean, what: string, timeoutMs = 60000): Promise<void> => {
    const t0 = Date.now();
    while (!cond()) {
      if (Date.now() - t0 > timeoutMs) throw new Error(`timeout waiting for ${what}`);
      await new Promise(r => setTimeout(r, 25));
    }
  };

  t.after(async () => {
    await waitFor(() => ['done', 'failed', 'cancelled'].includes(job.status), 'job cleanup');
  });

  await waitFor(() => started('moss'), 'the caption batch to start', 15000);

  // The stall (#438): the first track must commit while the lyrics batch —
  // queued BEHIND the caption batch on the one GPU queue — has not started.
  await waitFor(() => (q.getJob(job.id)?.done ?? 0) >= 1, 'the first commit', 30000);
  assert.ok(!started('flamingo'),
    'the lyrics batch must not start before the first caption commits');

  // A user edit lands between the commit and the late fill: it must survive.
  await waitFor(() => (q.getJob(job.id)?.done ?? 0) >= 2, 'the second commit', 30000);
  const betaSidecar = path.join(audioDir, 'beta.txt');
  await writeSidecar(betaSidecar, { ...readSidecar(betaSidecar), lyrics: 'hand written lyrics' });

  await waitFor(() => started('flamingo'), 'the lyrics batch to start');
  assert.equal(q.getJob(job.id)?.status, 'running', 'fills keep the job cancellable');
  await waitFor(() => ['done', 'failed'].includes(q.getJob(job.id)?.status ?? ''), 'the job to finish');
  const fin = q.getJob(job.id)!;
  assert.deepEqual([fin.status, fin.done, fin.failed], ['done', tracks.length, 0]);

  // The late fill lands the transcripts everywhere except the user's edit.
  const sidecarText = (f: string) => { try { return fs.readFileSync(f, 'utf8'); } catch { return ''; } };
  await waitFor(() => tracks.every(t =>
    path.basename(t, '.wav') === 'beta'
      ? sidecarText(path.join(audioDir, 'beta.txt')).includes('hand written lyrics')
      : sidecarText(path.join(audioDir, `${path.basename(t, '.wav')}.txt`)).includes('fake flamingo lyrics text')
  ), 'the late lyrics fills');

  // Captions were committed with the fills' lyrics, and the provenance says so.
  const alphaRec = readLabel('lyrics-ds', byName.get('alpha.wav')!.sampleId);
  assert.ok(sidecarText(path.join(audioDir, 'alpha.txt')).includes('fake moss prose text'),
    'the MOSS caption must be in the sidecar');
  assert.equal(alphaRec?.sources?.lyrics, 'flamingo', 'the late fill records its provenance');
  assert.equal(alphaRec?.sources?.caption, 'llm');

  // Edit-safety: beta keeps the user's lyrics, and its record stays without one.
  const betaText = sidecarText(betaSidecar);
  assert.ok(betaText.includes('hand written lyrics'), 'the user edit must survive the late fill');
  assert.ok(!betaText.includes('fake flamingo lyrics text'), 'the late fill must not overwrite the user edit');
  const betaRec = readLabel('lyrics-ds', byName.get('beta.wav')!.sampleId);
  assert.ok(!betaRec?.sources?.lyrics, 'a skipped fill records no lyrics provenance');

  // The cloud prompt must use the freshly transcribed lyrics, even for beta,
  // whose edited lyrics must be transcribed again under this explicit policy.
  for (const sample of samples) fs.appendFileSync(sample.audioPath, Buffer.from([0]));
  const prompts: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, 'https://api.openai.com/v1/chat/completions');
    const { messages } = JSON.parse(String(init.body));
    prompts.push(messages[1].content);
    const delta = { choices: [{ delta: { content: 'caption: A dry drum groove carries a warm bass line while bright guitars answer the close lead vocal. The arrangement builds through a wide chorus before settling back into the verse.' } }] };
    return new Response('data: ' + JSON.stringify(delta) + '\n\ndata: [DONE]\n\n');
  });
  const cloudJob = q.startLabelJob(ds.id, samples.map(s => s.sampleId), {
    useEssentia: false,
    useGenius: false,
    mergePolicy: 'overwrite_all',
    localLyrics: true,
    useCaption: true,
    caption: { provider: 'openai', wantYue2: false },
  });
  await waitFor(() => ['done', 'failed'].includes(cloudJob.status), 'the cloud job to finish');
  assert.deepEqual([cloudJob.status, cloudJob.done, cloudJob.failed], ['done', tracks.length, 0]);
  assert.equal(prompts.length, tracks.length);
  assert.ok(prompts.every(prompt => prompt.includes('fake flamingo lyrics text')));
  assert.match(sidecarText(betaSidecar), /A dry drum groove/);
});

test('batch cache reuses complete tracks and misses when the hint or audio changes', async () => {
  const moss = await import('./mossCaption.js');
  const tracks = ['cache-a.wav', 'cache-b.wav'].map(name => path.join(audioDir, name));
  for (const file of tracks) writeWav(file);
  const run = async (hint: string, paths: string[] | undefined) => {
    const before = batches.length;
    await moss.prepareMossBatch(tracks, {
      model: 'flamingo', wantLyrics: true, hints: new Map([[tracks[0], hint]]),
    });
    assert.deepEqual(await Promise.all(tracks.map(moss.whenLocalLyricsSettled)),
      tracks.map(() => 'fake flamingo lyrics text'));
    assert.deepEqual(batches.slice(before).map(batch => batch.paths), paths ? [paths] : []);
  };

  await run('rock', tracks);
  await run('rock', undefined);
  await run('jazz', [tracks[0]]);
  fs.appendFileSync(tracks[1], Buffer.from([0]));
  await run('jazz', [tracks[1]]);
  moss.clearMossBatch();
});

// ── One model at a time when the card has no room for all of them ────────

/** A three-track dataset of its own, so nothing comes from the caption cache. */
async function freshDataset(id: string, sidecar = ''): Promise<string[]> {
  const { getDb, initDb } = await import('../../db/database.js');
  const repo = await import('./datasetsRepo.js');
  const { buildSamples } = await import('./datasetScan.js');
  try { getDb(); } catch { initDb(); }
  const dir = path.join(root, id);
  fs.mkdirSync(dir);
  for (const name of ['one', 'two', 'three']) {
    writeWav(path.join(dir, name + '.wav'));
    if (sidecar) fs.writeFileSync(path.join(dir, name + '.txt'), sidecar);
  }
  repo.insertDataset({
    id, slug: id, name: id, sourceDir: dir, recursive: false, customTag: '', tagPosition: 'prepend', genreRatio: 0,
    defaultArtist: '', defaultAlbum: '', defaultGenre: '', defaultLanguage: 'en', sampleCount: 3, labeledCount: 0,
    excludedCount: 0, status: 'draft', builtAt: '', datasetJsonPath: '', albumName: '',
    createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(),
  });
  return (await buildSamples(repo.getDataset(id)!, { withDuration: false })).map(s => s.sampleId);
}

async function until(cond: () => boolean, what: string): Promise<void> {
  for (const t0 = Date.now(); !cond(); await delay(10)) if (Date.now() - t0 > 20000) throw new Error('timeout waiting for ' + what);
}
const ended = (job: { status: string }) => () => ['done', 'failed', 'cancelled'].includes(job.status);
const of = (model: Run['model']) => runs.filter(r => r.model === model);
const firstStart = (model: Run['model']) => Math.min(...of(model).map(r => r.start));
const lastEnd = (model: Run['model']) => Math.max(...of(model).map(r => r.end));
const logText = (job: { events: { type: string }[] }) => job.events.map(e => 'message' in e ? String(e.message) : '').join('\n');
const LOCAL = { useGenius: false, mergePolicy: 'fill_missing', localLyrics: true, useCaption: true, caption: { provider: 'flamingo' } } as const;

test('labelGpuPlan overlaps only what fits', async () => {
  const { labelGpuPlan } = await import('./labelingQueue.js');
  const all = { sheet: 8192, beat: 1024, caption: 12000 };
  assert.deepEqual(labelGpuPlan(22240, all), { beatWaits: false, captionerWaits: false });
  assert.deepEqual(labelGpuPlan(22239, all), { beatWaits: false, captionerWaits: true });
  assert.deepEqual(labelGpuPlan(10239, all), { beatWaits: true, captionerWaits: true });
  assert.deepEqual(labelGpuPlan(null, all), { beatWaits: true, captionerWaits: true });
  // Nothing beside it: a model never waits, however small the card.
  assert.deepEqual(labelGpuPlan(null, { sheet: 0, beat: 0, caption: 12000 }), { beatWaits: false, captionerWaits: false });
  assert.deepEqual(labelGpuPlan(4000, { sheet: 8192, beat: 0, caption: 0 }), { beatWaits: false, captionerWaits: false });
});

test('captionerPeakMB grows with the longest track, and an unknown length counts as the longest', async () => {
  const { captionerPeakMB } = await import('./mossCaption.js');
  assert.ok(captionerPeakMB('flamingo', 300) > captionerPeakMB('flamingo', 180));
  assert.equal(captionerPeakMB('flamingo', 0), captionerPeakMB('flamingo', 1200));
  assert.equal(captionerPeakMB('moss', 900), captionerPeakMB('moss', 420));
});

// The fake weights are empty files, so everything together needs about 10.8 GB and
// SheetSage2 with beat_this 10 GB.
for (const [name, free, captionWaits, beatWaits] of [
  ['with room for everything, all three overlap', 40000, false, false],
  ['with too little for the captioner, it waits for the other two', 10500, true, false],
  ['with too little for any pair, they run in order', 6000, true, true],
  ['with free VRAM unknown, they run in order', null, true, true],
] as const) {
  test('label job: ' + name, async () => {
    const q = await import('./labelingQueue.js');
    const id = 'vram-' + free;
    const samples = await freshDataset(id);
    runs = []; freeMB = free;
    const job = q.startLabelJob(id, samples, LOCAL);
    await until(ended(job), 'the job');
    assert.deepEqual([job.status, job.done, job.failed], ['done', 3, 0]);
    assert.deepEqual([of('sheet').length, of('beat').length, of('caption').length], [1, 3, 1]);
    assert.equal(firstStart('caption') >= Math.max(lastEnd('sheet'), lastEnd('beat')), captionWaits);
    assert.equal(firstStart('beat') >= lastEnd('sheet'), beatWaits);
    assert.equal(/take turns/.test(logText(job)), captionWaits);
    assert.equal(/Tempo and key: 3 of 3/.test(logText(job)), captionWaits);
  });
}

test('label job: local lyrics alone wait too, and their batch still loads once', async () => {
  const q = await import('./labelingQueue.js');
  const samples = await freshDataset('vram-lyrics');
  runs = []; freeMB = 10500;
  const job = q.startLabelJob('vram-lyrics', samples, { ...LOCAL, useCaption: false });
  await until(ended(job), 'the job');
  assert.deepEqual([job.status, job.done, job.failed], ['done', 3, 0]);
  assert.equal(of('caption').length, 1);
  assert.ok(firstStart('caption') >= Math.max(lastEnd('sheet'), lastEnd('beat')));
});

test('label job: cancelling during the wait stops SheetSage2 and never starts the captioner', async () => {
  const q = await import('./labelingQueue.js');
  const samples = await freshDataset('vram-cancel');
  runs = []; freeMB = 10500;
  const job = q.startLabelJob('vram-cancel', samples, LOCAL);
  await until(() => of('sheet').length === 1, 'SheetSage2 to start');
  q.cancelJob(job.id);
  assert.equal(job.status, 'cancelled');
  await until(() => lastEnd('sheet') < Infinity, 'SheetSage2 to be killed');
  await delay(300);
  assert.equal(of('caption').length, 0);
});

test('label job: a SheetSage2 that fails does not block the captions', async () => {
  const q = await import('./labelingQueue.js');
  const samples = await freshDataset('vram-fail');
  runs = []; freeMB = 10500;
  process.env.FAKE_SHEET_FAIL = '1';
  try {
    const job = q.startLabelJob('vram-fail', samples, LOCAL);
    await until(ended(job), 'the job');
    assert.deepEqual([job.status, job.done, job.failed], ['done', 3, 0]);
    assert.equal(of('caption').length, 1);
  } finally { delete process.env.FAKE_SHEET_FAIL; }
});

test('label job: cloud captions do not wait, and no lyrics batch loads when no track needs it', async t => {
  const q = await import('./labelingQueue.js');
  const samples = await freshDataset('vram-cloud', 'lyrics:\n[Verse]\nwords already here\n');
  runs = []; freeMB = 10500;
  const asked: number[] = [];
  t.mock.method(globalThis, 'fetch', async () => {
    asked.push(performance.now());
    const delta = { choices: [{ delta: { content: 'caption: A dry drum groove carries a warm bass line while bright guitars answer the close lead vocal.' } }] };
    return new Response('data: ' + JSON.stringify(delta) + '\n\ndata: [DONE]\n\n');
  });
  const job = q.startLabelJob('vram-cloud', samples, { ...LOCAL, caption: { provider: 'openai', wantYue2: false } });
  await until(ended(job), 'the job');
  assert.deepEqual([job.status, job.done, job.failed], ['done', 3, 0]);
  assert.ok(asked[0] < lastEnd('sheet'), 'the first cloud caption goes out while SheetSage2 is still running');
  await delay(100);
  assert.equal(of('caption').length, 0);
});
