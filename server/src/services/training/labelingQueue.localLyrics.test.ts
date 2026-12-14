import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { PassThrough } from 'node:stream';
import { setTimeout as delay } from 'node:timers/promises';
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
process.env.OPENAI_API_KEY = 'fake-for-test';
childProcess.execFile = ((file: string, args: string[], options: object,
  done: (error: Error | null, stdout: string, stderr: string) => void) => {
  if (file !== fakeExe) return realExecFile(file, args, options, done);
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
    done(null, '', '');
  })().catch(error => done(error, '', ''));
  return { stderr };
}) as typeof childProcess.execFile;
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
