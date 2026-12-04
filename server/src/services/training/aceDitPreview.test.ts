import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-ace-dit-preview-'));
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.DATA_DIR = path.join(root, 'library');
const pv = await import('./aceDitPreview.js');
const { buildTrainDitArgs } = await import('./aceTrain.js');
const { trainDitLivePace, updateTrainDitParams } = await import('./trainDitRunner.js');
after(() => fs.rmSync(root, { recursive: true, force: true }));

const sample = (over: Record<string, unknown>) => ({
  sampleId: 'a', relPath: 'a.wav', filename: 'a.wav', caption: '', bpm: null, key: '', signature: '',
  isInstrumental: false, lyrics: '', excluded: false, fileMissing: false, ...over,
}) as any;
const ds = { customTag: 'trig', tagPosition: 'prepend', sourceDir: root } as any;

test('preview options: off unless asked, defaults filled, values clamped', () => {
  assert.equal(pv.parseAceDitPreviewOptions(undefined), undefined);
  assert.equal(pv.parseAceDitPreviewOptions({ enabled: false }), undefined);
  const o = pv.parseAceDitPreviewOptions({ takes: 9, everySteps: 0, seconds: 5, parallel: false })!;
  assert.deepEqual([o.takes, o.everySteps, o.seconds, o.parallel, o.baseline, o.seed], [4, 1, 10, false, true, 424242]);
});

test('prompt: first sung track and its lyrics, trigger prepended; a chosen track gives both', () => {
  const samples = [
    sample({ sampleId: 'i', relPath: 'intro.wav', caption: 'ambient intro', isInstrumental: true }),
    sample({ sampleId: 's', relPath: 'song.wav', caption: 'loud rock', lyrics: '[verse]\nla', bpm: 120, key: 'E minor' }),
  ];
  const auto = pv.resolveAceDitPreviewPrompt(ds, samples, { ...pv.ACE_DIT_PREVIEW_DEFAULTS, lyricsSource: 'dataset' });
  assert.deepEqual([auto.caption, auto.lyrics, auto.track, auto.lyricsFrom, auto.bpm], ['trig, loud rock', '[verse]\nla', 'song.wav', 'dataset', 120]);
  const picked = pv.resolveAceDitPreviewPrompt(ds, samples, pv.ACE_DIT_PREVIEW_DEFAULTS, 'i');
  assert.deepEqual([picked.caption, picked.lyrics, picked.lyricsFrom], ['trig, ambient intro', '', 'track']);
  assert.throws(() => pv.resolveAceDitPreviewPrompt(ds, samples, pv.ACE_DIT_PREVIEW_DEFAULTS, 'gone'), /no longer in the dataset/);
  const over = pv.resolveAceDitPreviewPrompt(ds, samples, { ...pv.ACE_DIT_PREVIEW_DEFAULTS, caption: 'trig synth pop', lyrics: 'hi' });
  assert.deepEqual([over.caption, over.lyrics, over.lyricsFrom, over.bpm], ['trig synth pop', 'hi', 'override', undefined]);
});

test('take seeds: the first fixed, the rest random', () => {
  const seeds = pv.aceDitPreviewSeeds(7, 3);
  assert.deepEqual(seeds.map(s => s.kind), ['fixed', 'random', 'random']);
  assert.equal(seeds[0].seed, 7);
});

test('segment argv: a resumed segment drops --overwrite and carries the pause flags', () => {
  const opts = { stages: ['train', 'export'], tensorsDir: 't', adapterDir: 'o', ditModel: '', adapterType: 'lora', overwrite: true } as any;
  const fresh = buildTrainDitArgs({ opts, modelsDir: 'm', segment: { pauseAt: 200, paramsFile: 'p.json', paramsRev: 0 } });
  assert.ok(fresh.includes('--overwrite'));
  assert.deepEqual(fresh.slice(fresh.indexOf('--pause-at'), fresh.indexOf('--pause-at') + 2), ['--pause-at', '200']);
  const resumed = buildTrainDitArgs({ opts, modelsDir: 'm', segment: { resumeState: 'o/pause-state.bin', pauseAt: 400 } });
  assert.ok(!resumed.includes('--overwrite'));
  assert.ok(resumed.includes('--resume-state'));
  assert.ok(!buildTrainDitArgs({ opts, modelsDir: 'm' }).includes('--pause-at'));
});

test('live interval: pause mode counts from the last pause, parallel sets the checkpoint cadence', () => {
  const paramsFile = path.join(root, 'params.json');
  const job = { id: 'j', status: 'running', opts: { preview: { everySteps: 200 } }, events: [], listeners: new Set() } as any;
  assert.equal('error' in updateTrainDitParams(job, { previewEvery: 50 }), true);  // no live pace yet
  trainDitLivePace.set('j', { every: 200, parallel: false, from: 400, rev: 0, paramsFile });
  assert.deepEqual(updateTrainDitParams(job, { previewEvery: 50 }), { previewEvery: 50 });
  assert.deepEqual(JSON.parse(fs.readFileSync(paramsFile, 'utf8')), { rev: 1, pause_at: 450, checkpoint_every: 0 });
  assert.equal(job.opts.preview.everySteps, 50);
  trainDitLivePace.set('j', { every: 50, parallel: true, from: 0, rev: 1, paramsFile });
  updateTrainDitParams(job, { previewEvery: 30 });
  assert.deepEqual(JSON.parse(fs.readFileSync(paramsFile, 'utf8')), { rev: 2, pause_at: 0, checkpoint_every: 30 });
  assert.equal('error' in updateTrainDitParams(job, { previewEvery: 0 }), true);
  trainDitLivePace.delete('j');
});
