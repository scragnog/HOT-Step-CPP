import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-ace-dit-preview-'));
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.DATA_DIR = path.join(root, 'library');
const pv = await import('./aceDitPreview.js');
const { aceClient } = await import('../aceClient.js');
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

test('milestones: read from the folder, epochs from the log, and only listed ids resolve', () => {
  const run = path.join(root, 'ms-run');
  for (const id of ['loss_0.5', 'loss_1.10', 'loss_0.3', 'junk']) fs.mkdirSync(path.join(run, 'milestones', id), { recursive: true });
  for (const id of ['loss_0.5', 'loss_1.10', 'junk']) fs.writeFileSync(path.join(run, 'milestones', id, 'lokr_weights.safetensors'), 'w');
  fs.writeFileSync(path.join(run, 'dit_train_log.json'), JSON.stringify({ milestones: [{ loss: 1.1, epoch: 40, path: '/another/pc/loss_1.10' }] }));
  assert.deepEqual(pv.aceDitMilestones(run), [{ id: 'loss_1.10', loss: 1.1, epoch: 40 }, { id: 'loss_0.5', loss: 0.5, epoch: null }]);
  assert.equal(pv.aceDitMilestoneDir(run, 'loss_0.5'), path.join(run, 'milestones', 'loss_0.5'));
  for (const id of ['loss_0.3', 'junk', '../milestones/loss_0.5', '..', undefined]) assert.equal(pv.aceDitMilestoneDir(run, id), null);
  assert.equal(pv.readAceDitRunPrompt(run), null);
  assert.equal(fs.existsSync(path.join(run, 'previews')), false);  // listing writes nothing
});

test('first render saves the run prompt; two milestones keep their own takes', async () => {
  const run = path.join(root, 'ms-render');
  const dirs = ['loss_0.5', 'loss_0.4'].map(id => {
    const dir = path.join(run, 'milestones', id);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'adapter_model.safetensors'), 'w');
    return { id, dir };
  });
  const prompt = pv.ensureAceDitRunPrompt(run, () => pv.resolveAceDitPreviewPrompt(ds, [sample({ caption: 'rock' })], pv.ACE_DIT_PREVIEW_DEFAULTS, 'a'));
  assert.deepEqual(pv.readAceDitRunPrompt(run), prompt);

  const real = { ...aceClient };
  const wav = Buffer.alloc(64); wav.write('RIFF');
  Object.assign(aceClient, {
    submitLm: async () => 'lm', submitSynth: async () => 'synth', pollJob: async () => ({ status: 'done' }),
    getJobResult: async (id: string) => new Response(id === 'lm' ? JSON.stringify([{ audio_codes: '1' }]) : wav),
  });
  try {
    for (const m of dirs) {
      await pv.renderAceDitPreview({ runDir: run, step: 0, kind: 'milestone', milestone: m.id, ditModel: '', adapterDir: m.dir,
        prompt, seconds: 10, seeds: [{ seed: 1, kind: 'fixed' }] });
    }
  } finally { Object.assign(aceClient, real); }
  const takes = pv.listAceDitPreviews(run);
  assert.deepEqual(takes.map(r => [r.milestone, r.status]), [['loss_0.5', 'done'], ['loss_0.4', 'done']]);
  assert.match(takes[0].file!, /^milestone-loss_0\.5-[a-f0-9]{8}\.wav$/);
  assert.ok(pv.aceDitPreviewAudioPath(run, takes[0].file!));
});
