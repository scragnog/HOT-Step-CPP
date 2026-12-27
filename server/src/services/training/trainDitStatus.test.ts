import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-dit-status-'));
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.DATA_DIR = path.join(root, 'library');
process.env.ACESTEPCPP_ADAPTERS = path.join(root, 'adapters');
const st = await import('./trainDitStatus.js');
after(() => fs.rmSync(root, { recursive: true, force: true }));

/** A finished run trained from `slug`, logging the tensors folder as the engine does. */
function run(base: string, name: string, stamp: string, slug: string, config: Record<string, unknown> = {}, rootLog: Record<string, unknown> = {}): string {
  const dir = path.join(root, 'adapters', base, name, stamp);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'adapter_model.safetensors'), 'w');
  fs.writeFileSync(path.join(dir, 'dit_train_log.json'), JSON.stringify({
    config: { tensors: path.join(root, 'training', 'tensors', slug, 'variant'), ...config }, ...rootLog,
  }));
  return dir;
}

test('the finished run is found under another adapter name and after a newer preprocess for another base', () => {
  run('dit-xl-sft', 'wbmix', '2026-01-01_00-00-00', 'wbmix');
  const finished = run('dit-xl-sft', 'wbmix2', '2026-01-02_00-00-00', 'wbmix');
  run('dit-xl-sft', 'other', '2026-01-03_00-00-00', 'other');
  run('dit-xl-sft', 'wbmix2', '2026-01-04_00-00-00-calibrated', 'wbmix');
  // A newer variant for another base: the form's status now points at dit-turbo.
  const variant = path.join(root, 'training', 'tensors', 'wbmix', 'acestep-v15-turbo');
  fs.mkdirSync(variant, { recursive: true });
  fs.writeFileSync(path.join(variant, 'preprocess_meta.json'), JSON.stringify({ model_variant: 'acestep-v15-turbo', created_at: '2026-02-01' }));
  const status = st.readTrainDitStatus({ slug: 'wbmix' } as never, {});
  assert.equal(status.adapterExists, false);

  assert.equal(st.latestDitRun('wbmix'), finished);
  assert.equal(st.latestDitRun('wbmix', 'wbmix'), path.join(root, 'adapters', 'dit-xl-sft', 'wbmix', '2026-01-01_00-00-00'));
  assert.equal(st.latestDitRun('wbmix', 'nothing'), '');
  assert.equal(st.latestDitRun('never-trained'), '');
});

test('epoch labels: a fresh run, a continued one, and one whose log has no figure', () => {
  // 25 songs at grad accum 4, batch 1: 7 optimizer steps per epoch.
  const cfg = { samples: 25, batch: 1, grad_accum: 4 };
  const fresh = run('dit-base', 'e', '2026-01-01_00-00-00', 'e', cfg, { saved_epoch: 300, epochs_run: 320 });
  assert.deepEqual(st.ditStepEpochs(fresh, [0, 7, 8, 2450]), { stepEpochs: { 7: 1, 8: 2, 2450: 350 }, priorEpochs: 0 });
  const resumed = run('dit-base', 'e', '2026-01-02_00-00-00', 'e', { ...cfg, init_adapter: fresh }, { saved_epoch: 50 });
  assert.deepEqual(st.ditStepEpochs(resumed, [70]), { stepEpochs: { 70: 310 }, priorEpochs: 300 });
  // A second continuation, its recorded path from before the adapters folder moved.
  const again = run('dit-base', 'e', '2026-01-03_00-00-00', 'e', { ...cfg, init_adapter: '/old/place/2026-01-02_00-00-00' });
  assert.equal(st.ditStepEpochs(again, [7]).stepEpochs[7], 351);
  const old = run('dit-base', 'e', '2026-01-04_00-00-00', 'e');
  assert.deepEqual(st.ditStepEpochs(old, [7]), { stepEpochs: {}, priorEpochs: null });
  const orphan = run('dit-base', 'e', '2026-01-05_00-00-00', 'e', { ...cfg, init_adapter: '/gone/run' });
  assert.deepEqual(st.ditStepEpochs(orphan, [7]), { stepEpochs: {}, priorEpochs: null });
});

test('the run list: newest first with its last loss, and a calibrated bake only once its plain run is gone', () => {
  const log = (created_at: string, final_loss: number) => ({ created_at, final_loss });
  const older = run('dit-xl-sft', 'pick', '2026-03-01_00-00-00', 'pick', {}, log('a', 0.5));
  const newer = run('dit-base', 'pick-b', '2026-03-02_00-00-00', 'pick', {}, log('b', 0.25));
  const baked = run('dit-xl-sft', 'pick', '2026-03-03_00-00-00-calibrated', 'pick', {}, log('a', 0.5));
  assert.deepEqual(st.listDitRuns('pick').map(r => [r.run, r.name, r.finalLoss]), [[newer, 'pick-b', 0.25], [older, 'pick', 0.5]]);
  // A typed name of another dataset's runs joins the list.
  assert.equal(st.listDitRuns('pick', 'other').some(r => r.name === 'other'), true);
  fs.rmSync(older, { recursive: true });
  assert.equal(st.latestDitRun('pick'), baked);
  assert.equal(st.latestDitRun('pick', 'pick'), baked);

  assert.equal(st.readTrainDitStatus({ slug: 'pick' } as never, { run: newer }).finalLoss, 0.25);
  assert.equal(st.ditRunUnderRoot(newer), newer);
  assert.equal(st.ditRunUnderRoot(root), null);
  assert.equal(st.ditRunUnderRoot(path.join(root, 'adapters')), null);
});
