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
