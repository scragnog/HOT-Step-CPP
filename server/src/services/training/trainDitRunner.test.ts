import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.join(process.cwd(), '.test-dit-settle-'));
process.env.TRAINING_DIR = path.join(root, 'training');
process.env.DATA_DIR = path.join(root, 'library');
const { settleDitAdapter } = await import('./trainDitRunner.js');
after(() => fs.rmSync(root, { recursive: true, force: true }));

test('calibration without codes is skipped and the presets are refreshed', async () => {
  const opts = { calibrate: true, calibrateRepoint: true, stages: ['train', 'export'], tensorsDir: root, adapterDir: path.join(root, 'run'), initAdapter: '', variantKey: 'v' };
  const settle = async () => {
    const job = { id: 'j', datasetId: 'd', kind: 'train-dit', events: [] as any[], listeners: new Set() };
    const did: string[] = [];
    await settleDitAdapter(job as never, opts as never,
      (() => { did.push('presets'); return 0; }), async () => { did.push('calibrate'); return { id: 'c' }; });
    return { did, warned: job.events.some(e => e.level === 'warn') };
  };
  assert.deepEqual(await settle(), { did: ['presets'], warned: true });
  fs.writeFileSync(path.join(root, 'lm_codes.jsonl'), '{}\n');
  assert.deepEqual(await settle(), { did: ['calibrate'], warned: false });
});
