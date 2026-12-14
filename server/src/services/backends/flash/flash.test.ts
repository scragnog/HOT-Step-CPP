import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { flashExtensions, flashOptions } from './index.js';

const header = fs.readFileSync(fileURLToPath(new URL('../../../../../engine/src/flash/flash-pipeline.h', import.meta.url)), 'utf8');

// The knobs the top bar shows must start where the engine does, or a render with untouched
// controls would not be the engine's default render.
test('declared Flash defaults equal the engine Request defaults', () => {
  const declared = Object.fromEntries(flashExtensions.map(p => [p.key, p.default]));
  for (const [stage, name] of [['plan', 'Plan'], ['abc', 'Abc'], ['music', 'Music']]) {
    const match = header.match(new RegExp(`StageSampling ${stage}_sampling\\{([^}]*)\\}`));
    assert.ok(match, `engine ${stage}_sampling`);
    // Engine order: temperature, top_p, penalty, top_k, window.
    const [temperature, topP, penalty, topK, window] = match[1].split(',').map(Number);
    assert.deepEqual(
      [declared[`flash${name}Temperature`], declared[`flash${name}TopP`], declared[`flash${name}Penalty`],
        declared[`flash${name}TopK`], declared[`flash${name}Window`]],
      [temperature, topP, penalty, topK, window], stage);
  }
  assert.equal(declared.flashSampler, header.match(/std::string sampler = "(\w+)"/)?.[1]);
  assert.equal(declared.flashRedo, header.match(/int redo = (\d+)/)?.[1]);
  assert.equal(declared.flashAbc, header.match(/bool abc = (\w+)/)?.[1] === 'true');
  assert.equal(declared.flashDepth, Number(header.match(/int depth = (\d+)/)?.[1]));
  assert.equal(declared.flashSteps, 0, '0 lets the engine pick the solver\'s own step count');
});

test('flashOptions fills defaults and rejects out-of-range knobs', () => {
  const options = flashOptions({});
  for (const p of flashExtensions) assert.equal(options[p.key], p.default, p.key);
  assert.equal(flashOptions({ flashSampler: 'midpoint', flashSteps: 8, flashMusicTopK: 40 }).flashMusicTopK, 40);
  for (const bad of [
    { flashSampler: 'heun' }, { flashSteps: 101 }, { flashSteps: 2.5 }, { flashRedo: '20' }, { flashAbc: 'no' },
    { flashPlanTemperature: 0 }, { flashAbcTopP: 1.5 }, { flashMusicWindow: 101 }, { flashMusicTopK: 0 },
  ]) {
    assert.throws(() => flashOptions(bad), /Flash/, JSON.stringify(bad));
  }
});
