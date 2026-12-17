import assert from 'node:assert/strict';
import test from 'node:test';
import { effectiveScale, lokrFactorization } from './yue2AitkModel';

test('effective scale follows the engine rule: alpha/rank, or alpha/dim with monolithic sites at 1', () => {
  // lokr-common.h: the largest factor not above the cap that divides the width.
  assert.deepEqual(lokrFactorization(2048, 4), [4, 512]);
  assert.deepEqual(lokrFactorization(12288, 4), [4, 3072]);
  assert.deepEqual(lokrFactorization(2048, 6), [4, 512]);

  const lora = effectiveScale({
    adapterType: 'lora',
    rank: 64,
    alpha: 64,
    lokrDim: 128,
    lokrFactor: 4,
  });
  assert.equal(lora?.factorised, 1);
  assert.equal(lora?.monolithic, null);
  assert.equal(lora?.factorisedSites, 4);
  assert.equal(
    effectiveScale({ adapterType: 'dora', rank: 64, alpha: 256, lokrDim: 128, lokrFactor: 4 })
      ?.factorised,
    4,
  );

  // The shipped LoKr preset: dim 128 factorizes all four sites, so alpha 256 is scale 2.
  const lokr = effectiveScale({
    adapterType: 'lokr',
    rank: 64,
    alpha: 256,
    lokrDim: 128,
    lokrFactor: 4,
  });
  assert.equal(lokr?.factorised, 2);
  assert.equal(lokr?.factorisedSites, 4);

  // At dim 512 the two 2048-wide outputs go monolithic and ignore alpha (K6).
  const mixed = effectiveScale({
    adapterType: 'lokr',
    rank: 64,
    alpha: 256,
    lokrDim: 512,
    lokrFactor: 4,
  });
  assert.equal(mixed?.factorised, 0.5);
  assert.equal(mixed?.factorisedSites, 2);
  assert.equal(mixed?.monolithic, 1);

  assert.equal(
    effectiveScale({ adapterType: 'lora', rank: 0, alpha: 64, lokrDim: 128, lokrFactor: 4 }),
    null,
  );
});
