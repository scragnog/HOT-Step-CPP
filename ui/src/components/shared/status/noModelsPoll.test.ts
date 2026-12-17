import assert from 'node:assert/strict';
import test from 'node:test';
import { engineNotice, noModelsRefetchInterval, NO_MODELS_POLL_MS } from './noModelsPoll';

/** A query snapshot shaped like the one the poller receives. Taking the type
 *  from the consumer means a change to its state shape fails here. */
const snap = (ready: boolean, noModels: boolean, failed = false) =>
  ({
    state: {
      data: { engine: { ready, bootStatus: '', noModels, failed } },
      status: 'success',
      errorUpdateCount: 0,
    },
  }) as unknown as Parameters<typeof noModelsRefetchInterval>[0];

test('keeps polling through ready=true so a later noModels=true is seen', () => {
  assert.equal(noModelsRefetchInterval(snap(true, false)), NO_MODELS_POLL_MS); // startup snapshot
  assert.equal(noModelsRefetchInterval(snap(false, true)), NO_MODELS_POLL_MS); // after the scan
});

test('chooses failure before missing models, and stays silent for healthy or starting engines', () => {
  assert.equal(engineNotice({ failed: true, noModels: false }), 'failed');
  assert.equal(engineNotice({ failed: true, noModels: true }), 'failed');
  assert.equal(engineNotice({ failed: false, noModels: true }), 'no-models');
  assert.equal(engineNotice({ failed: false, noModels: false }), null);
  assert.equal(engineNotice(undefined), null);
});

test('keeps polling through failure and recovery', () => {
  assert.equal(noModelsRefetchInterval(snap(false, false, true)), NO_MODELS_POLL_MS);
  assert.equal(noModelsRefetchInterval(snap(false, false)), NO_MODELS_POLL_MS);
});
