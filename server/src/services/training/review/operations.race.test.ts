import assert from 'node:assert/strict';
import { test } from 'node:test';
import { reviewCleanupSchema } from '../../../contracts/trainingReview.js';
import { withReviewMutation } from './operations.js';

test('a second client cannot select another rung while cleanup is deleting runs', async () => {
  let release!: () => void;
  let entered!: () => void;
  const started = new Promise<void>(resolve => { entered = resolve; });
  const deletion = new Promise<void>(resolve => { release = resolve; });
  const cleanup = withReviewMutation('dataset-race', async () => {
    entered();
    await deletion;
  });
  await started;
  await assert.rejects(withReviewMutation('dataset-race', () => {
    throw new Error('selection ran during cleanup');
  }), /already in progress/);
  release();
  await cleanup;
  await withReviewMutation('dataset-race', () => {});
});

test('review cleanup accepts either step independently and rejects invalid steps', () => {
  const pick = { datasetId: 'dataset', runId: 'run', runRevision: 1, reviewRevision: 'a'.repeat(64),
    step: 10, checkpointDir: 'rung', choice: { caches: false, otherCheckpoints: true, otherRuns: false, resume: false, otherPreviews: false } };
  assert.equal(reviewCleanupSchema.parse(pick).arStep, undefined);
  assert.equal(reviewCleanupSchema.parse({ ...pick, arStep: 5 }).arStep, 5);
  assert.equal(reviewCleanupSchema.parse({ ...pick, narStep: 20 }).narStep, 20);
  assert.equal(reviewCleanupSchema.safeParse({ ...pick, arStep: -1 }).success, false);
  assert.equal(reviewCleanupSchema.safeParse({ ...pick, narStep: 1.5 }).success, false);
});
