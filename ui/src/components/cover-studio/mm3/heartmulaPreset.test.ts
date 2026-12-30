import assert from 'node:assert/strict';
import test from 'node:test';
import { copyHeartmulaTags, hasHeartmulaTags, heartmulaTagInputs, validHeartmulaTags } from './heartmulaCoverState';

test('applying and queueing presets copies all four fields, including empty ones', () => {
  const first = { topic: '', genre: 'folk', instrument: '', mood: 'calm' };
  const second = { topic: 'rain', genre: '', instrument: 'piano', mood: '' };
  const input = { heartmulaTags: { topic: 'old', genre: 'old', instrument: 'old', mood: 'old' }, controls: { seed: 7 } };
  assert.deepEqual(copyHeartmulaTags(first), first);
  const rows = heartmulaTagInputs(input, [first, second]);
  first.genre = 'changed'; input.controls.seed = 9;
  assert.deepEqual(rows.map(row => row.heartmulaTags), [
    { topic: '', genre: 'folk', instrument: '', mood: 'calm' }, second,
  ]);
  assert.deepEqual(rows.map(row => row.controls.seed), [7, 7]);
  assert.equal(input.heartmulaTags.topic, 'old');
});

test('tag validity enforces each field limit and banned characters', () => {
  const tags = { topic: '', genre: 'folk', instrument: '', mood: '' };
  assert.equal(hasHeartmulaTags(tags), true);
  assert.equal(hasHeartmulaTags({ ...tags, genre: ' ' }), false);
  assert.equal(validHeartmulaTags({ ...tags, genre: 'x'.repeat(512) }), true);
  for (const genre of ['x'.repeat(513), '[x]', 'a;b', 'a\nb']) assert.equal(validHeartmulaTags({ ...tags, genre }), false);
});
