import assert from 'node:assert/strict';
import test from 'node:test';
import { coverStyleInputs } from './coverStylePool';

test('cover pool captures each caption and the prepared source settings independently', () => {
  const input = { caption: 'draft', controls: { strength: 0.5 }, source: 'prepared-source' };
  const rows = coverStyleInputs(input, [{ id: 'a', label: 'A', value: 'first' }, { id: 'b', label: 'B', value: 'second' }]);
  input.controls.strength = 0.9;
  assert.deepEqual(rows.map(row => row.caption), ['first', 'second']);
  assert.deepEqual(rows.map(row => row.source), ['prepared-source', 'prepared-source']);
  assert.deepEqual(rows.map(row => row.controls.strength), [0.5, 0.5]);
  assert.equal(input.caption, 'draft');
});
