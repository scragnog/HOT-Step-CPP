// jsonColumn.test.ts — the fallback policy every JSON column reader shares.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  parseJsonArray,
  parseJsonObject,
  parseJsonValue,
} from './jsonColumn.js';

test('a corrupt column falls back instead of throwing', () => {
  // The failure this helper exists for: one unreadable row used to 500 the
  // whole list it appeared in.
  assert.deepEqual(parseJsonArray('{"not":"an array"}'), []);
  assert.deepEqual(parseJsonArray('not json at all'), []);
  assert.deepEqual(parseJsonArray(null), []);
  assert.deepEqual(parseJsonArray(undefined), []);
  assert.deepEqual(parseJsonArray(''), []);
  assert.deepEqual(parseJsonArray('   '), []);
  assert.deepEqual(parseJsonObject('[1,2,3]'), {});
  assert.deepEqual(parseJsonObject('42'), {});
  assert.deepEqual(parseJsonObject('{"a":1}'), { a: 1 });
  assert.deepEqual(parseJsonArray('["a","b"]'), ['a', 'b']);
  assert.equal(parseJsonValue('1', 'fallback' as unknown), 1);
});
