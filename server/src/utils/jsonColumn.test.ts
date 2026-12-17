// jsonColumn.test.ts — the fallback policy every JSON column reader shares.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  clampQueryInt,
  optionalQueryInt,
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

test('a bounded query integer cannot reach SQLite as LIMIT -1', () => {
  // `LIMIT -1` means "no limit" in SQLite, so the documented cap has to be
  // applied here rather than trusted from the query string.
  assert.equal(clampQueryInt('-1', 50, 1, 200), 1);
  assert.equal(clampQueryInt('99999', 50, 1, 200), 200);
  assert.equal(clampQueryInt('0', 50, 1, 200), 1);
  assert.equal(clampQueryInt('20', 50, 1, 200), 20);
  assert.equal(clampQueryInt('abc', 50, 1, 200), 50);
  assert.equal(clampQueryInt(undefined, 50, 1, 200), 50);
  assert.equal(clampQueryInt('12.9', 50, 1, 200), 12);
});

test('an unreadable numeric filter is reported, not silently dropped', () => {
  // NaN is the caller's signal to answer 400; returning 0 or undefined would
  // quietly serve every row when the caller asked for a filtered set.
  assert.equal(optionalQueryInt(undefined), undefined);
  assert.equal(optionalQueryInt(''), undefined);
  assert.equal(optionalQueryInt('  '), undefined);
  assert.equal(optionalQueryInt('7'), 7);
  assert.equal(optionalQueryInt('0'), 0);
  assert.ok(Number.isNaN(optionalQueryInt('abc')));
  assert.ok(Number.isNaN(optionalQueryInt('7.5')));
});
