import assert from 'node:assert/strict';
import test from 'node:test';

const stored = new Map<string, string>();
let blocked = false;
const backing = {
  getItem: (key: string) => {
    if (blocked) throw new Error('storage blocked');
    return stored.get(key) ?? null;
  },
  setItem: (key: string, value: string) => {
    if (blocked) throw new Error('quota exceeded');
    stored.set(key, value);
  },
  removeItem: (key: string) => {
    if (blocked) throw new Error('storage blocked');
    stored.delete(key);
  },
};
Object.assign(globalThis, { sessionStorage: backing });

const { readSessionString, readSessionStringOrNull, removeSessionKey, writeSessionString } =
  await import('./sessionStorage');

test('session strings round-trip and keep absent distinct from empty', () => {
  assert.equal(readSessionStringOrNull('miss'), null);
  assert.equal(readSessionString('miss', 'fallback'), 'fallback');

  assert.equal(writeSessionString('empty', ''), true);
  assert.equal(readSessionStringOrNull('empty'), '', 'empty is stored, not missing');
  assert.equal(readSessionString('empty', 'fallback'), '', 'an empty setting must not fall back');
});

test('blocked session storage falls back and reports writes as false', () => {
  blocked = true;
  try {
    assert.equal(writeSessionString('blocked', 'x'), false);
    assert.equal(removeSessionKey('blocked'), false);
    assert.equal(readSessionStringOrNull('blocked'), null);
    assert.equal(readSessionString('blocked', 'fallback'), 'fallback');
  } finally {
    blocked = false;
  }
});

test('removeSessionKey removes a stored value and reports success when absent', () => {
  assert.equal(writeSessionString('gone', '1'), true);
  assert.equal(removeSessionKey('gone'), true);
  assert.equal(readSessionStringOrNull('gone'), null);
  assert.equal(removeSessionKey('gone'), true, 'removing an absent key is still success');
});
