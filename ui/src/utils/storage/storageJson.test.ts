import assert from 'node:assert/strict';
import test from 'node:test';

// The module reads `localStorage` per call and holds no state, so one stub can
// stand in for the browser and `blocked` can model private mode / a full quota.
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
Object.assign(globalThis, { localStorage: backing });

const {
  readJson,
  readJsonOrNull,
  readJsonString,
  readString,
  readStringOrNull,
  removeKey,
  writeJson,
  writeString,
} = await import('./storageJson');

test('JSON round-trips, and a missing or corrupt value reads as the fallback', () => {
  assert.equal(writeJson('json:form', { rank: 64, only: 'a.flac' }), true);
  assert.deepEqual(readJson('json:form', {}), { rank: 64, only: 'a.flac' });

  assert.deepEqual(
    readJson('json:absent', { safe: true }),
    { safe: true },
    'a missing key is a miss',
  );

  stored.set('json:corrupt', '{not json');
  assert.deepEqual(
    readJson('json:corrupt', { safe: true }),
    { safe: true },
    'corrupt JSON is a miss',
  );
});

test('readJsonString accepts a value an older build wrote unquoted', () => {
  stored.set('str:quoted', JSON.stringify('hello'));
  stored.set('str:legacy', 'hello');
  assert.equal(readJsonString('str:quoted'), 'hello');
  assert.equal(readJsonString('str:legacy'), 'hello', 'unquoted legacy text is not corrupt');
  assert.equal(readJsonString('str:absent', 'fallback'), 'fallback');
});

test('an absent plain string and an empty one stay distinguishable', () => {
  assert.equal(readStringOrNull('str:absent'), null);
  assert.equal(readString('str:absent', 'fallback'), 'fallback');

  assert.equal(writeString('str:empty', ''), true);
  assert.equal(readStringOrNull('str:empty'), '', 'empty is stored, not missing');
  assert.equal(readString('str:empty', 'fallback'), '', 'an empty setting must not fall back');
});

test('readJsonOrNull names absence while keeping a stored null distinct', () => {
  assert.equal(readJsonOrNull('json:none'), null);
  assert.equal(writeJson('json:obj', { a: 1 }), true);
  assert.deepEqual(readJsonOrNull('json:obj'), { a: 1 });
  assert.equal(writeJson('json:null', null), true);
  assert.equal(readJsonOrNull('json:null'), null, 'a stored null reads as absent, by design');
  assert.equal(writeJson('json:corrupt', 'x'), true);
  stored.set('json:corrupt', '{not json');
  assert.equal(readJsonOrNull('json:corrupt'), null);
});

test('writeString and removeKey report whether they landed', () => {
  assert.equal(writeString('str:flag', '1'), true);
  assert.equal(readString('str:flag'), '1');
  assert.equal(removeKey('str:flag'), true);
  assert.equal(readStringOrNull('str:flag'), null);
  assert.equal(removeKey('str:flag'), true, 'removing an absent key is still success');
});

test('blocked storage falls back and reports the failure instead of throwing', () => {
  blocked = true;
  try {
    assert.equal(writeJson('json:blocked', { a: 1 }), false);
    assert.equal(writeString('str:blocked', 'x'), false);
    assert.equal(removeKey('json:blocked'), false);
    assert.deepEqual(readJson('json:blocked', { safe: true }), { safe: true });
    assert.equal(readJsonString('json:blocked', 'fallback'), 'fallback');
    assert.equal(readStringOrNull('json:blocked'), null);
    assert.equal(readString('json:blocked', 'fallback'), 'fallback');
  } finally {
    blocked = false;
  }
});
