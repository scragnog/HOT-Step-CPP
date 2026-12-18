import assert from 'node:assert/strict';
import test from 'node:test';

import {
  toggleAdapterInStack,
  withAdapterScale,
  withAdapterWindow,
  type AdapterStackEntry,
} from './adapters.ts';

const STACK: AdapterStackEntry[] = [
  { path: 'a/artist.safetensors', scale: 0.8 },
  { path: 'b/style.safetensors', scale: 1.2, stepStart: 0.2, stepEnd: 0.9 },
];

test('toggle adds a missing path and removes a present one', () => {
  const added = toggleAdapterInStack(STACK, 'c/album.safetensors');
  assert.deepEqual(
    added.map((a) => a.path),
    ['a/artist.safetensors', 'b/style.safetensors', 'c/album.safetensors'],
  );
  assert.equal(added[2]?.scale, 1);

  const withScale = toggleAdapterInStack(STACK, 'c/album.safetensors', 0.35);
  assert.equal(withScale[2]?.scale, 0.35);

  const removed = toggleAdapterInStack(STACK, 'a/artist.safetensors');
  assert.deepEqual(
    removed.map((a) => a.path),
    ['b/style.safetensors'],
  );
  // Toggling is a filter on the old array; the input stays untouched.
  assert.equal(STACK.length, 2);
});

test('a scale edit touches exactly the named entry', () => {
  const next = withAdapterScale(STACK, 'b/style.safetensors', 0.5);
  assert.equal(next[0]?.scale, 0.8);
  assert.equal(next[1]?.scale, 0.5);
  assert.equal(next[1]?.stepStart, 0.2, 'the window survives a scale edit');
  assert.equal(STACK[1]?.scale, 1.2, 'the input is not mutated');
});

test('a window edit sets the range, and the full range strips it', () => {
  const narrowed = withAdapterWindow(STACK, 'a/artist.safetensors', 0.1, 0.6);
  assert.equal(narrowed[0]?.stepStart, 0.1);
  assert.equal(narrowed[0]?.stepEnd, 0.6);
  assert.equal(narrowed[1]?.stepStart, 0.2, 'another entry keeps its own window');

  const alwaysOn = withAdapterWindow(STACK, 'b/style.safetensors', 0, 1);
  assert.equal('stepStart' in (alwaysOn[1] ?? {}), false, 'the full range is stripped');
  assert.equal('stepEnd' in (alwaysOn[1] ?? {}), false);
  assert.equal(alwaysOn[1]?.scale, 1.2, 'the strip keeps the scale');
  assert.equal(STACK[1]?.stepStart, 0.2, 'the input is not mutated');
});
