import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fmtElapsed, fmtVal, nearestIndex } from './chartPrimitives';

test('fmtVal keeps a loss and a learning rate readable side by side', () => {
  assert.equal(fmtVal(0), '0');
  assert.equal(fmtVal(0.41234), '0.4123');
  assert.equal(fmtVal(2.5), '2.50');
  assert.equal(fmtVal(1234.6), '1235');
  // 1.5e-4 is the learning rate; %e is how the axis has always shown it.
  assert.equal(fmtVal(1.5e-4), '1.50e-4');
  assert.equal(fmtVal(240_000), '2.40e+5');
});

test('fmtElapsed is a clock and never negative', () => {
  assert.equal(fmtElapsed(90_000), '1:30');
  // The readout rounds to the nearest second, not down.
  assert.equal(fmtElapsed(90_500), '1:31');
  assert.equal(fmtElapsed(3_600_000), '1:00:00');
  // A clock skew must not render "-1:-30" in the readout.
  assert.equal(fmtElapsed(-500), '0:00');
});

test('nearestIndex snaps to the closest ascending sample', () => {
  assert.equal(nearestIndex([], 1), -1);
  assert.equal(nearestIndex([2], 9), 0);
  assert.equal(nearestIndex([0, 1, 2, 3], 1.4), 1);
  assert.equal(nearestIndex([0, 1, 2, 3], 1.6), 2);
  // Outside the domain it pins to the end, not past it.
  assert.equal(nearestIndex([0, 1, 2, 3], 99), 3);
  assert.equal(nearestIndex([0, 1, 2, 3], -99), 0);
});
