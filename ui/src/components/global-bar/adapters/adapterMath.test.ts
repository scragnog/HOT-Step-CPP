import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  effectiveScale,
  stackHasWindows,
  windowEndPct,
  windowStartPct,
  windowStepsFromPct,
} from './adapterMath';

test('window percentages are the flip of the stored flow-matching t', () => {
  // Unexpressed window: the whole run, 0% to 100%.
  assert.equal(windowStartPct({}), 0);
  assert.equal(windowEndPct({}), 100);
  // steps 0.75 → 0.25 means "second quarter of the run".
  assert.equal(windowStartPct({ stepEnd: 0.75 }), 25);
  assert.equal(windowEndPct({ stepStart: 0.25 }), 75);
});

test('percentages convert back to the store pair', () => {
  assert.deepEqual(windowStepsFromPct(25, 75), { stepStart: 0.25, stepEnd: 0.75 });
  assert.deepEqual(windowStepsFromPct(0, 100), { stepStart: 0, stepEnd: 1 });
});

test('an inverted pair is ordered and clamped instead of inverting the window', () => {
  assert.deepEqual(windowStepsFromPct(75, 25), { stepStart: 0.25, stepEnd: 0.75 });
  assert.deepEqual(windowStepsFromPct(-40, 260), { stepStart: 0, stepEnd: 1 });
});

test('a window on any row forces runtime mode', () => {
  assert.equal(stackHasWindows([{ path: 'a', scale: 1 }]), false);
  assert.equal(
    stackHasWindows([
      { path: 'a', scale: 1 },
      { path: 'b', scale: 1, stepEnd: 0.5 },
    ]),
    true,
  );
  // stepStart 0 is an explicit setting, not an absent one.
  assert.equal(stackHasWindows([{ path: 'a', scale: 1, stepStart: 0 }]), true);
});

test('blend normalises weights to the budget, sum and single rows pass through', () => {
  const base = { weightSum: 2, count: 2, budget: 0.75 } as const;
  assert.equal(effectiveScale({ ...base, weight: 1, isBlend: true, multiStack: true }), 0.375);
  assert.equal(effectiveScale({ ...base, weight: 1, isBlend: false, multiStack: true }), 1);
  assert.equal(effectiveScale({ ...base, weight: 1.5, isBlend: true, multiStack: false }), 1.5);
  // No weights at all: split the budget evenly rather than dividing by zero.
  assert.equal(
    effectiveScale({
      weight: 0,
      isBlend: true,
      multiStack: true,
      budget: 0.8,
      weightSum: 0,
      count: 4,
    }),
    0.2,
  );
});
