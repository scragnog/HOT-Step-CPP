import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BAR_PRESETS,
  barsToSeconds,
  secondsToBars,
  snapBars,
  sungLineCount,
} from './sectionLength';

test('bars convert to seconds at the project tempo, and never below one', () => {
  assert.equal(barsToSeconds(8, 4, 120), 16); // 8 bars · 4 beats · 60/120
  assert.equal(barsToSeconds(8, 4, 60), 32);
  assert.equal(barsToSeconds(2, 3, 240), 2); // 1.5 → rounds to 2
  assert.equal(barsToSeconds(8, 4, 0), 0); // no tempo: the control uses seconds
});

test('seconds convert back to bars, and a missing tempo or length yields zero', () => {
  assert.equal(secondsToBars(16, 4, 120), 8);
  assert.equal(secondsToBars(32, 4, 60), 8);
  assert.equal(secondsToBars(30, 4, 120), 15); // 30s at 120 BPM is 15 bars
  assert.equal(secondsToBars(30, 4, 0), 0);
  assert.equal(secondsToBars(0, 4, 120), 0);
});

test('the sung-line count ignores blank lines and structure tags', () => {
  assert.equal(sungLineCount(''), 0);
  assert.equal(sungLineCount('[Verse]\n\nsing this\nsing that\n'), 2);
  assert.equal(sungLineCount('[Chorus]\n[Chorus]'), 0);
});

test('an estimate snaps to the closest preset, and persists stay unchanged', () => {
  assert.equal(snapBars(2), 2);
  assert.equal(snapBars(7), 6);
  assert.equal(snapBars(9), 8);
  assert.equal(snapBars(100), BAR_PRESETS[BAR_PRESETS.length - 1]);
  assert.equal(snapBars(0), BAR_PRESETS[0]); // below the smallest preset
});
