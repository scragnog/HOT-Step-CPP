import assert from 'node:assert/strict';
import test from 'node:test';
import {
  nextTempoFactor,
  scaledScoreBpmOf,
  scoreBpmOf,
  scoreDetailsDifferOf,
  scoreKeyOf,
  scoreTempoFactorOf,
} from './coverScore';

test('the tempo comes from the Q header and is 0 without one', () => {
  assert.equal(scoreBpmOf('X:1\nQ:1/4=120\nK:C major\n'), 120);
  assert.equal(scoreBpmOf('X:1\nQ:1/4=97.5\nK:C\n'), 98);
  assert.equal(scoreBpmOf('X:1\nQ:"Slowly" 1/4=66\nK:C\n'), 66);
  assert.equal(scoreBpmOf('X:1\nK:C\n'), 0);
  assert.equal(scoreBpmOf(''), 0);
});

test('a tempo factor belongs to the score it was set on', () => {
  const scale = { abc: 'X:1\nQ:1/4=120\n', factor: 0.5 };
  assert.equal(scoreTempoFactorOf(scale, 'X:1\nQ:1/4=120\n'), 0.5);
  assert.equal(scoreTempoFactorOf(scale, 'X:1\nQ:1/4=90\n'), 1);
  assert.equal(scoreTempoFactorOf({ abc: '', factor: 2 }, ''), 2);
});

test('the scaled tempo rounds, and a press multiplies the current factor', () => {
  assert.equal(scaledScoreBpmOf(120, 0.5), 60);
  assert.equal(scaledScoreBpmOf(97, 2), 194);
  assert.equal(nextTempoFactor(1, 0.5), 0.5);
  assert.equal(nextTempoFactor(0.5, 2), 1);
  assert.equal(nextTempoFactor(2, 0.5), 1);
});

test('the key label capitalises its mode and keeps the accidentals', () => {
  assert.equal(scoreKeyOf('X:1\nK:C major\n'), 'C Major');
  assert.equal(scoreKeyOf('X:1\nK:F#m\n'), 'F# Minor');
  assert.equal(scoreKeyOf('X:1\nK:Ddor\n'), 'D Dorian');
  assert.equal(scoreKeyOf('X:1\nK:Bb\n'), 'Bb Major');
  assert.equal(scoreKeyOf('X:1\n'), '');
});

test('the save line shows only when the score disagrees with the analysis', () => {
  const base = {
    leadSheetMode: true,
    datasetAnalysis: true,
    analysis: { bpm: 120, key: 'C major' },
    scoreBpm: 120,
    scoreKey: 'C Major',
  };
  assert.equal(scoreDetailsDifferOf(base), false);
  assert.equal(scoreDetailsDifferOf({ ...base, scoreBpm: 121 }), true);
  assert.equal(scoreDetailsDifferOf({ ...base, scoreKey: 'D Major' }), true);
  assert.equal(scoreDetailsDifferOf({ ...base, analysis: { bpm: 120.4, key: 'c major' } }), false);
  assert.equal(scoreDetailsDifferOf({ ...base, leadSheetMode: false }), false);
  assert.equal(scoreDetailsDifferOf({ ...base, datasetAnalysis: false }), false);
  assert.equal(scoreDetailsDifferOf({ ...base, analysis: null }), false);
  assert.equal(scoreDetailsDifferOf({ ...base, scoreBpm: 0 }), false);
  assert.equal(scoreDetailsDifferOf({ ...base, scoreKey: '' }), false);
});
