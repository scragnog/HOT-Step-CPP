import assert from 'node:assert/strict';
import test from 'node:test';
import { alignLyrics, requestedScoreKey, shiftToRequestedKey, transposeAbc } from './scoreTransforms';

test('transposes accidentals, chords, octave and key with the existing score transposer', () => {
  const score = 'X:1\nM:4/4\nL:1/4\nK:D\n"D7/F#"F =F c B|\n';
  const result = transposeAbc(score, -1);
  assert.match(result, /^K:Db$/m);
  assert.match(result, /"Db7\/F"F _F c B\|/);
});

test('uses captured song key before the caption key', () => {
  assert.equal(requestedScoreKey('G minor', 'piano, key of D minor.'), 'G minor');
  assert.equal(requestedScoreKey('', 'piano, 90 BPM, key of D minor.'), 'D minor');
});

test('aligns each lyric block on vocal notes, skipping rests and ties', () => {
  const abc = 'X:1\nV: Vocal\nV: Ins\nK:C\n% Verse\nV: Vocal\nC2-|C z D E|\nV: Ins\nG4|\n% Chorus\nV: Vocal\nF G|\n';
  const result = alignLyrics(abc, '[Verse]\nWalk-ing home now\n[Chorus]\nSing loud');
  assert.match(result.abc, /C2-\|C z D E\|\nw:Walk- \* ing home/);
  assert.match(result.abc, /F G\|\nw:Sing loud/);
  assert.equal(result.remaining, 1);
  assert.throws(() => alignLyrics(result.abc, '[Verse]\nwords\n[Chorus]\nwords'), /existing w:/);
  assert.throws(() => alignLyrics(abc, '[Verse]\nwords'), /sections/);
});

test('requested key uses the shortest shift and refuses a mode change', () => {
  assert.equal(shiftToRequestedKey('K:C\nC|', 'Bb major'), -2);
  assert.equal(shiftToRequestedKey('K:Am\nA|', 'B minor'), 2);
  assert.throws(() => shiftToRequestedKey('K:C\nC|', 'C minor'), /different modes/);
  assert.match(transposeAbc('X:1\nK:C\nB c|', 1), /c d\|/);
});
