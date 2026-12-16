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
  const partial = alignLyrics(abc, '[Verse 1] words');
  assert.match(partial.abc, /w:words/);
  assert.deepEqual(partial.skipped, ['2. Chorus']);
});

test('uses inline backing vocals and reports skipped score sections and unmatched lyric tags', () => {
  const abc = 'X:1\nV: Vocal\nK:C\n% Pre-Chorus\nV: Vocal\nA B|\n% Outro\nV: Vocal\nC D E F|\n';
  const lyrics = '[Intro - Instrumental]\n[Bridge]\nFar away\n[Outro - Instrumental] (Sing loud)';
  const result = alignLyrics(abc, lyrics);
  assert.match(result.abc, /C D E F\|\nw:\(Sing loud\) \* \*/);
  assert.doesNotMatch(result.abc, /A B\|\nw:/);
  assert.deepEqual(result.skipped, ['1. Pre-Chorus']);
  assert.deepEqual(result.unmatched, ['2. Bridge']);
  assert.equal(result.remaining, 0);
});

test('keeps repeat blocks in order and leaves a no-op score byte for byte', () => {
  const abc = 'X:1\r\nV: Vocal\r\nK:C\r\n% Chorus\r\nV: Vocal\r\nC D|\r\n% Chorus\r\nV: Vocal\r\nE F|\r\n';
  const result = alignLyrics(abc, '[Chorus]\r\nSing loud\r\n[Chorus]\r\nSing low');
  assert.match(result.abc, /C D\|\r\nw:Sing loud[\s\S]+E F\|\r\nw:Sing low/);
  assert.equal(alignLyrics(abc, '[Verse]\nWords').abc, abc);
  assert.throws(() => alignLyrics(abc, '\nFirst line\n[Chorus]\nNext line'), /Lyric line 2.*First line/);
});

test('requested key uses the shortest shift and refuses a mode change', () => {
  assert.equal(shiftToRequestedKey('K:C\nC|', 'Bb major'), -2);
  assert.equal(shiftToRequestedKey('K:Am\nA|', 'B minor'), 2);
  assert.throws(() => shiftToRequestedKey('K:C\nC|', 'C minor'), /different modes/);
  assert.match(transposeAbc('X:1\nK:C\nB c|', 1), /c d\|/);
});
