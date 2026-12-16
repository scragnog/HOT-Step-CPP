import { test } from 'node:test';
import assert from 'node:assert/strict';
import { soundingPitches } from '../yue2/abcTranspose.js';
import { buildFlashCoverScore, flashScoreMetas } from './cover.js';

// ACE-Music-V1-Flash at 5498bfe, src/tests/test_cover.py.
const score = `X:1
T:
M:4/4
L:1/16
Q:1/4=120
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:Bb
% verse
V: Vocal
"Bb"B2c2c2c2c4E2F2-|"Eb"F2d4d6z4|
V: Ins
Z|z12z2d2|
`;

test('Flash reads score metadata in plan spelling', () => {
  assert.deepEqual(flashScoreMetas(score), { keyscale: 'B♭ major', timesignature: '4', bpm: 120 });
  assert.deepEqual(flashScoreMetas('M:6/8\nQ:3/8=60\nK:F#m\n'), {
    keyscale: 'F# minor', timesignature: '6', bpm: 90,
  });
  assert.deepEqual(flashScoreMetas('K:Ddor\n'), {});
});

test('vocal octave shifts preserve headers, chords, decorations, and accompaniment', () => {
  const up = buildFlashCoverScore(score, 0, 1);
  assert.ok(up.includes(`V: Vocal\n"Bb"b2c'2c'2c'2c'4e2f2-|"Eb"f2d'4d'6z4|\nV: Ins\nZ|z12z2d2|`));
  assert.equal(up.split('% verse')[0], score.split('% verse')[0]);
  assert.equal(buildFlashCoverScore(up, 0, -1), score);
  assert.equal(buildFlashCoverScore("X:1\nL:1/8\nK:C\n^C,=D_E [CEG]c' {g}a z2|\n", 0, -1),
    'X:1\nL:1/8\nK:C\n^C,,=D,_E, [C,E,G,]c {G}A z2|\n');
  assert.equal(buildFlashCoverScore('K:C\n[K:G]!trill!B c % Bb\n', 0, 1), "K:C\n[K:G]!trill!b c' % Bb\n");
});

test('semitone shift moves both voices before the separate vocal octave shift', () => {
  const [vocal, ins] = soundingPitches(score);
  for (let keyShift = -12; keyShift <= 12; keyShift++) {
    for (const octave of [-2, 0, 2]) {
      const moved = buildFlashCoverScore(score, keyShift, octave);
      assert.deepEqual(soundingPitches(moved).filter(track => track.length > 0), [
        vocal.map(note => note + keyShift + 12 * octave),
        ins.map(note => note + keyShift),
      ]);
    }
  }
  assert.equal(flashScoreMetas(buildFlashCoverScore(score, 5, 0)).keyscale, 'E♭ major');
});
