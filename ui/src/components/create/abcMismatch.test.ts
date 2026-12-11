import assert from 'node:assert/strict';
import test from 'node:test';
import { abcMismatch } from './abcMismatch';

test('compares and syncs opening ABC metadata', () => {
  const abc = 'X:1\nQ:1/4=74\nK:Bb\nB2|';
  assert.deepEqual(abcMismatch(abc, 'D major', 72), { scoreKey: 'A# major', scoreBpm: 74, keyDiffers: true, bpmDiffers: true });
  assert.equal(abcMismatch(abc, 'A# major', 74).keyDiffers, false);
  assert.equal(abcMismatch(abc, 'Bb major', 74).bpmDiffers, false);
  assert.equal(abcMismatch(abc, '', 0).keyDiffers, false);
  assert.equal(abcMismatch('Q:1/8=148\nK:Am\nA2|', 'A minor', 74).bpmDiffers, false);
  assert.equal(abcMismatch('K:C\nQ:1/4=90\nC2|', 'C major', 80).scoreBpm, 0);
  assert.equal(abcMismatch('Q:1/4=74\nK:Dmix\nD2|', 'D major', 74).scoreKey, '');
});
