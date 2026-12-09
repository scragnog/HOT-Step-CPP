import assert from 'node:assert/strict';
import test from 'node:test';
import { KEY_SIGNATURES, keyLabel, keyOption } from './keyScale';

test('key options display conventional names and match saved and ABC keys', () => {
  assert.equal(KEY_SIGNATURES.length, 25);
  for (const [sharp, flat] of [['C# major', 'Db major'], ['D# major', 'Eb major'], ['G# major', 'Ab major'], ['A# major', 'Bb major'], ['D# minor', 'Eb minor'], ['A# minor', 'Bb minor']]) {
    assert.equal(keyLabel(sharp), flat);
    assert.equal(keyOption(flat), sharp);
    assert.equal(keyOption(sharp), sharp);
  }
  assert.equal(keyOption('B♭ Major'), 'A# major');
  assert.equal(keyLabel('G# minor'), 'G# minor');
});
