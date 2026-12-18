import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { KEY_TO_CAMELOT, camelotColor, keyCompat } from './camelot';

describe('KEY_TO_CAMELOT', () => {
  it('maps every major to B and every minor to A, one position each', () => {
    assert.equal(KEY_TO_CAMELOT.C, '8B');
    assert.equal(KEY_TO_CAMELOT.Am, '8A');
    assert.equal(KEY_TO_CAMELOT.B, '1B');
    assert.equal(KEY_TO_CAMELOT['G#m'], '1A');
    assert.equal(Object.keys(KEY_TO_CAMELOT).length, 24);
    assert.equal(new Set(Object.values(KEY_TO_CAMELOT)).size, 24);
  });
});

describe('camelotColor', () => {
  it('gives both halves of a position the same hue', () => {
    assert.equal(camelotColor('8B'), '#e91e63');
    assert.equal(camelotColor('8A'), '#e91e63');
  });

  it('falls back to grey for no code and for an unknown one', () => {
    assert.equal(camelotColor(''), '#555');
    assert.equal(camelotColor('13B'), '#555');
  });
});

describe('keyCompat', () => {
  it('calls the same code a match', () => {
    assert.equal(keyCompat('8B', '8B'), 'compat');
  });

  it('calls one step on the same half a match, and wraps 12 to 1', () => {
    assert.equal(keyCompat('8B', '9B'), 'compat');
    assert.equal(keyCompat('9B', '8B'), 'compat');
    assert.equal(keyCompat('12B', '1B'), 'compat');
    assert.equal(keyCompat('1A', '12A'), 'compat');
  });

  it('calls the other half of the same position adjacent', () => {
    assert.equal(keyCompat('8B', '8A'), 'adjacent');
  });

  it('calls two steps on the same half adjacent, and wraps 11 to 1', () => {
    assert.equal(keyCompat('8B', '10B'), 'adjacent');
    assert.equal(keyCompat('11B', '1B'), 'adjacent');
  });

  it('calls anything else a clash, including a missing code', () => {
    assert.equal(keyCompat('8B', '5B'), 'clash');
    assert.equal(keyCompat('8B', '10A'), 'clash');
    assert.equal(keyCompat('', '8B'), 'clash');
    assert.equal(keyCompat('8B', ''), 'clash');
  });
});
