import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pickNearestTempo } from './nearestBpm';

const tempo = (t: { bpm?: number }) => t.bpm;

test('picks the nearest tempo and sends ties to the earlier track', () => {
  const tracks = [{ bpm: 100 }, { bpm: 128 }, { bpm: 156 }];
  assert.equal(pickNearestTempo(tracks, 127, tempo)?.bpm, 128);
  // 114 is the same distance from 100 and 128; the walk keeps the first.
  assert.equal(pickNearestTempo(tracks, 114, tempo)?.bpm, 100);
});

test('falls back to the first track with no song tempo or no track tempos', () => {
  const tracks = [{ bpm: undefined }, { bpm: 90 }];
  assert.equal(pickNearestTempo(tracks, undefined, tempo)?.bpm, undefined);
  assert.equal(pickNearestTempo(tracks, 0, tempo)?.bpm, undefined);
  assert.equal(pickNearestTempo([{ bpm: undefined }, { bpm: 0 }], 120, tempo)?.bpm, undefined);
});

test('empty input is null, and unusable tempos are skipped', () => {
  assert.equal(pickNearestTempo([], 120, tempo), null);
  const tracks = [{ bpm: undefined }, { bpm: -4 }, { bpm: 121 }];
  assert.equal(pickNearestTempo(tracks, 120, tempo)?.bpm, 121);
});
