import assert from 'node:assert/strict';
import test from 'node:test';
import { levelDb, LEVEL_FLOOR_DB } from './levelDb';

function sine(amplitude: number, cycles = 64, perCycle = 64): Float32Array {
  const out = new Float32Array(cycles * perCycle);
  for (let i = 0; i < out.length; i++) out[i] = amplitude * Math.sin((2 * Math.PI * i) / perCycle);
  return out;
}

// A whole number of cycles, so the RMS of a sine is exactly amplitude / sqrt(2).
test('a full-scale sine reads 0 dBFS peak and -3.01 dBFS RMS', () => {
  const r = levelDb(sine(1));
  console.log('full-scale sine:', r);
  assert.ok(Math.abs(r.peakDb - 0) < 0.1, `peak ${r.peakDb}`);
  assert.ok(Math.abs(r.rmsDb - -3.01) < 0.1, `rms ${r.rmsDb}`);
});

test('a 0.1 amplitude sine reads -20 dBFS peak and -23.01 dBFS RMS', () => {
  const r = levelDb(sine(0.1));
  console.log('0.1 sine:', r);
  assert.ok(Math.abs(r.peakDb - -20) < 0.1, `peak ${r.peakDb}`);
  assert.ok(Math.abs(r.rmsDb - -23.01) < 0.1, `rms ${r.rmsDb}`);
});

test('silence and an empty buffer clamp to -90 instead of -Infinity', () => {
  assert.equal(LEVEL_FLOOR_DB, -90);
  assert.deepEqual(levelDb(new Float32Array(2048)), { peakDb: -90, rmsDb: -90 });
  assert.deepEqual(levelDb(new Float32Array(0)), { peakDb: -90, rmsDb: -90 });
});

test('a negative peak counts and a signal below the floor clamps to it', () => {
  const r = levelDb(Float32Array.from([0, -0.5, 0.25, 0]));
  assert.ok(Math.abs(r.peakDb - -6.02) < 0.1, `peak ${r.peakDb}`);
  assert.equal(levelDb(Float32Array.from([1e-6, -1e-6])).peakDb, -90);
});
