import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { TestContext } from 'node:test';
import { encodeWav } from './audioLevel.js';
import { evaluateAudioQuality } from './audioQualityEvaluator.js';

const sampleRate = 48000;

function scoreSamples(t: TestContext, samples: Float32Array) {
  const dir = fs.mkdtempSync(path.resolve('.tmp-audio-quality-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const file = path.join(dir, 'test.wav');
  fs.writeFileSync(
    file,
    encodeWav(
      {
        channels: [samples],
        sampleRate,
        numChannels: 1,
        sourceFormat: 's16',
      },
      's16',
    ),
  );
  return evaluateAudioQuality(file);
}

test('flat spectral flux from silence is neutral for word continuity', (t) => {
  const result = scoreSamples(t, new Float32Array(sampleRate));
  assert.equal(result.wordCuts, 0.5);
  assert.equal(result.raw.severeCuts, 0);
  assert.equal(result.raw.moderateCuts, 0);
});

test('regular percussion keeps a usable word continuity score', (t) => {
  const samples = Float32Array.from({ length: sampleRate * 8 }, (_, i) => {
    const time = i / sampleRate;
    const beatTime = time % 0.5;
    const backing = 0.2 * Math.sin(2 * Math.PI * 220 * time);
    const kick = 0.6 * Math.sin(2 * Math.PI * 85 * beatTime) * Math.exp(-beatTime * 65);
    return backing + kick;
  });
  const result = scoreSamples(t, samples);
  assert.ok(result.raw.severeCuts > 0);
  assert.ok(result.wordCuts >= 0.5, 'Normal drum hits should not drive the score into red');
  assert.ok(
    Math.abs(result.score - (0.4 * result.metallic + 0.4 * result.wordCuts + 0.2 * result.noise)) <
      1e-12,
  );
});

function hissSamples(kind: 'tail' | 'stationary' | 'tail over hiss'): Float32Array {
  let state = 42;
  let filtered = 0;
  return Float32Array.from({ length: sampleRate * 4 }, (_, i) => {
    const time = i / sampleRate;
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const white = state / 0x80000000 - 1;
    filtered = 0.45 * filtered + white;
    if (kind === 'stationary') return 0.015 * filtered;

    const hit = 0.5 * Math.sin(2 * Math.PI * 1800 * time) * Math.exp(-time * 180);
    const tail = 0.15 * Math.exp(-time * 1.4) * filtered;
    const floor = kind === 'tail over hiss' ? 0.015 * white : 0;
    return hit + tail + floor;
  });
}

test('a percussive hit with a long diffuse reverb tail keeps a clean noise score', (t) => {
  const result = scoreSamples(t, hissSamples('tail'));
  assert.ok(result.raw.zcr > 0.2, 'The tail should register frequent zero crossings');
  assert.ok(result.noise >= 0.95, `Expected a clean noise score, got ${result.noise}`);
});

test('stationary hiss earns a low noise score', (t) => {
  const result = scoreSamples(t, hissSamples('stationary'));
  assert.ok(result.noise < 0.1, `Expected a low noise score, got ${result.noise}`);
});

test('a reverb tail does not hide a persistent hiss floor', (t) => {
  const result = scoreSamples(t, hissSamples('tail over hiss'));
  assert.ok(result.noise < 0.1, `Expected a low noise score, got ${result.noise}`);
});
