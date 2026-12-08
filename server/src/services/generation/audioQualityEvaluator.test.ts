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
  fs.writeFileSync(file, encodeWav({
    channels: [samples], sampleRate, numChannels: 1, sourceFormat: 's16',
  }, 's16'));
  return evaluateAudioQuality(file);
}

test('flat spectral flux from silence is neutral for word continuity', t => {
  const result = scoreSamples(t, new Float32Array(sampleRate));
  assert.equal(result.wordCuts, 0.5);
  assert.equal(result.raw.severeCuts, 0);
  assert.equal(result.raw.moderateCuts, 0);
});

test('regular percussion keeps a usable word continuity score', t => {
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
  assert.ok(Math.abs(result.score - (0.4 * result.metallic + 0.4 * result.wordCuts + 0.2 * result.noise)) < 1e-12);
});
