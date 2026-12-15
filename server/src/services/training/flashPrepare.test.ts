import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import type { TrainingSample } from './types.js';

test('Flash prepare writes the base LM key spellings and whole plan numbers', async t => {
  const root = fs.mkdtempSync(path.resolve('.test-flash-prepare-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  process.env.DATA_DIR = path.join(root, 'data');
  process.env.TRAINING_DIR = path.join(root, 'training');
  const { writeFlashDatasetJson } = await import('./flashPrepare.js');

  const keys = [
    ['C', 'C'], ['C#', 'C#'], ['D', 'D'], ['E♭', 'E♭'], ['E', 'E'], ['F', 'F'],
    ['F#', 'F#'], ['G', 'G'], ['A', 'A'], ['B♭', 'B♭'], ['B', 'B'],
    ['B#', 'C'], ['Db', 'C#'], ['D♭', 'C#'], ['D#', 'E♭'], ['Eb', 'E♭'],
    ['Fb', 'E'], ['E♯', 'F'], ['Gb', 'F#'], ['F♯', 'F#'], ['A#', 'B♭'],
    ['Bb', 'B♭'], ['Cb', 'B'],
  ].flatMap(([input, expected]) => ['major', 'minor'].map(mode => [`${input} ${mode}`, `${expected} ${mode}`]));
  keys.push(
    ['Ab major', 'A♭ major'], ['A♭ minor', 'G# minor'],
    ['G# major', 'A♭ major'], ['G# minor', 'G# minor'],
    ['A♭ major', 'A♭ major'], ['Ab minor', 'G# minor'],
    [' g♯ MAJOR ', 'A♭ major'], ['C', ''], ['', ''],
  );

  const sample: TrainingSample = {
    sampleId: 'fixture', relPath: 'fixture.wav', audioPath: path.join(root, 'fixture.wav'),
    filename: 'fixture.wav', sidecarPath: path.join(root, 'fixture.txt'), sidecarExists: false,
    fileMissing: false, caption: 'Test caption', genre: '', bpm: 117.19, key: '',
    signature: '4/4', language: '', isInstrumental: true, lyrics: '', customTag: '',
    repeat: 1, promptOverride: null, excluded: false, labelStatus: 'unlabeled',
    error: null, hasAudioCodes: false, sources: {}, duration: 213.6, sizeBytes: 0,
    tagArtist: '', tagTitle: '', tagAlbum: '', labeledAt: '',
  };
  const samples = keys.map(([key], i) => ({ ...sample, key, sampleId: String(i) }));
  samples.push({ ...sample, sampleId: 'missing-bpm', bpm: null, duration: 0, language: 'fr' });

  const { file } = writeFlashDatasetJson('fixture', samples);
  const { samples: rows } = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.equal(rows.length, samples.length);
  for (const [i, [input, expected]] of keys.entries()) {
    assert.equal(rows[i].keyscale, expected, input);
    assert.equal(rows[i].bpm, 117);
    assert.equal(rows[i].duration, 214);
    assert.equal(rows[i].language, '');
  }
  assert.equal(rows.at(-1).bpm, null);
  assert.equal(rows.at(-1).duration, 0);
  assert.equal(rows.at(-1).language, 'fr');
});
