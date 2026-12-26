import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import type { TrainingSample } from './types.js';

// One root for the file: the training paths are read once, at the module's first import.
const root = fs.mkdtempSync(path.resolve('.test-flash-prepare-'));
test.after(() => fs.rmSync(root, { recursive: true, force: true }));
process.env.DATA_DIR = path.join(root, 'data');
process.env.TRAINING_DIR = path.join(root, 'training');

test('Flash prepare writes the base LM key spellings and whole plan numbers', async () => {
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

test('Flash prepare hands each song its ABC sidecar at the plan tempo, ending in a blank line', async () => {
  const { writeFlashDatasetJson } = await import('./flashPrepare.js');

  const sample: TrainingSample = {
    sampleId: 'scored', relPath: 'scored.flac', audioPath: path.join(root, 'scored.flac'),
    filename: 'scored.flac', sidecarPath: path.join(root, 'scored.txt'), sidecarExists: false,
    fileMissing: false, caption: 'Test caption', genre: '', bpm: 157.2, key: '',
    signature: '4/4', language: '', isInstrumental: true, lyrics: '', customTag: '',
    repeat: 1, promptOverride: null, excluded: false, labelStatus: 'unlabeled',
    error: null, hasAudioCodes: false, sources: {}, duration: 100, sizeBytes: 0,
    tagArtist: '', tagTitle: '', tagAlbum: '', labeledAt: '',
  };
  fs.writeFileSync(path.join(root, 'scored.abc'), 'X:1\nL:1/16\nQ:1/4=80\nK:C\n"C"C4|\n', 'utf8');
  fs.writeFileSync(path.join(root, 'no-bpm.abc'), 'X:1\nQ:1/4=80\nK:C\nC4|\n', 'utf8');
  const samples = [
    sample,
    { ...sample, sampleId: 'no-bpm', audioPath: path.join(root, 'no-bpm.flac'), bpm: null },
    { ...sample, sampleId: 'unscored', audioPath: path.join(root, 'unscored.flac') },
  ];
  const { file } = writeFlashDatasetJson('fixture-abc', samples);
  const { samples: rows } = JSON.parse(fs.readFileSync(file, 'utf8'));
  // 157 counts the same song as 80 at half the beat: the score keeps its own beat level.
  assert.equal(rows[0].abc, 'X:1\nL:1/16\nQ:1/4=79\nK:C\n"C"C4|\n\n');
  assert.equal(rows[1].abc, 'X:1\nQ:1/4=80\nK:C\nC4|\n\n');
  assert.equal('abc' in rows[2], false);
  assert.deepEqual(rows.map((r: any) => r.bpm), [79, 80, 157], 'a scored song plans the score tempo (157.2 measured, score at 80); one without a score keeps the measurement');
});

test('a score rewritten while the prepare runs leaves the corpus stale', async () => {
  const { writeFlashDatasetJson, writeFlashSource, flashPrepared, readFlashCorpus } = await import('./flashPrepare.js');
  const { flashCorpusDir } = await import('./flashTrain.js');
  const audio = path.join(root, 'racing.flac');
  fs.writeFileSync(audio, 'not audio');
  fs.writeFileSync(path.join(root, 'racing.abc'), 'X:1\nK:C\nC4|\n', 'utf8');
  const sample: TrainingSample = {
    sampleId: 'racing', relPath: 'racing.flac', audioPath: audio,
    filename: 'racing.flac', sidecarPath: path.join(root, 'racing.txt'), sidecarExists: false,
    fileMissing: false, caption: 'Test caption', genre: '', bpm: null, key: '',
    signature: '4/4', language: '', isInstrumental: true, lyrics: '', customTag: '',
    repeat: 1, promptOverride: null, excluded: false, labelStatus: 'unlabeled',
    error: null, hasAudioCodes: false, sources: {}, duration: 100, sizeBytes: 0,
    tagArtist: '', tagTitle: '', tagAlbum: '', labeledAt: '',
  };
  const list = writeFlashDatasetJson('fixture-race', [sample]);
  // The score changes after Prepare read it and before the run finishes.
  fs.writeFileSync(path.join(root, 'racing.abc'), 'X:1\nK:C\nG4|\n', 'utf8');
  fs.mkdirSync(flashCorpusDir('fixture-race'), { recursive: true });
  const manifest = path.join(flashCorpusDir('fixture-race'), 'manifest.jsonl');
  fs.writeFileSync(manifest, '{"id":"a01","n_tokens":100}\n');
  assert.equal(readFlashCorpus('fixture-race')?.hasAbc, false);
  fs.appendFileSync(manifest, JSON.stringify({ id: 'a02', n_tokens: 100, abc: 'X:1\nK:C\nC4|\n\n' }) + '\n');
  assert.equal(readFlashCorpus('fixture-race')?.hasAbc, true);
  assert.equal(readFlashCorpus('fixture-race')?.scoredSongs, 1);
  writeFlashSource('fixture-race', list.source);
  assert.equal(flashPrepared('fixture-race', [sample])?.stale, true);
  // And the score it was prepared with reads as current.
  fs.writeFileSync(path.join(root, 'racing.abc'), 'X:1\nK:C\nC4|\n', 'utf8');
  assert.equal(flashPrepared('fixture-race', [sample])?.stale, false);
  // Audio replaced while Prepare runs reads as stale too.
  const again = writeFlashDatasetJson('fixture-race', [sample]);
  fs.writeFileSync(audio, 'other audio, a different size');
  writeFlashSource('fixture-race', again.source);
  assert.equal(flashPrepared('fixture-race', [sample])?.stale, true);
});


test('scores transcribed beside the prepare are merged into the corpus, which then reads as current', async () => {
  const { writeFlashDatasetJson, writeFlashSource, flashPrepared, readFlashCorpus, mergeFlashCorpusScores, flashScore } = await import('./flashPrepare.js');
  const { flashCorpusDir } = await import('./flashTrain.js');
  const base: TrainingSample = {
    sampleId: '', relPath: '', audioPath: '',
    filename: '', sidecarPath: path.join(root, 'side.txt'), sidecarExists: false,
    fileMissing: false, caption: 'Test caption', genre: '', bpm: 120, key: '',
    signature: '4/4', language: '', isInstrumental: true, lyrics: '', customTag: '',
    repeat: 1, promptOverride: null, excluded: false, labelStatus: 'unlabeled',
    error: null, hasAudioCodes: false, sources: {}, duration: 100, sizeBytes: 0,
    tagArtist: '', tagTitle: '', tagAlbum: '', labeledAt: '',
  };
  const samples = ['side-a', 'side-b', 'side-c'].map(id => {
    const audioPath = path.join(root, `${id}.flac`);
    fs.writeFileSync(audioPath, `audio ${id}`);
    return { ...base, sampleId: id, relPath: `${id}.flac`, audioPath, filename: `${id}.flac` };
  });
  fs.writeFileSync(path.join(root, 'side-a.abc'), 'X:1\nK:C\nC4|\n', 'utf8');
  const list = writeFlashDatasetJson('fixture-side', samples);
  // flash-prepare wrote its manifest from that list: only a has a score.
  fs.mkdirSync(flashCorpusDir('fixture-side'), { recursive: true });
  const manifest = path.join(flashCorpusDir('fixture-side'), 'manifest.jsonl');
  fs.writeFileSync(manifest, samples.map((s, i) => JSON.stringify({
    id: `a0${i + 1}`, n_tokens: 100, ...(i === 0 ? { abc: flashScore(s) } : {}), audio: s.audioPath.toUpperCase(),
  }) + '\n').join(''));
  // The lead-sheet pass finished afterwards: b got a score, c's transcription failed.
  fs.writeFileSync(path.join(root, 'side-b.abc'), 'X:1\nK:G\nG4|\n', 'utf8');
  assert.equal(mergeFlashCorpusScores('fixture-side', samples, list.source), 1);
  const rows = fs.readFileSync(manifest, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  assert.equal(rows[0].abc, flashScore(samples[0]));
  assert.equal(rows[1].abc, flashScore(samples[1]));
  assert.equal(rows[1].id, 'a02');
  assert.equal(rows[2].abc, undefined);
  writeFlashSource('fixture-side', list.source);
  assert.equal(readFlashCorpus('fixture-side')?.scoredSongs, 2);
  assert.equal(flashPrepared('fixture-side', samples)?.stale, false);
  // A second merge has nothing to add.
  assert.equal(mergeFlashCorpusScores('fixture-side', samples, list.source), 0);
});

test('a merged score sets the plan tempo that a song with its score already written gets', async () => {
  const { writeFlashDatasetJson, mergeFlashCorpusScores } = await import('./flashPrepare.js');
  const { flashCorpusDir } = await import('./flashTrain.js');
  const samples = ['model', 'fields', 'no-bpm', 'no-tempo'].map(id => {
    const audioPath = path.join(root, `tempo-${id}.flac`);
    fs.writeFileSync(audioPath, 'audio');
    return { sampleId: id, relPath: '', audioPath, filename: '', sidecarPath: '', sidecarExists: false,
      fileMissing: false, caption: 'Test caption', genre: '', bpm: id === 'no-bpm' ? null : 162.3, key: '',
      signature: '4/4', language: '', isInstrumental: true, lyrics: '', customTag: '',
      repeat: 1, promptOverride: null, excluded: false, labelStatus: 'unlabeled',
      error: null, hasAudioCodes: false, sources: {}, duration: 100, sizeBytes: 0,
      tagArtist: '', tagTitle: '', tagAlbum: '', labeledAt: '' } satisfies TrainingSample;
  });
  const { source } = writeFlashDatasetJson('fixture-tempo', samples);
  const plan = (bpm: string) => `<think>\n${bpm}caption: Fast, at 162\n  bpm: a wrapped line\nduration: 100\n</think>`;
  const file = path.join(flashCorpusDir('fixture-tempo'), 'manifest.jsonl');
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, [
    { plan_bpm: '162', plan_text: plan('bpm: 162\n') }, { plan_bpm: '162' }, { plan_bpm: '', plan_text: plan('') },
    { plan_bpm: '162', plan_text: plan('bpm: 162\n') },
  ].map((row, i) => JSON.stringify({ id: `a0${i + 1}`, n_tokens: 100, audio: samples[i].audioPath, ...row }) + '\n').join(''));
  for (const s of samples) {
    fs.writeFileSync(s.audioPath.replace('.flac', '.abc'), `X:1\n${s.sampleId === 'no-tempo' ? '' : 'Q:1/4=80\n'}K:C\nC4|\n`);
  }
  assert.equal(mergeFlashCorpusScores('fixture-tempo', samples, source), 4);
  const rows = fs.readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  // The same songs prepared after their scores were written.
  const after = JSON.parse(fs.readFileSync(writeFlashDatasetJson('fixture-tempo', samples).file, 'utf8')).samples as Array<{ bpm: number; abc: string }>;
  assert.deepEqual(rows.map(row => row.plan_bpm), after.map(row => String(row.bpm)));
  assert.deepEqual(rows.map(row => row.plan_bpm), ['81', '81', '80', '162']);
  assert.deepEqual(rows.map(row => row.abc), after.map(row => row.abc));
  assert.deepEqual(rows.map(row => row.plan_text), [plan('bpm: 81\n'), undefined, plan('bpm: 80\n'), plan('bpm: 162\n')]);
});

test('sheet manifest selects only usable tracks without sidecars and distinguishes duplicate names', async () => {
  const { writeFlashSheetManifest, writeFlashDatasetJson, saveFlashSheetSidecars } = await import('./flashPrepare.js');
  const { seedAbcManifestFromSidecars } = await import('./yue2Sheet.js');
  const base = { caption: 'music', genre: '', excluded: false, fileMissing: false, bpm: null,
    lyrics: '', isInstrumental: true, key: '', signature: '', duration: 1, language: '' } as TrainingSample;
  const dirs = ['first', 'second', 'third'].map(d => path.join(root, d));
  dirs.forEach(d => fs.mkdirSync(d, { recursive: true }));
  const samples = dirs.map((d, i) => ({ ...base, sampleId: String(i), audioPath: path.join(d, 'song.wav') }));
  const original = 'X:1\nK:C\nC4|\n';
  fs.writeFileSync(path.join(dirs[0], 'song.abc'), original);
  const { file, count } = writeFlashSheetManifest(path.join(root, 'sheets'), samples);
  assert.equal(count, 2);
  const manifest = JSON.parse(fs.readFileSync(file, 'utf8'));
  assert.notEqual(manifest.sources[0].latents, manifest.sources[1].latents);
  assert.equal(seedAbcManifestFromSidecars(file), 0);
  manifest.sources[0].abc = 'X:1\nK:C\nC4|';
  manifest.sources[1].abc = 'X:1\nK:C\nD4|';
  fs.writeFileSync(file, JSON.stringify(manifest));
  fs.writeFileSync(path.join(dirs[1], 'song.abc'), original); // another writer wins during transcription
  assert.equal(saveFlashSheetSidecars(file), 1);
  assert.equal(fs.readFileSync(path.join(dirs[1], 'song.abc'), 'utf8'), original);
  assert.equal(fs.readFileSync(path.join(dirs[0], 'song.abc'), 'utf8'), original);
  const rows = JSON.parse(fs.readFileSync(writeFlashDatasetJson('sheet-test', samples).file, 'utf8')).samples;
  assert.equal(rows.filter((row: { abc?: string }) => row.abc).length, 3);
});

test('Flash prepares and fingerprints the dataset trigger independently of the captions', async () => {
  const { writeFlashDatasetJson, writeFlashSource, flashPrepared, readFlashCorpusTrigger } = await import('./flashPrepare.js');
  const { flashCorpusDir } = await import('./flashTrain.js');
  const slug = 'fixture-trigger';
  const audioPath = path.join(root, 'trigger.wav');
  fs.writeFileSync(audioPath, 'fixture audio');
  const sample = {
    audioPath, sampleId: 'track', caption: 'Piano and drums', genre: '', lyrics: '',
    bpm: null, key: '', signature: '', duration: 5, language: '', isInstrumental: true,
  } as TrainingSample;
  const corpus = flashCorpusDir(slug);
  fs.mkdirSync(corpus, { recursive: true });
  fs.writeFileSync(path.join(corpus, 'manifest.jsonl'), '{"id":"track","n_tokens":125}\n');
  const trigger = 'fixture sound';
  const legacy = writeFlashDatasetJson(slug, [sample]);
  writeFlashSource(slug, legacy.source);
  assert.equal(readFlashCorpusTrigger(slug), '');
  assert.equal(flashPrepared(slug, [sample], trigger)?.stale, true);
  const tagged = writeFlashDatasetJson(slug, [sample], trigger);
  const input = JSON.parse(fs.readFileSync(tagged.file, 'utf8'));
  assert.equal(input.trigger, trigger);
  assert.equal(input.samples[0].caption, 'fixture sound, Piano and drums');
  writeFlashSource(slug, tagged.source, trigger);
  assert.equal(readFlashCorpusTrigger(slug), trigger);
  assert.equal(flashPrepared(slug, [sample], trigger)?.stale, false);
  assert.equal(flashPrepared(slug, [sample], 'new trigger')?.stale, true);
  assert.equal(flashPrepared(slug, [sample], '')?.stale, true);
});
