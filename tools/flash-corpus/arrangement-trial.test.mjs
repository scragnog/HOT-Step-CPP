import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import {
  closedVocabulary, filterCaption, readCursor, runTrial, scoreSections, timedSections,
} from './arrangement-trial.mjs';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));

function makeCursor(lyrics, aligned) {
  const buffer = Buffer.alloc(aligned.length * 20);
  for (const [index, [word, start, end]] of aligned.entries()) {
    const from = [...lyrics.slice(0, lyrics.indexOf(word))].length;
    [start, end, 0.8, from, from + [...word].length].forEach((value, col) => {
      buffer.writeFloatLE(value, index * 20 + col * 4);
    });
  }
  return buffer;
}

function pcm(levels) {
  const secondBytes = 8000 * 2 * 4;
  const samples = Buffer.alloc(levels.length * secondBytes);
  for (const [index, value] of levels.entries()) {
    for (let offset = index * secondBytes; offset < (index + 1) * secondBytes; offset += 4) {
      samples.writeFloatLE(value, offset);
    }
  }
  return samples;
}

test('uses manifest codepoints and splits lyric gaps at section boundaries', () => {
  const lyrics = '[Intro]\r\n[Verse 1]\r\n🎵 Cœur\r\n[Guitar Solo]\r\n[Chorus - Full Band]\r\nSing\r\n[Outro]';
  const cursor = makeCursor(lyrics, [['Cœur', 6, 8], ['Sing', 15, 17]]);
  const words = readCursor(cursor, lyrics);
  assert.equal([...lyrics].slice(words[0].from, words[0].to).join(''), 'Cœur');
  const sections = timedSections(lyrics, words, 23, [5.75, 8.25, 15.25, 20]);
  assert.deepEqual(sections, [
    { section: 'Intro', start: 0, end: 5.75 },
    { section: 'Verse 1', start: 5.75, end: 8.25 },
    { section: 'Guitar Solo', start: 8.25, end: 15.25 },
    { section: 'Chorus', start: 15.25, end: 17 },
    { section: 'Outro', start: 17, end: 23 },
  ]);
  assert.throws(() => readCursor(cursor.subarray(1), lyrics), /five f32 columns/);
  assert.throws(() => readCursor(cursor, 'wrong lyrics'), /manifest lyric offsets/);
});

test('continuous sections span the mix without inventing short instrumental gaps', () => {
  const lyrics = '[Verse]\nSing\n[Chorus]\nAgain';
  const words = readCursor(makeCursor(lyrics, [['Sing', 1, 2], ['Again', 4, 6]]), lyrics);
  assert.deepEqual(timedSections(lyrics, words, 7), [
    { section: 'Verse', start: 0, end: 4 },
    { section: 'Chorus', start: 4, end: 7 },
  ]);
  assert.throws(() => timedSections('[Verse]\nSing', [], 7), /No aligned words/);
});

test('measures the mix against the song median and treats quiet stem bleed as absent', () => {
  const sections = [
    { section: 'Verse', start: 0, end: 3 },
    { section: 'Chorus', start: 3, end: 6 },
    { section: 'Outro', start: 6, end: 9 },
  ];
  const [verse, chorus, outro] = scoreSections(sections,
    pcm([0.03, 0.03, 0.03, 0.08, 0.16, 0.32, 0.1, 0.08, 0.04]),
    pcm([0, 0, 0, 0.05, 0.05, 0.05, 0.0011, 0.0011, 0.0011]));
  assert.ok(Math.abs(verse.relativeDb - 20 * Math.log10(0.03 / 0.08)) < 0.01);
  assert.equal(verse.vocalsPresent, false);
  assert.equal(chorus.vocalsPresent, true);
  assert.equal(chorus.build, true);
  assert.equal(chorus.biggestChorus, true);
  assert.equal(outro.fade, true);
  const [loud] = scoreSections([{ section: 'Chorus', start: 0, end: 1 }], pcm([0.5]), pcm([0.002]));
  assert.equal(loud.vocalsPresent, false);
});

test('counts parts across sections and rejects off-list or contradicted parts', () => {
  const vocabulary = closedVocabulary([
    { section: 'Verse', part: 'Full Band', count: 5 },
    { section: 'Chorus', part: 'Full Band', count: 3 },
    { section: 'Outro', part: 'Fade', count: 10 },
    { section: 'Verse', part: 'Stacked Harmonies', count: 8 },
    { section: 'Verse', part: 'Acoustic Bass', count: 7 },
  ]);
  assert.deepEqual(vocabulary, ['Fade', 'Full Band', 'Stacked Harmonies']);
  const facts = { vocalsPresent: false, fade: false };
  assert.deepEqual(filterCaption('full band, Stacked Harmonies, Fade, Air Horn', vocabulary, facts),
    { compliant: false, outsideVocabulary: 1, parts: ['Full Band'] });
  assert.deepEqual(filterCaption('Full Band, Stacked Harmonies', vocabulary, facts),
    { compliant: true, outsideVocabulary: 0, parts: ['Full Band'] });
  assert.deepEqual(filterCaption('NONE', vocabulary, facts),
    { compliant: true, outsideVocabulary: 0, parts: [] });
  assert.equal(filterCaption('', vocabulary, facts).compliant, false);
  assert.equal(filterCaption('Full Band, Full Band', vocabulary, facts).compliant, false);
});

test('runs one caption batch and writes a scoreable, anonymous sheet', t => {
  const listening = path.join(ROOT, '_experiments/_LISTENING');
  fs.mkdirSync(listening, { recursive: true });
  const fixture = fs.mkdtempSync(path.join(listening, '_arrangement-fixture-'));
  const study = '2000-01-01-flash-arrangement-notes-' + path.basename(fixture).split('-').at(-1).toLowerCase();
  const out = path.join(listening, study);
  t.after(() => {
    for (const folder of [fixture, out]) {
      assert.equal(path.dirname(path.resolve(folder)), listening);
      fs.rmSync(folder, { recursive: true, force: true });
    }
  });

  const base = path.join(fixture, 'yue2-latents');
  const stem = path.join(fixture, 'yue2-stems', 'private-title');
  fs.mkdirSync(base);
  fs.mkdirSync(stem, { recursive: true });
  const audio = path.join(fixture, 'private-title.wav');
  const vocals = path.join(stem, 'vocals.wav');
  const manifest = path.join(base, 'yue2_preprocess.json');
  const lyrics = '[Verse 1]\nCœur\n[Chorus]\nSing';
  fs.writeFileSync(manifest, JSON.stringify({ sources: [{
    name: path.basename(audio), source: audio, lyrics, cursor_words: 'cursor.f32',
  }] }));
  fs.writeFileSync(path.join(base, 'cursor.f32'), makeCursor(lyrics, [['Cœur', 0, 1], ['Sing', 2, 4]]));
  fs.writeFileSync(vocals, '');
  const manifestBefore = fs.readFileSync(manifest);

  const clips = [];
  let batchCount = 0;
  const run = (exe, args) => {
    if (exe === 'ffmpeg') {
      assert.equal(args[args.indexOf('-i') + 1] === vocals || args[args.indexOf('-i') + 1] === audio, true);
      if (args.at(-1) === 'pipe:1') {
        return args.includes(vocals) ? pcm([0, 0, 0.05, 0.05]) : pcm([0.08, 0.08, 0.2, 0.2]);
      }
      clips.push([Number(args[args.indexOf('-ss') + 1]), Number(args[args.indexOf('-t') + 1])]);
      fs.writeFileSync(args.at(-1), 'clip');
      return;
    }
    assert.equal(exe, 'fake-captioner');
    batchCount++;
    const list = fs.readFileSync(args[args.indexOf('--src-list') + 1], 'utf8').trim().split('\n');
    const prompt = fs.readFileSync(args[args.indexOf('--prompt-file') + 1], 'utf8');
    assert.match(prompt, /\bFull Band\b/);
    assert.equal(list.length, 2);
    for (const [index, item] of list.entries()) {
      const [clip, output, hint] = item.split('\t');
      assert.equal(fs.readFileSync(clip, 'utf8'), 'clip');
      assert.equal(hint, ['Section: Verse 1', 'Section: Chorus'][index]);
      fs.writeFileSync(output, index === 0 ? 'Full Band, Male Vocal' : 'Male Vocal, Air Horn');
    }
  };
  const result = runTrial({ study, models: fixture, captioner: 'fake-captioner', songs: [{
    manifest, name: path.basename(audio),
  }] }, run);
  assert.deepEqual(clips, [[0, 2], [2, 2]]);
  assert.equal(batchCount, 1);
  assert.equal(result.clips, 2);
  assert.equal(result.compliantClips, 1);
  assert.equal(result.outsideVocabulary, 1);
  assert.deepEqual(fs.readFileSync(manifest), manifestBefore);

  const json = file => JSON.parse(fs.readFileSync(path.join(out, file), 'utf8'));
  assert.deepEqual(json('study.json').tracks.map(track => track.parts), [['Full Band'], ['Male Vocal']]);
  assert.deepEqual(json('scores.json'), { scores: {} });
  assert.equal(json('captions/report.json').sections[0].vocalsPresent, false);
  const html = fs.readFileSync(path.join(out, 'index.html'), 'utf8');
  assert.match(html, /Present/);
  assert.match(html, /Absent/);
  assert.doesNotMatch(html, /private-title|Air Horn|Cœur/);
  assert.doesNotThrow(() => new vm.Script(html.split('<script>')[1].split('</script>')[0]));
});
