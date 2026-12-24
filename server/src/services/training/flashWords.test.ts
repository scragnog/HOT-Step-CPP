import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test, { after } from 'node:test';
import { flashFollowResult, flashFollowStops } from './flashFollow.js';

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'flash-words-'));
process.env.WHISPER_MODELS_DIR = dir;
const { checkFlashWords, countFlashWords } = await import('./flashWords.js');
after(() => fs.rmSync(dir, { recursive: true, force: true }));

test('count lyric words in order, ignoring tags, asides and extras, with diagonal ties first', () => {
  assert.deepEqual(countFlashWords("[Verse 1]\nDON’T (echo) déjà vu! [Outro]", "ah don't déjà vu"), { right: 3, total: 3 });
  assert.deepEqual(countFlashWords('one two three four', 'one five four'), { right: 2, total: 4 });
  assert.deepEqual(countFlashWords('one two', 'two one'), { right: 0, total: 2 });
  assert.deepEqual(countFlashWords('one one two two', 'one two'), { right: 2, total: 4 });
  assert.equal(countFlashWords('one two three', 'three'), 'unclear');
  assert.equal(countFlashWords('one', ''), 'unclear');
});

test('instrumentals, unsupported languages and missing models skip Whisper, and cancellation still works', async () => {
  const controller = new AbortController();
  const check = (lyrics: string, language = 'en') => checkFlashWords('unused', dir, lyrics, language, controller.signal);
  assert.equal(await check('[Instrumental]\n[Solo] (piano)'), 'instrumental');
  assert.equal(await check('one', 'xx'), 'language');
  assert.equal(await check('one'), 'no-model');
  fs.writeFileSync(path.join(dir, 'ggml-base.en.bin'), '');
  assert.equal(await check('un', 'fr'), 'language');
  controller.abort();
  await assert.rejects(check('one'), { name: 'AbortError' });
});

test('word counts never change a stop and older readings need no words', () => {
  const good = { seed: 1, vocal: 0.95, instruments: 0.9, late: null };
  const bad = { ...good, vocal: 0.2 };
  const result = flashFollowResult({ songs: [], readings: {
    0: [good], 10: [{ ...good, words: { right: 0, total: 50 } }], 20: [{ ...good, words: 'failed' }],
    30: [{ ...bad, words: { right: 50, total: 50 } }], 40: [bad],
  } }, [10, 20, 30, 40])!;
  assert.equal(result.base[0].words, undefined);
  assert.equal(result.steps[3].songs[0].words, undefined);
  assert.equal(flashFollowStops(result, [10, 20]), false);
  assert.equal(flashFollowStops(result, [30, 40]), true);
});
