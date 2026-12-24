import assert from 'node:assert/strict';
import test from 'node:test';
import { flashGuardSeed, guardFlashScore } from '../backends/flash/copyGuard.js';
import { guardedFlashFollowSongs } from './flashFollowCheck.js';

// A timed silent score fails the vocal check; an unreadable score passes it.
const silent = 'X:1\nM:4/4\nL:1/8\nQ:1/4=120\nV: Vocal\nK:C\nV: Vocal\nZ30|\n';
const pass = 'not a score';
const starts = [100, 101];

for (const passing of [1, 2, 7, 11]) {
  test(`batched follow picks and logs match sequential guard, pass ${passing}`, async () => {
    const source = (seed: number) => {
      for (const start of starts) for (let k = 0; k < 10; k++) {
        if (flashGuardSeed(start, k) === seed) return { abc: k + 1 === passing ? pass : silent, language: String(seed) };
      }
      throw new Error('unexpected seed');
    };
    const expectedLogs: string[] = [], actualLogs: string[] = [];
    const expected = [];
    for (const start of starts) {
      const pick = await guardFlashScore({ seed: start, lyrics: 'words', training: null, retries: 9,
        write: async seed => source(seed).abc, log: (level, text) => expectedLogs.push(`${level}:${text}`) });
      expected.push({ seed: pick.seed, ...source(pick.seed) });
    }
    const calls: number[][] = [];
    const actual = await guardedFlashFollowSongs(starts, 'words', null, async seeds => {
      calls.push(seeds); return seeds.map(source);
    }, (level, text) => actualLogs.push(`${level === 'info' ? 'INFO' : 'WARNING'}:${text}`));
    assert.deepEqual(actual, expected);
    assert.deepEqual(actualLogs, expectedLogs);
    assert.deepEqual(calls[0], starts);
    assert.ok(calls.every(call => call.length <= 4));
  });
}

test('guard off writes each first score once and retains their language', async () => {
  const calls: number[][] = [];
  const songs = await guardedFlashFollowSongs(starts, '', null, async seeds => {
    calls.push(seeds); return seeds.map(seed => ({ abc: pass, language: String(seed) }));
  }, () => {});
  assert.deepEqual(calls, [starts]);
  assert.deepEqual(songs, starts.map(seed => ({ seed, abc: pass, language: String(seed) })));
});

test('an unused failed speculative case is ignored, a consumed one fails', async () => {
  const writer = async (seeds: number[]) => seeds.map(seed => {
    if (seed === starts[0]) return { abc: silent };
    if (seed === flashGuardSeed(starts[0], 1)) return { abc: pass };
    return undefined;
  });
  await assert.rejects(guardedFlashFollowSongs(starts, 'words', null, writer, () => {}), /could not write a score/);
  const songs = await guardedFlashFollowSongs([starts[0]], 'words', null, writer, () => {});
  assert.equal(songs[0].seed, flashGuardSeed(starts[0], 1));
});
