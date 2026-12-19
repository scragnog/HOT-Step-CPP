import assert from 'node:assert/strict';
import test from 'node:test';
import { scoreBarClock, scoreSecondsAtWhole, scoreVocalNoteOnsets, scoreVocalNoteTimes } from './scoreClock.js';

const close = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 0.005, `${actual} != ${expected}`);
const head = (q = 'Q:1/4=96') => ['X:1', 'M:4/4', 'L:1/4', q, 'K:C', 'V:Vocal'];

test('inline [Q:] changes move the bar grid from that point (GH #420 snippet)', () => {
  const abc = ['X:1', 'M:4/4', 'L:1/8', 'Q:1/4=96', 'K:Gmin', 'V:Vocal',
    '"Gm" G2 G2 B3 G | "D7" A B A G ^F2 D2 |',
    '[Q:1/4=76]',
    '"Gm" G,D GD BD GD | "D7" A,D ^FD AD FD |',
    '[Q:1/4=116]',
    '"Gm" G2 B2 d2 g2 | "D7" ^f2 d2 A2 ^F2 | "Gm" G8 |]'].join('\n');
  const bars = scoreBarClock(abc, true);
  assert.equal(bars.length, 7);
  [0, 5, 11.32].forEach((start, i) => close(bars[[0, 2, 4][i]].start, start));
  close(bars[6].end, 17.52);
  assert.deepEqual(bars.map(bar => bar.bpm), [96, 96, 76, 76, 116, 116, 116]);
  scoreVocalNoteOnsets(abc, bars).forEach((onset, i) => close(onset!, bars[i].start));
});

test('a mid-bar [Q:] changes tempo inside the bar without adding a bar', () => {
  const abc = [...head(), 'C D [Q:1/4=76] E F|G4|'].join('\n');
  const bars = scoreBarClock(abc, true);
  assert.equal(bars.length, 2);
  close(bars[0].end, 1.25 + 120 / 76);
  close(bars[1].end, 1.25 + 360 / 76);
  close(scoreSecondsAtWhole(bars, 0.5), 1.25);
  close(scoreSecondsAtWhole(bars, 0.75), 1.25 + 60 / 76);
  close(scoreVocalNoteOnsets(abc, bars)[1]!, bars[1].start);
});

test('pickups keep their meter-sized grid bar and ties count toward the change position', () => {
  const abc = [...head('Q:1/4=60'), 'G | C2- C [Q:1/4=120] C | D4 |'].join('\n');
  const bars = scoreBarClock(abc, true);
  assert.deepEqual(bars.map(bar => [bar.start, bar.end]), [[0, 4], [4, 7.5], [7.5, 9.5]]);
});

test('every sounding Vocal note is an onset, with rests and chords counted once', () => {
  const abc = [...head('Q:1/4=60'), 'C2 D2 | z2 E2 | G2 [CE]2 | z4 |'].join('\n');
  const times = scoreVocalNoteTimes(abc);
  assert.equal(times.length, 5);
  [0, 2, 6, 8, 10].forEach((expected, i) => close(times[i], expected));
});

test('scores without inline tempo keep the single-tempo clock, Q: lines apply per bar', () => {
  const bars = scoreBarClock([...head('Q:3/8=80'), 'C4|D4|', 'Q:1/4=60', 'E4|'].join('\n'));
  assert.deepEqual(bars.map(bar => bar.end), [2, 4, 8]);
  assert.ok(bars.every(bar => !bar.changes.length));
});

test('Ins-voice and text-only tempo markings leave the Vocal clock alone', () => {
  const abc = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=60', 'K:C', 'V:Vocal', 'C4|[Q:"rit."] D4|', 'V:Ins', 'C4|[Q:1/4=120] D4|'].join('\n');
  assert.deepEqual(scoreBarClock(abc, true).map(bar => bar.end), [4, 8]);
  assert.throws(() => scoreBarClock([...head(), 'C4|[Q:1/4 3/8=60] D4|'].join('\n'), true), /Unsupported score Q: tempo/);
});

test('the Vocal voice is found even when Ins is declared first, and tie continuations are not attacks', () => {
  const abc = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=60', 'K:C', 'V:Ins', 'E2 F2|', 'V:Vocal', 'C2-C2|D4|'].join('\n');
  const times = scoreVocalNoteTimes(abc);
  assert.equal(times.length, 2);
  [0, 4].forEach((expected, i) => close(times[i], expected));
});

test('a named Vocal voice is matched by its full declaration', () => {
  const abc = ['X:1', 'M:4/4', 'L:1/4', 'Q:1/4=60', 'K:C', 'V:1 name="Ins"', 'E2 F2|', 'V:2 name="Vocal"', 'z1 C3|'].join('\n');
  const times = scoreVocalNoteTimes(abc);
  assert.equal(times.length, 1);
  close(times[0], 1);
});
