import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  loopedSourcePosition,
  stopVoiceIn,
  stopVoicesIn,
  voiceLoopPlan,
  wrapPosition,
  type Voice,
} from './voiceGraph';

test('every take shares one loop cycle, padded with silence', () => {
  // A take shorter than the loop end is padded so it goes quiet instead of
  // running its own shorter cycle.
  assert.deepEqual(voiceLoopPlan({ start: 2, end: 10 }, 6), {
    loopStart: 2,
    loopEnd: 10,
    padTo: 10,
  });
  // A take longer than the loop keeps its own length.
  assert.deepEqual(voiceLoopPlan({ start: 0, end: 4 }, 6), {
    loopStart: 0,
    loopEnd: 4,
    padTo: 6,
  });
});

test('loopedSourcePosition wraps inside the region and leaves the tail alone', () => {
  // Before the region starts it is just the offset, not a wrap.
  assert.equal(loopedSourcePosition(0, 3, 4, 8), 3);
  // Past the loop end: 4 + (9 - 4) % 4 = 5.
  assert.equal(loopedSourcePosition(0, 9, 4, 8), 5);
  // An empty region is not a loop.
  assert.equal(loopedSourcePosition(1, 9, 8, 4), 10);
});

test('wrapPosition pins to the loop and is identity without one', () => {
  assert.equal(wrapPosition(12, null), 12);
  assert.equal(wrapPosition(12, { start: 4, end: 8 }), 4);
  assert.equal(wrapPosition(9, { start: 4, end: 8 }), 5);
  assert.equal(wrapPosition(3, { start: 4, end: 8 }), 3);
});

test('stopVoiceIn stops and forgets a voice, and tolerates the already-stopped', () => {
  const calls: string[] = [];
  const voice: Voice = {
    src: {
      onended: () => undefined,
      stop: () => {
        calls.push('stop');
      },
      disconnect: () => {
        calls.push('disconnect');
      },
    },
  };
  const voices = new Map<string, Voice>([['a', voice]]);
  stopVoiceIn(voices, 'a');
  assert.equal(voices.size, 0);
  assert.deepEqual(calls, ['stop', 'disconnect']);

  // A source that already stopped (the browser throws) is still forgotten.
  const throwing: Voice = {
    src: {
      onended: null,
      stop: () => {
        throw new Error('already stopped');
      },
      disconnect: () => undefined,
    },
  };
  const map = new Map<string, Voice>([['b', throwing]]);
  stopVoiceIn(map, 'b');
  assert.equal(map.size, 0);
  stopVoicesIn(map);
  assert.equal(map.size, 0);
});
