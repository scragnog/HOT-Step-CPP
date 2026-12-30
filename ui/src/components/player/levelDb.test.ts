import assert from 'node:assert/strict';
import test from 'node:test';
import { createStereoAnalysers, levelDb, LevelDisplay, LEVEL_FLOOR_DB } from './levelDb';

test('display updates every 200 ms, holds peaks for one second and averages RMS power', () => {
  const display = new LevelDisplay();
  assert.equal(display.add(0, { peakDb: 0, rmsDb: 0 }), undefined);
  assert.equal(display.add(100, { peakDb: -20, rmsDb: LEVEL_FLOOR_DB }), undefined);
  const first = display.add(200, { peakDb: -20, rmsDb: LEVEL_FLOOR_DB })!;
  assert.equal(first.peakDb, 0);
  assert.ok(Math.abs(first.rmsDb - 10 * Math.log10(1 / 3)) < 1e-9);
  assert.equal(display.add(800, { peakDb: -20, rmsDb: -20 })!.peakDb, 0);
  assert.equal(display.add(1000, { peakDb: -20, rmsDb: -20 })!.peakDb, -20);
});

test('reset on pause clears the held peak and accumulated RMS', () => {
  const display = new LevelDisplay();
  display.add(0, { peakDb: 0, rmsDb: 0 });
  display.reset();
  assert.equal(display.add(100, { peakDb: -20, rmsDb: -20 }), undefined);
  const resumed = display.add(300, { peakDb: -20, rmsDb: -20 })!;
  assert.equal(resumed.peakDb, -20);
  assert.ok(Math.abs(resumed.rmsDb + 20) < 1e-9);
});

test('peak and RMS measure samples without cancellation', () => {
  const left = Float32Array.from([1, 0, -1, 0]);
  const right = Float32Array.from(left, n => -n);
  for (const channel of [left, right]) {
    const result = levelDb(channel);
    assert.equal(result.peakDb, 0);
    assert.ok(Math.abs(result.rmsDb + 3.0103) < 0.001);
  }
  assert.deepEqual(levelDb(new Float32Array()), { peakDb: LEVEL_FLOOR_DB, rmsDb: LEVEL_FLOOR_DB });
});

test('the tap upmixes mono and splits stereo before analysis', () => {
  const connections: Array<[string, string, number | undefined]> = [];
  const node = (name: string) => ({ name, connect(to: { name: string }, output?: number) { connections.push([name, to.name, output]); }, disconnect() {} });
  const stereo = node('stereo');
  const splitter = node('splitter');
  let n = 0;
  const context = { createGain: () => stereo, createChannelSplitter: () => splitter, createAnalyser: () => node(++n === 1 ? 'left' : 'right') };
  const tap = Object.assign(node('tap'), { context });
  const graph = createStereoAnalysers(tap as unknown as AudioNode);
  assert.equal((stereo as unknown as GainNode).channelCount, 2);
  assert.equal((stereo as unknown as GainNode).channelCountMode, 'explicit');
  assert.equal((stereo as unknown as GainNode).channelInterpretation, 'speakers');
  assert.deepEqual(connections, [['tap', 'stereo', undefined], ['stereo', 'splitter', undefined], ['splitter', 'left', 0], ['splitter', 'right', 1]]);
  graph.disconnect();
});
