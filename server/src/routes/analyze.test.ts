import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { promises as fs } from 'node:fs';
import type { Request, Response } from 'express';
import { gpuLaneDepth, gpuLaneOwner, holdGpuLane } from '../services/generation/gpuLane.js';
import router, { createAnalyzeHandler } from './analyze.js';

const route = (path: string) =>
  router.stack.find((layer) => layer.route?.path === path)!.route!.stack[0].handle;

async function request(
  body: unknown,
  handler = route('/'),
  params = {},
  onJson?: (value: unknown) => void,
) {
  let status = 200;
  let result: unknown;
  const res = Object.assign(new EventEmitter(), {
    status(n: number) {
      status = n;
      return res;
    },
    json(value: unknown) {
      result = value;
      onJson?.(value);
    },
    set() {
      return res;
    },
  });
  await handler({ body, params } as Request, res as unknown as Response, () => {});
  return { status, result };
}

test('missing Essentia returns a plain unavailable message before reading audio', async (t) => {
  const access = t.mock.method(fs, 'access', async () => {
    throw new Error('ENOENT');
  });
  assert.deepEqual(await request({ audioUrl: '/audio/track.wav' }), {
    status: 503,
    result: { error: 'Essentia is not installed. No metadata was saved.' },
  });
  assert.equal(access.mock.callCount(), 1);
});

test('rejects invalid backend and device choices', async () => {
  for (const choices of [{ bpmBackend: 'sheetsage2' }, { device: 'cuda' }]) {
    const response = await request({ audioUrl: '/audio/track.wav', ...choices });
    assert.equal(response.status, 400);
  }
});

const essentia = async () => ({
  bpm: 97,
  key: 'F',
  scale: 'major',
  loudness: null,
  danceability: null,
});

test('an unavailable beat_this falls back to Essentia without replacing the SheetSage2 key', async (t) => {
  t.mock.method(fs, 'access', async () => {});
  const analyze = t.mock.fn(essentia);
  const handler = createAnalyzeHandler({
    beat: async () => null,
    sheetKey: async () => 'Eb Minor',
    essentia: analyze,
  });
  assert.deepEqual(
    await request(
      { audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' },
      handler,
    ),
    {
      status: 200,
      result: {
        bpm: 97,
        key: 'Eb',
        scale: 'minor',
        bpmBackend: 'essentia',
        keyBackend: 'sheetsage2',
      },
    },
  );
  assert.equal(analyze.mock.callCount(), 1);
});

test('an unavailable SheetSage2 falls back to Essentia without replacing beat_this BPM', async (t) => {
  t.mock.method(fs, 'access', async () => {});
  const handler = createAnalyzeHandler({
    beat: async () => 123.4,
    sheetKey: async () => '',
    essentia,
  });
  assert.deepEqual(
    await request(
      { audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' },
      handler,
    ),
    {
      status: 200,
      result: {
        bpm: 123,
        key: 'F',
        scale: 'major',
        bpmBackend: 'beat-this',
        keyBackend: 'essentia',
      },
    },
  );
});

test('successful model estimates do not require the Essentia executable', async (t) => {
  const access = t.mock.method(fs, 'access', async () => {});
  const analyze = t.mock.fn(essentia);
  const handler = createAnalyzeHandler({
    beat: async () => 112,
    sheetKey: async () => 'G Major',
    essentia: analyze,
  });
  assert.deepEqual(
    await request(
      { audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' },
      handler,
    ),
    {
      status: 200,
      result: {
        bpm: 112,
        key: 'G',
        scale: 'major',
        bpmBackend: 'beat-this',
        keyBackend: 'sheetsage2',
      },
    },
  );
  assert.equal(access.mock.callCount(), 1, 'only the audio path was read');
  assert.equal(analyze.mock.callCount(), 0);
});
for (const { device, busy, expected } of [
  { device: 'auto', busy: false, expected: 'gpu' },
  { device: 'auto', busy: true, expected: 'cpu' },
  { device: 'cpu', busy: false, expected: 'cpu' },
  { device: 'cpu', busy: true, expected: 'cpu' },
]) {
  test(`${device} runs both detectors on ${expected} with a ${busy ? 'busy' : 'free'} GPU lane`, async (t) => {
    t.mock.method(fs, 'access', async () => {});
    const unlock = busy ? await holdGpuLane('generation') : undefined;
    try {
      const originalOwner = gpuLaneOwner();
      const checkDevice = (target: string) => {
        assert.equal(target, expected);
        assert.equal(gpuLaneDepth(), 0);
        if (target === 'cpu') assert.equal(gpuLaneOwner(), originalOwner);
        else assert.equal(gpuLaneOwner()?.label, 'measure:metadata');
      };
      const handler = createAnalyzeHandler(
        {
          beat: async (_path, _signal, target) => {
            checkDevice(target);
            return 112;
          },
          sheetKey: async (_path, _signal, target) => {
            checkDevice(target);
            return 'G Major';
          },
          essentia,
        },
        50,
      );
      assert.deepEqual(
        await request(
          {
            audioUrl: '/audio/track.wav',
            bpmBackend: 'beat-this',
            keyBackend: 'sheetsage2',
            device,
          },
          handler,
        ),
        {
          status: 200,
          result: {
            bpm: 112,
            key: 'G',
            scale: 'major',
            bpmBackend: 'beat-this',
            keyBackend: 'sheetsage2',
          },
        },
      );
    } finally {
      unlock?.();
    }
  });
}

test('a GPU queue timeout removes the waiter and falls back to Essentia before the lane opens', async (t) => {
  t.mock.method(fs, 'access', async () => {});
  const unlock = await holdGpuLane('generation');
  try {
    const beat = t.mock.fn(async () => 112);
    const sheetKey = t.mock.fn(async () => 'G Major');
    const cpu = t.mock.fn(essentia);
    const handler = createAnalyzeHandler({ beat, sheetKey, essentia: cpu }, 5);
    assert.deepEqual(
      await request(
        { audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' },
        handler,
      ),
      {
        status: 200,
        result: {
          bpm: 97,
          key: 'F',
          scale: 'major',
          bpmBackend: 'essentia',
          keyBackend: 'essentia',
        },
      },
    );
    assert.equal(cpu.mock.callCount(), 1);
    assert.equal(beat.mock.callCount(), 0);
    assert.equal(sheetKey.mock.callCount(), 0);
    assert.equal(gpuLaneDepth(), 0);
  } finally {
    unlock();
  }
});

test('background measurement reports its GPU position and returns the fallback after submission', async (t) => {
  t.mock.method(fs, 'access', async () => {});
  const unlock = await holdGpuLane('generation');
  try {
    let accepted: unknown;
    const handler = createAnalyzeHandler(
      { beat: async () => 112, sheetKey: async () => 'G Major', essentia },
      50,
      true,
    );
    const submit = request(
      {
        audioUrl: '/audio/track.wav',
        bpmBackend: 'beat-this',
        keyBackend: 'sheetsage2',
        device: 'gpu',
      },
      handler,
      {},
      (value) => {
        accepted = value;
      },
    );
    assert.ok(accepted);
    const { id } = accepted as { id: string };
    await setImmediate();
    const poll = () => request(undefined, route('/jobs/:id'), { id });
    assert.deepEqual(await poll(), { status: 200, result: { status: 'queued', ahead: 1 } });
    assert.deepEqual(await submit, { status: 202, result: { id } });
    assert.deepEqual(await poll(), {
      status: 200,
      result: {
        status: 'done',
        result: {
          bpm: 97,
          key: 'F',
          scale: 'major',
          bpmBackend: 'essentia',
          keyBackend: 'essentia',
        },
      },
    });
  } finally {
    unlock();
  }
});
