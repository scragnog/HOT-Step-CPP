import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { promises as fs } from 'node:fs';
import type { Request, Response } from 'express';
import router, { createAnalyzeHandler } from './analyze.js';

async function request(body: unknown, handler = router.stack.find(layer => layer.route?.path === '/')!.route!.stack[0].handle) {
  let status = 200;
  let result: unknown;
  const res = Object.assign(new EventEmitter(), {
    status(n: number) { status = n; return res; },
    json(value: unknown) { result = value; },
  });
  await handler({ body } as Request, res as unknown as Response, () => {});
  return { status, result };
}

test('missing Essentia returns a plain unavailable message before reading audio', async t => {
  const access = t.mock.method(fs, 'access', async () => { throw new Error('ENOENT'); });
  assert.deepEqual(await request({ audioUrl: '/audio/track.wav' }), {
    status: 503,
    result: { error: 'Essentia is not installed. No metadata was saved.' },
  });
  assert.equal(access.mock.callCount(), 1);
});

test('rejects backend choices for the wrong metadata field', async () => {
  const response = await request({ audioUrl: '/audio/track.wav', bpmBackend: 'sheetsage2' });
  assert.equal(response.status, 400);
});

const essentia = async () => ({ bpm: 97, key: 'F', scale: 'major', loudness: null, danceability: null });

test('an unavailable beat_this falls back to Essentia without replacing the SheetSage2 key', async t => {
  t.mock.method(fs, 'access', async () => {});
  const analyze = t.mock.fn(essentia);
  const handler = createAnalyzeHandler({ beat: async () => null, sheetKey: async () => 'Eb Minor', essentia: analyze });
  assert.deepEqual(await request({ audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' }, handler), {
    status: 200,
    result: { bpm: 97, key: 'Eb', scale: 'minor', bpmBackend: 'essentia', keyBackend: 'sheetsage2' },
  });
  assert.equal(analyze.mock.callCount(), 1);
});

test('an unavailable SheetSage2 falls back to Essentia without replacing beat_this BPM', async t => {
  t.mock.method(fs, 'access', async () => {});
  const handler = createAnalyzeHandler({ beat: async () => 123.4, sheetKey: async () => '', essentia });
  assert.deepEqual(await request({ audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' }, handler), {
    status: 200,
    result: { bpm: 123, key: 'F', scale: 'major', bpmBackend: 'beat-this', keyBackend: 'essentia' },
  });
});

test('successful model estimates do not require the Essentia executable', async t => {
  const access = t.mock.method(fs, 'access', async () => {});
  const analyze = t.mock.fn(essentia);
  const handler = createAnalyzeHandler({ beat: async () => 112, sheetKey: async () => 'G Major', essentia: analyze });
  assert.deepEqual(await request({ audioUrl: '/audio/track.wav', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' }, handler), {
    status: 200,
    result: { bpm: 112, key: 'G', scale: 'major', bpmBackend: 'beat-this', keyBackend: 'sheetsage2' },
  });
  assert.equal(access.mock.callCount(), 1, 'only the audio path was read');
  assert.equal(analyze.mock.callCount(), 0);
});
