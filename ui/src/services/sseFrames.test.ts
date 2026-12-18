// sseFrames.test.ts — the shared frame reader: names belong to their frame,
// a payload split over several `data:` lines is one frame, and a throwing
// handler still closes the body.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readSseFrames, type SseFrame } from './sseFrames';

function streamOf(...chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
}

async function frames(...chunks: string[]): Promise<SseFrame[]> {
  const seen: SseFrame[] = [];
  await readSseFrames(streamOf(...chunks), (frame) => seen.push(frame));
  return seen;
}

test('a frame split across chunk boundaries is read once, whole', async () => {
  assert.deepEqual(await frames('event: chunk\ndata: {"te', 'xt":"hi"}\n\n'), [
    { event: 'chunk', data: '{"text":"hi"}' },
  ]);
});

test('an event name belongs to its own frame, not the next one', async () => {
  assert.deepEqual(await frames('event: complete\ndata: {"n":1}\n\ndata: {"n":2}\n\n'), [
    { event: 'complete', data: '{"n":1}' },
    { event: '', data: '{"n":2}' },
  ]);
});

test('a payload wrapped over three data lines arrives as one frame', async () => {
  assert.deepEqual(await frames('data: {"a":\ndata: 1,\ndata: "b":2}\n\n'), [
    { event: '', data: '{"a":\n1,\n"b":2}' },
  ]);
});

test('a comment block is not a dispatch, and CRLF reads the same as LF', async () => {
  assert.deepEqual(await frames(': keep-alive\r\n\r\n', 'data: x\r\n\r\n'), [
    { event: '', data: 'x' },
  ]);
});

test('a CRLF split across two chunks ends the line with no stray CR', async () => {
  // The frame's CR and the chunk's LF are one line ending; normalizing each
  // chunk on its own would leave the CR in the payload.
  assert.deepEqual(await frames('event: step\r', '\ndata: 1\r\n\r\n'), [
    { event: 'step', data: '1' },
  ]);
});

test('a throwing handler leaves the body closed, not locked', async () => {
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode('data: 1\n\n'));
    },
    cancel() {
      cancelled = true;
    },
  });
  await assert.rejects(
    readSseFrames(body, () => {
      throw new Error('handler gave up');
    }),
    /handler gave up/,
  );
  assert.equal(cancelled, true, 'the body is cancelled, so the connection closes');
});
