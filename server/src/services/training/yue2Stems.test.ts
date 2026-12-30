import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const root = fs.mkdtempSync(path.resolve('.test-yue2-stems-'));
process.env.DATA_DIR = root;
const { config } = await import('../../config.js');
const { wavHeader } = await import('../streamSessions/wav.js');
const { separateOne } = await import('./yue2Stems.js');
assert.equal(path.resolve(config.data.dir), root, 'test must use its isolated data folder');

test('separation converts each source afresh and removes temporary conversions', async () => {
  assert.equal(path.resolve(config.data.dir), root, 'test must use its isolated data folder');
  const scratch = path.join(root, 'tmp', 'yue2-stems');
  const originalFetch = globalThis.fetch;
  const received: Buffer[] = [];
  globalThis.fetch = (async (input, init) => {
    const url = String(input);
    if (url.includes('/separate?')) {
      assert.deepEqual(fs.existsSync(scratch) ? fs.readdirSync(scratch) : [], [], 'conversion removed before engine request');
      received.push(Buffer.from(init!.body as Buffer));
      return Response.json({ id: 'test' });
    }
    if (url.includes('/progress?')) return Response.json({ status: 'done', progress: 1 });
    if (url.includes('/result?')) return Response.json({ stems: [{ name: 'vocals', index: 0 }] });
    if (url.includes('/serve?')) return new Response('vocal');
    if (url.includes('/release?')) return new Response();
    throw new Error(`unexpected request: ${url}`);
  }) as typeof fetch;
  try {
    const source = (folder: string, value: number) => {
      const dir = path.join(root, folder);
      fs.mkdirSync(dir, { recursive: true });
      const file = path.join(dir, '01.wav');
      const data = Buffer.alloc(4800 * 4);
      for (let i = 0; i < 4800; i++) data.writeFloatLE(value, i * 4);
      fs.writeFileSync(file, Buffer.concat([wavHeader({ audioFormat: 3, channels: 1, sampleRate: 48000, bitsPerSample: 32 }, data.length), data]));
      return file;
    };
    const first = source('first', 0.1);
    const second = source('second', 0.4);
    const run = (file: string) => separateOne(file, path.join(root, 'out', 'vocals.wav'), 4, () => {});
    await run(first);
    await run(second);
    await run(first);
    source('first', 0.7);
    await run(first);
    assert.deepEqual(received[0], received[2]);
    assert.notDeepEqual(received[0], received[1], 'same-named sources must convert independently');
    assert.notDeepEqual(received[2], received[3], 'edited source must be converted again');
    assert.deepEqual(fs.existsSync(scratch) ? fs.readdirSync(scratch) : [], []);
    const invalid = path.join(root, 'invalid.flac');
    const raw = Buffer.from('not an audio file');
    fs.writeFileSync(invalid, raw);
    await run(invalid);
    assert.deepEqual(received[4], raw, 'conversion failure sends the original bytes');
    assert.deepEqual(fs.readdirSync(scratch), []);
  } finally {
    globalThis.fetch = originalFetch;
    fs.rmSync(root, { recursive: true, force: true });
  }
});
