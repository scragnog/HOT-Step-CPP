import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { config } from '../../../config.js';
import { OllamaProvider, unloadUsedOllamaModels } from './ollama.js';

test('unloads only idle models used by the app and tolerates errors', async () => {
  const requests: string[] = [];
  let hold: (() => void) | undefined;
  let started: (() => void) | undefined;
  const waiting = new Promise<void>(resolve => { started = resolve; });
  let fail = false;
  let psChecks = 0;
  const server = createServer(async (req, res) => {
    let body = '';
    for await (const chunk of req) body += chunk;
    if (req.url === '/api/chat') {
      const model = JSON.parse(body).model;
      requests.push(`chat:${model}`);
      if (model === 'busy') { started!(); await new Promise<void>(resolve => { hold = resolve; }); }
      res.end(JSON.stringify({ message: { content: 'ok' } }));
    } else if (req.url === '/api/generate') {
      const data = JSON.parse(body);
      requests.push(`unload:${data.model}:${data.keep_alive}`);
      res.statusCode = data.model === 'missing' ? 404 : fail && data.model === 'busy' ? 500 : 200;
      res.end('{}');
    } else if (req.url === '/api/ps') {
      requests.push('ps');
      psChecks++;
      res.end(JSON.stringify({ models: [{ name: 'unrelated:latest' }, ...(psChecks === 1 ? [{ name: 'idle:latest' }] : [])] }));
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const old = config.lireek.ollamaBaseUrl;
  config.lireek.ollamaBaseUrl = `http://127.0.0.1:${(server.address() as import('node:net').AddressInfo).port}`;
  try {
    await unloadUsedOllamaModels();
    assert.equal(requests.length, 0);
    const provider = new OllamaProvider();
    await provider.call('', '', 'idle');
    const busy = provider.call('', '', 'busy');
    await waiting;
    await unloadUsedOllamaModels();
    assert.deepEqual(requests.filter(x => x.startsWith('unload:')), ['unload:idle:0']);
    assert.equal(psChecks, 2);
    await unloadUsedOllamaModels();
    assert.equal(requests.filter(x => x.startsWith('unload:')).length, 1);
    hold!();
    await busy;
    await provider.call('', '', 'missing');
    await provider.call('', '', 'next');
    fail = true;
    await assert.doesNotReject(unloadUsedOllamaModels());
    assert.ok(requests.includes('unload:busy:0'));
    assert.ok(requests.includes('unload:missing:0'));
    assert.ok(requests.includes('unload:next:0'));
    await unloadUsedOllamaModels();
    assert.equal(requests.filter(x => x === 'unload:missing:0').length, 1);
    assert.equal(requests.filter(x => x === 'unload:next:0').length, 1);
  } finally {
    hold?.();
    config.lireek.ollamaBaseUrl = old;
    server.closeAllConnections();
    await new Promise<void>(resolve => server.close(() => resolve()));
  }
});
