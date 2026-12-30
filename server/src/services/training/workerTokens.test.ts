// Two stand-in workers behind the real security gates: who gets which token, and what the proxy passes on.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import express from 'express';
import { config } from '../../config.js';
import { applySecurityGates } from '../security/securityGates.js';
import { proxyToWorker, workerJson, getWorker } from './trainingWorkers.js';
import workers from '../../routes/workers.js';

async function listen(app: express.Express) {
  const server = app.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return { server, url: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
}

test('each worker gets its own token, an unlisted one the shared one, and no browser Origin', async t => {
  const seen: Array<{ worker: string; method: string; url: string; token?: string | string[] }> = [];
  const standIn = async (worker: string) => {
    const app = express();
    applySecurityGates(app); // a worker with no CORS_ORIGINS, as installed
    app.use((req, res) => {
      seen.push({ worker, method: req.method, url: req.url, token: req.headers['x-hotstep-worker-token'] });
      res.json({ ok: true }); // no `commit`, so an update stops after its status call
    });
    return listen(app);
  };
  const den = await standIn('Den');
  const loft = await standIn('Loft');
  const app = express();
  app.use('/api/workers/:name/api', proxyToWorker);
  app.use('/api/workers', workers);
  const front = await listen(app);
  const saved = { ...config.workers };
  t.after(() => { Object.assign(config.workers, saved); for (const s of [den, loft, front]) s.server.close(); });
  config.workers.list = `Den=${den.url},Loft=${loft.url}`;
  config.workers.token = 'shared';

  const sent = async (name: string) => {
    seen.length = 0;
    await workerJson(getWorker(name)!, '/api/training/worker/status');
    const post = await fetch(`${front.url}/api/workers/${name}/api/training/datasets`,
      { method: 'POST', headers: { origin: 'http://192.168.1.5:3000', 'content-type': 'application/json' }, body: '{}' });
    assert.equal(post.status, 200, `${name}: a write from a LAN browser`);
    assert.equal((await fetch(`${front.url}/api/workers/${name}/update`, { method: 'POST' })).status, 202);
    for (let i = 0; i < 100 && seen.length < 3; i++) await new Promise(r => setTimeout(r, 20));
    assert.deepEqual(seen.map(s => [s.worker, s.method]), [[name, 'GET'], [name, 'POST'], [name, 'GET']]);
    return seen.map(s => s.token);
  };

  // Only the shared token: as before.
  config.workers.tokens = '';
  assert.deepEqual(await sent('Den'), ['shared', 'shared', 'shared']);
  assert.deepEqual(await sent('Loft'), ['shared', 'shared', 'shared']);

  // A token can end in `=`.
  config.workers.tokens = ' Den = den-secret== , Gone=x';
  assert.deepEqual(await sent('Den'), ['den-secret==', 'den-secret==', 'den-secret==']);
  assert.deepEqual(await sent('Loft'), ['shared', 'shared', 'shared']);

  config.workers.tokens = 'Den=den-secret,Loft=loft-secret';
  assert.deepEqual(await sent('Den'), ['den-secret', 'den-secret', 'den-secret']);
  assert.deepEqual(await sent('Loft'), ['loft-secret', 'loft-secret', 'loft-secret']);
});
