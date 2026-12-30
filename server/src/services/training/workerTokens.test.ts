// Two stand-in workers behind the real security gates: who gets which token, and what the proxy passes on.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { once } from 'node:events';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import express from 'express';
import { config, PROJECT_ROOT } from '../../config.js';
import { applySecurityGates } from '../security/securityGates.js';
import { proxyToWorker, workerJson, getWorker } from './trainingWorkers.js';
import workers from '../../routes/workers.js';
import { getUpdate, startUpdate } from './workerUpdate.js';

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

test('a worker that redirects elsewhere takes no token there', async t => {
  const leaked: string[] = [];
  const other = express();
  other.use((req, res) => { leaked.push(`${req.method} ${req.url}`); res.json({}); });
  const elsewhere = await listen(other);
  const asked: string[] = [];
  let uploads = false; // false: the status call redirects. true: it answers, and the upload redirects.
  const app = express();
  app.use((req, res) => {
    asked.push(req.method);
    if (uploads && req.method === 'GET') { res.json({ commit: parent, idle: true }); return; }
    req.resume().on('end', () => res.redirect(302, `${elsewhere.url}${req.url}`));
  });
  const worker = await listen(app);
  const parent = execFileSync('git', ['rev-parse', 'HEAD~1'], { cwd: PROJECT_ROOT, encoding: 'utf8' }).trim();
  const saved = { ...config.workers };
  t.after(() => { Object.assign(config.workers, saved); for (const s of [elsewhere, worker]) s.server.close(); });
  Object.assign(config.workers, { token: 'shared', tokens: '' });

  await assert.rejects(workerJson({ name: 'Den', url: worker.url }, '/api/training/worker/status'), /HTTP 302/);

  for (const upload of [false, true]) {
    uploads = upload;
    asked.length = 0;
    const name = `Den-${upload}`;
    startUpdate(name, worker.url, 'shared');
    for (let i = 0; i < 500 && !getUpdate(name)!.error; i++) await new Promise(r => setTimeout(r, 20));
    assert.match(getUpdate(name)!.error ?? '', /HTTP 302/);
    assert.deepEqual(asked, upload ? ['GET', 'POST'] : ['GET']);
  }
  assert.deepEqual(leaked, []);
});
