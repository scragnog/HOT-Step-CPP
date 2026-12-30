// The parts of the remote login that need a clock: codes, approvals, expiry and the failure cap.
// remoteLoginStack.test.ts runs the real server.
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import express, { type Request } from 'express';

const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hs-remote-'));
process.env.HOT_STEP_DATA_ROOT = root;
process.env.HOT_STEP_PROFILE_DIR = root;
const { initDb, closeDb, getDb } = await import('../../db/database.js');
const s = await import('./remoteSessions.js');
const { isLocalRequest, remoteLoginGate } = await import('./remoteLogin.js');
const { serveUiDist } = await import('../uiDist.js');
const { maintenance, TOKEN_HEADER: UPDATE_TOKEN } = await import('../updates/maintenance.js');
initDb();
mock.timers.enable({ apis: ['Date'], now: Date.now() });
test.after(() => { mock.timers.reset(); closeDb(); fs.rmSync(root, { recursive: true, force: true }); });
/** Between tests: past the failure window and any open code. */
test.beforeEach(() => mock.timers.tick(s.CODE_MS + 1));

const KEY = 'a-setup-key-of-thirty-characters';
const DAY = 86_400_000;
const login = (secret: string, key = KEY) => s.login(secret, 'Phone', '192.168.1.20', key) as Record<string, any>;
const wrong = (code: string) => (code === '00000000' ? '00000001' : '00000000');

test('a code opens a request; the login only exists once it is allowed, and is handed out once', () => {
  const { code } = s.openCode();
  const r = login(`${code.slice(0, 4)} ${code.slice(4)}`);
  assert.ok(r.requestId && r.pollSecret && !r.token);
  assert.equal(login(code).code, 'code_expired', 'a code works once');
  assert.deepEqual(s.listRequests().map(({ id, name, address }) => ({ id, name, address })), [{ id: r.requestId, name: 'Phone', address: '192.168.1.20' }]);
  assert.equal(JSON.stringify(s.listRequests()).includes(r.pollSecret), false);
  assert.equal(s.pollRequest(r.requestId, r.pollSecret), 'waiting');
  assert.equal(s.listSessions().length, 0);
  assert.equal(s.answerRequest(r.requestId, true), true);
  assert.equal(s.answerRequest(r.requestId, false), false, 'answered once');
  assert.equal(s.pollRequest(r.requestId, 'guess'), 'expired', 'the id alone gets nothing');
  const got = s.pollRequest(r.requestId, r.pollSecret) as { token: string };
  assert.ok(s.findSession('browser', got.token));
  assert.equal(s.findSession('tool', got.token), null, 'a cookie is not a tool token');
  assert.equal(s.pollRequest(r.requestId, r.pollSecret), 'expired');
});

test('denied and expired approvals give no login', () => {
  const denied = login(s.openCode().code);
  s.answerRequest(denied.requestId, false);
  assert.equal(s.pollRequest(denied.requestId, denied.pollSecret), 'denied');
  assert.equal(s.listRequests().length, 0);

  // The request keeps the code's five minutes; allowing it in time does not extend them.
  for (const allowInTime of [true, false]) {
    const { code } = s.openCode();
    mock.timers.tick(s.CODE_MS - 1000);
    const late = login(code);
    if (allowInTime) assert.equal(s.answerRequest(late.requestId, true), true);
    mock.timers.tick(1000);
    assert.equal(s.answerRequest(late.requestId, true), false);
    assert.equal(s.pollRequest(late.requestId, late.pollSecret), 'expired');
  }
});

test('codes: five wrong tries kill one, it expires, and a new one replaces it', () => {
  const { code } = s.openCode();
  for (let i = 0; i < 4; i++) assert.equal(login(wrong(code)).code, 'wrong_code');
  assert.equal(login(wrong(code)).code, 'too_many_tries');
  assert.equal(login(code).code, 'too_many_tries', 'the right code is dead too');
  assert.equal(s.currentCode(), null);

  mock.timers.tick(s.CODE_MS + 1);
  const old = s.openCode().code;
  mock.timers.tick(s.CODE_MS);
  assert.equal(login(old).code, 'code_expired');
  const first = s.openCode().code;
  let second = s.openCode().code;
  while (second === first) second = s.openCode().code;
  assert.equal(login(first).code, 'wrong_code');
  assert.ok(login(second).requestId);
});

test('setup key: missing, short, wrong and right; ten failures a minute stop every login', () => {
  assert.equal(login(KEY, '').code, 'no_setup_key');
  assert.equal(login('short-key', 'short-key').code, 'no_setup_key');
  assert.equal(login(`${KEY}x`).code, 'wrong_key');
  assert.ok(s.findSession('browser', login(KEY).token));
  for (let i = 0; i < 7; i++) login('not-the-key-but-long-enough');
  assert.equal(login(KEY).code, 'too_many_tries');
  mock.timers.tick(60_000);
  assert.ok(login(KEY).token);
});

test('a setup key of grouped digits is a key, not a code', () => {
  const key = '1234-5678-9012-3456-789';
  assert.ok(login(key, key).token, 'a fresh pod has no code open');
  const { code } = s.openCode();
  assert.ok(login(key, key).token);
  for (let i = 0; i < s.MAX_CODE_TRIES; i++) assert.equal(login(`${key.slice(0, -1)}0`, key).code, 'wrong_key');
  assert.equal(s.currentCode()?.code, code, 'a mistyped key spends none of the code\'s tries');
  assert.ok(login(`${code.slice(0, 4)}-${code.slice(4)}`, key).requestId);
});

test('a login that could not be saved leaves the approval for the next poll', () => {
  const r = login(s.openCode().code);
  s.answerRequest(r.requestId, true);
  const before = s.listSessions().length;
  getDb().pragma('query_only = ON');
  try { assert.throws(() => s.pollRequest(r.requestId, r.pollSecret), /readonly/); }
  finally { getDb().pragma('query_only = OFF'); }
  const got = s.pollRequest(r.requestId, r.pollSecret) as { token: string };
  assert.ok(s.findSession('browser', got.token));
  assert.equal(s.listSessions().length, before + 1);
  assert.equal(s.pollRequest(r.requestId, r.pollSecret), 'expired', 'still handed out once');
});

test('logins expire at 30 and 90 days, and a revoked one stops at once', () => {
  const browser = s.createSession('browser', 'b'), tool = s.createSession('tool', 't'), gone = s.createSession('browser', 'g');
  assert.equal(s.revokeSession(gone.session.id), true);
  assert.equal(s.findSession('browser', gone.token), null);
  assert.equal(s.revokeSession(gone.session.id), false);
  mock.timers.tick(30 * DAY - 1);
  assert.ok(s.findSession('browser', browser.token));
  mock.timers.tick(1);
  assert.equal(s.findSession('browser', browser.token), null);
  assert.ok(s.findSession('tool', tool.token));
  mock.timers.tick(60 * DAY);
  assert.equal(s.findSession('tool', tool.token), null);
});

test('who is local', () => {
  const local = (remoteAddress: string, headers: Record<string, string> = {}) => {
    const h: Record<string, string> = { host: '127.0.0.1:3001', ...headers };
    return isLocalRequest({ socket: { remoteAddress }, get: (n: string) => h[n.toLowerCase()] } as unknown as Request);
  };
  assert.ok(local('127.0.0.1'));
  assert.ok(local('::1', { host: '[::1]:3001' }));
  assert.ok(local('::ffff:127.0.0.1', { host: 'localhost:3001' }));
  assert.ok(local('127.0.0.1', { 'x-forwarded-for': '::1', 'x-forwarded-host': 'localhost:3000' }), 'this PC through Vite');
  assert.ok(!local('192.168.1.20'), 'a LAN address');
  assert.ok(!local('192.168.1.20', { 'x-forwarded-for': '127.0.0.1' }), 'spoofed straight at Node');
  assert.ok(!local('127.0.0.1', { 'x-forwarded-for': '192.168.1.20' }), 'a LAN browser through Vite');
  assert.ok(!local('127.0.0.1', { 'x-forwarded-for': '127.0.0.1,192.168.1.20' }), 'spoofed through Vite');
  assert.ok(!local('127.0.0.1', { host: 'pod-3001.proxy.runpod.net' }), 'a pod proxy on loopback');
  assert.ok(!local('127.0.0.1', { 'x-forwarded-for': '127.0.0.1', 'x-forwarded-host': 'pod-3000.proxy.runpod.net' }), 'and through Vite');
  assert.ok(!local('127.0.0.1', { host: '' }), 'no Host');
});

test('without a login a remote caller gets the built UI and nothing mounted beside it', async t => {
  const dist = path.join(root, 'dist');
  fs.mkdirSync(dist);
  fs.writeFileSync(path.join(dist, 'index.html'), 'the app');
  fs.writeFileSync(path.join(dist, 'app.js'), 'the script');
  const app = express();
  const ui = express();
  app.use(maintenance.middleware);
  app.use(remoteLoginGate(ui));
  app.get('/api/maintenance/status', (_req, res) => { res.send('attested'); });
  app.get('/some-later-mount', (_req, res) => { res.send('private'); });
  serveUiDist(ui, dist);
  app.use(ui);
  const server = app.listen(0, '127.0.0.1');
  t.after(() => server.close());
  await new Promise(r => server.once('listening', r));
  const get = async (url: string, headers = {}) => {
    const r = await fetch(`http://127.0.0.1:${(server.address() as AddressInfo).port}${url}`, { headers });
    return [r.status, await r.text()];
  };
  const lan = { 'x-forwarded-for': '192.168.1.20' };
  assert.deepEqual(await get('/', lan), [200, 'the app']);
  assert.deepEqual(await get('/app.js', lan), [200, 'the script']);
  assert.deepEqual(await get('/some-later-mount', lan), [200, 'the app'], 'not the private one');
  assert.deepEqual(await get('/some-later-mount'), [200, 'private']);
  for (const url of ['/audio/x.wav', '/AUDIO/x.wav', '/api', '/api/songs', '/listening/a/b']) assert.equal((await get(url, lan))[0], 401, url);
  assert.deepEqual(await get('/'), [200, 'the app']);

  // An update: the launcher's token opens its control routes from any address, and nothing else.
  const launcher = { ...lan, [UPDATE_TOKEN]: 'update-token' };
  assert.equal((await get('/api/maintenance/status', launcher))[0], 401, 'no update is running');
  maintenance.close({ format: 1, id: 'x', tokenSha256: crypto.createHash('sha256').update('update-token').digest('hex'), installRoot: '', dataRoot: '', pid: 1, createdAt: '' });
  try {
    assert.deepEqual(await get('/api/maintenance/status', launcher), [200, 'attested']);
    assert.equal((await get('/api/songs', launcher))[0], 503);
  } finally { maintenance.open(); }
});
