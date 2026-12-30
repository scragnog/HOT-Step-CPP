import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { listenForStartup } from './portGuard.js';

async function listen(host: string) {
  const server = net.createServer().listen(0, host);
  await once(server, 'listening');
  return { server, port: (server.address() as net.AddressInfo).port };
}

for (const host of ['127.0.0.1', '0.0.0.0', '::1']) {
  test(`refuses a listener on ${host} even if the new host differs`, async t => {
    const { server, port } = await listen(host);
    t.after(() => server.close());
    const other = host === '127.0.0.1' ? '0.0.0.0' : '127.0.0.1';
    await assert.rejects(listenForStartup(port, other, 0), /already in use by another copy/);
    assert.ok(server.listening);
  });
}

test('restart waits for its predecessor, then serves 503 until the app is ready', async t => {
  const { server: old, port } = await listen('127.0.0.1');
  setTimeout(() => old.close(), 300);
  const { server, serve } = await listenForStartup(port, '127.0.0.1');
  t.after(() => server.close());
  const url = `http://127.0.0.1:${port}/api/health`;
  const early = await fetch(url);
  assert.equal(early.status, 503);
  assert.match(await early.text(), /starting/);
  serve((_req, res) => res.end('ready'));
  assert.equal(await (await fetch(url)).text(), 'ready');
});

test('two server processes racing for one port start only one engine', { timeout: 30000 }, async t => {
  const { server, port } = await listen('127.0.0.1');
  await new Promise<void>(resolve => server.close(() => resolve()));
  const engine = await listen('127.0.0.1');
  t.after(() => engine.server.close());
  // Exercise the real startup path and updater IPC in isolated data folders.
  // Count spawn attempts without running an engine or touching the GPU.
  function start(host: string) {
    const root = fs.mkdtempSync(path.resolve('.port-guard-'));
    const child = spawn(process.execPath, ['--import', 'tsx', '--input-type=module', '-e', `
      const { testHooks } = await import('./src/services/aceEngineProcess.ts');
      testHooks.listGpus = () => [];
      testHooks.spawn = () => { process.send({type:'engine'}); throw new Error('fixture'); };
      await import('./src/index.ts');
    `], {
      stdio: ['ignore', 'pipe', 'pipe', 'ipc'], timeout: 22000,
      env: {
        ...process.env, HOT_STEP_ROOT: '', HOT_STEP_INSTALL_ROOT: root, HOT_STEP_PROFILE_DIR: root,
        HOT_STEP_DATA_ROOT: root, HOT_STEP_LAUNCHER_PROTOCOL: '1', DATA_DIR: '', TRAINING_DIR: '',
        SERVER_HOST: host, SERVER_PORT: String(port), ACESTEPCPP_EXE: process.execPath,
        ACESTEPCPP_HOST: '127.0.0.1', ACESTEPCPP_PORT: String(engine.port),
      },
    });
    let output = '';
    let attempts = 0;
    let announced: number | undefined;
    child.stdout!.on('data', chunk => output += chunk);
    child.stderr!.on('data', chunk => output += chunk);
    child.on('message', (msg: {type: string; port?: number}) => {
      if (msg.type === 'engine') attempts++;
      if (msg.type === 'listening') announced = msg.port;
    });
    const closed = once(child, 'close');
    t.after(async () => {
      if (child.exitCode === null) child.kill();
      await closed;
      fs.rmSync(root, { recursive: true, force: true });
    });
    return { child, closed, announced: () => announced, output: () => output, attempts: () => attempts };
  }
  const copies = [start('127.0.0.1'), start(process.platform === 'win32' ? '0.0.0.0' : '127.0.0.1')];
  const loser = await Promise.race(copies.map(async copy => { await copy.closed; return copy; }));
  const winner = copies.find(copy => copy !== loser)!;
  assert.equal(loser.child.exitCode, 1, loser.output());
  assert.match(loser.output(), new RegExp(`Port ${port} is already in use`));
  assert.equal(loser.attempts(), 0);
  assert.equal(winner.attempts(), 1, winner.output());
  assert.equal(loser.announced(), undefined);
  assert.equal(winner.announced(), port);
  assert.equal(winner.child.exitCode, null);
  const response = await fetch(`http://127.0.0.1:${port}/api/health`, { signal: AbortSignal.timeout(5000) });
  assert.equal(response.status, 200);
  assert.equal((await response.json()).server.port, port);
});
