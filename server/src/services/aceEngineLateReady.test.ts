// lateReadyWatch keeps probing /health while its child lives. A child that is already
// dead must not be probed: the wake after the sleep re-checks the exit state, so a stop
// that lands during the sleep (exitCode set, 'exit' not yet delivered or never emitted)
// does not send one more request to the engine port.
// Own file: the engine lifecycle is module state.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { EventEmitter } from 'node:events';
import type { AddressInfo } from 'node:net';

function fakeChild(): any {
  const c: any = new EventEmitter();
  c.stdout = new EventEmitter();
  c.stderr = new EventEmitter();
  c.pid = 4244;
  c.exitCode = null;
  c.signalCode = null;
  c.kill = () => true;
  return c;
}

const wait = (ms: number) => new Promise(r => setTimeout(r, ms));
const until = async (cond: () => boolean, ms = 5000) => {
  for (const end = Date.now() + ms; !cond() && Date.now() < end;) await wait(10);
};

test('a child that exits during the poll sleep is not probed after the wake', async () => {
  let probes = 0;
  const srv = http.createServer((_req, res) => { probes++; res.statusCode = 503; res.end('booting'); });
  await new Promise<void>(r => srv.listen(0, '127.0.0.1', r));
  process.env.ACESTEPCPP_PORT = String((srv.address() as AddressInfo).port);
  process.env.ACESTEPCPP_HOST = '127.0.0.1';
  process.env.ACESTEPCPP_EXE = process.execPath;   // only needs to exist

  const proc = await import('./aceEngineProcess.js');
  const kids: any[] = [];
  proc.testHooks.spawn = (() => { const c = fakeChild(); kids.push(c); return c; }) as any;
  proc.testHooks.restartHealthTimeoutMs = 200;
  proc.testHooks.lateReadyPollMs = 150;

  try {
    // /health stays 503, so the restart times out and hands the live child to lateReadyWatch.
    assert.equal(await proc.restartAceServer(), false, 'restart times out while health is 503');
    // Control: while the child lives, the watcher really does poll (so a zero below means something).
    const afterRestart = probes;
    await until(() => probes >= afterRestart + 2);
    assert.ok(probes >= afterRestart + 2, `a live child is polled (saw ${probes - afterRestart} watcher probes)`);

    // Let a probe finish, then kill the child while the watcher is mid-sleep. The 'exit'
    // event is deliberately not emitted: aceProcess still points at the child, which is
    // the state after a stop whose bookkeeping has not run yet.
    const seen = probes;
    await until(() => probes > seen);
    await wait(40);                       // the next 150 ms sleep is now under way
    const atExit = probes;
    kids[kids.length - 1].exitCode = 0;
    await wait(450);                      // three poll intervals
    console.log(`probes at exit ${atExit}, after three intervals ${probes}`);
    assert.equal(probes, atExit, 'no /health probe was sent for a child that already exited');
  } finally {
    for (const k of kids) k.exitCode = 0;
    await proc.stopAceServer('test over', 100).catch(() => {});
    srv.close();
  }
});
