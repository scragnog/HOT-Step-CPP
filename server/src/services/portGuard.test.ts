// Run: npx tsx --test src/services/portGuard.test.ts
import test from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import { assertPortFree, isPortAnswering } from './portGuard.js';

function listen(port: number, host: string): Promise<net.Server> {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.once('error', reject);
    s.listen(port, host, () => resolve(s));
  });
}
function freePort(): Promise<number> {
  return new Promise(resolve => {
    const s = net.createServer().listen(0, '127.0.0.1', () => {
      const p = (s.address() as net.AddressInfo).port;
      s.close(() => resolve(p));
    });
  });
}

test('free port passes', async () => {
  const p = await freePort();
  assert.equal(await isPortAnswering(p), false);
  await assertPortFree(p, 300, 50);
});

test('0.0.0.0 start is refused while a hidden loopback copy holds the port', async () => {
  const p = await freePort();
  const hidden = await listen(p, '127.0.0.1');
  try {
    // The OS itself would let the second wildcard bind succeed (the bug).
    const second = await listen(p, '0.0.0.0');
    second.close();
    // The guard must refuse it.
    await assert.rejects(assertPortFree(p, 500, 50), /already in use by another copy of this server/);
  } finally { hidden.close(); }
});

test('loopback start is refused while a wildcard copy holds the port', async () => {
  const p = await freePort();
  const mine = await listen(p, '0.0.0.0');
  try {
    await assert.rejects(assertPortFree(p, 500, 50), /already in use/);
  } finally { mine.close(); }
});

test('a previous process that exits inside the grace window does not block a restart', async () => {
  const p = await freePort();
  const old = await listen(p, '0.0.0.0');
  setTimeout(() => old.close(), 400);
  await assertPortFree(p, 3000, 100);
});
