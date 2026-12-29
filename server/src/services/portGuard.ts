// portGuard.ts: refuse to start a second server on a port that already answers.
//
// Windows lets a process bind 0.0.0.0:<port> while another already holds
// 127.0.0.1:<port> (the more specific bind wins for loopback clients), so
// app.listen() does not fail with EADDRINUSE and two copies of this server can run on
// one port: a hidden background copy plus the user's own launch. Probing the
// loopback address first catches both orders, since a wildcard listener also
// accepts loopback connections.
import net from 'node:net';

/** True when something accepts a TCP connection on 127.0.0.1:port. */
export function isPortAnswering(port: number, timeoutMs = 400): Promise<boolean> {
  return new Promise(resolve => {
    const sock = net.connect({ port, host: '127.0.0.1' });
    const done = (v: boolean) => { sock.destroy(); resolve(v); };
    sock.setTimeout(timeoutMs, () => done(false));
    sock.once('connect', () => done(true));
    sock.once('error', () => done(false));
  });
}

/**
 * Wait up to `graceMs` for the port to go quiet (a previous process during a
 * tsx watch or launcher restart takes about a second to exit), then throw if it
 * still answers. Resolves immediately when the port is free.
 */
export async function assertPortFree(port: number, graceMs = 4000, pollMs = 250): Promise<void> {
  const deadline = Date.now() + graceMs;
  for (;;) {
    if (!(await isPortAnswering(port))) return;
    if (Date.now() >= deadline) break;
    await new Promise(r => setTimeout(r, pollMs));
  }
  throw new Error(
    `Port ${port} is already in use by another copy of this server (or another program). `
    + 'Close the other copy first, then start again. Refusing to run two servers on one port.');
}
