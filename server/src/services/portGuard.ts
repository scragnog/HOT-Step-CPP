import { once } from 'node:events';
import http from 'node:http';
import net from 'node:net';
import { setTimeout as delay } from 'node:timers/promises';

function answers(port: number, host: string): Promise<boolean> {
  return new Promise(resolve => {
    const sock = net.connect({ port, host });
    const done = (v: boolean) => { sock.destroy(); resolve(v); };
    sock.setTimeout(400, () => done(false));
    sock.once('connect', () => done(true));
    sock.once('error', () => done(false));
  });
}

// Windows permits a wildcard listener beside a more specific loopback bind.
// Serialize competing starts even when the two copies specify different hosts.
// The OS releases this pipe on exit, including a crash.
async function bind(server: http.Server, port: number, host: string): Promise<boolean> {
  const lock = process.platform === 'win32' && port ? net.createServer(s => s.destroy()) : null;
  try {
    if (lock) await once(lock.listen(`//./pipe/hot-step-server-${port}`), 'listening');
    if (port && (await Promise.all([answers(port, '127.0.0.1'), answers(port, '::1')])).some(Boolean)) {
      return false;
    }
    await once(server.listen(port, host), 'listening');
    if (lock) server.once('close', () => lock.close());
    return true;
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'EADDRINUSE') return false;
    throw err;
  } finally {
    if (!server.listening) lock?.close();
  }
}

/** Claim the actual HTTP listener before opening the DB or starting any engines.
 * Give a previous tsx watch or launcher process time to finish shutting down. */
export async function listenForStartup(port: number, host: string, graceMs = 4000) {
  const starting: http.RequestListener = (_req, res) => {
    res.writeHead(503, { 'Content-Type': 'application/json', 'Retry-After': '1' });
    res.end(JSON.stringify({ error: 'HOT-Step is starting' }));
  };
  const server = http.createServer(starting);
  const deadline = Date.now() + graceMs;
  while (!await bind(server, port, host)) {
    if (Date.now() >= deadline) {
      throw new Error(
        `Port ${port} is already in use by another copy of this server (or another program). `
        + 'Close the other copy first, then start again. Refusing to run two servers on one port.');
    }
    await delay(250);
  }
  return {
    server,
    serve(app: http.RequestListener) {
      server.off('request', starting).on('request', app);
    },
  };
}
