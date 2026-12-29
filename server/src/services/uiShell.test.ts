// uiShell.test.ts - a client route reloads on an install whose path has a dot-folder.
//   (cd server && npx tsx --test src/services/uiShell.test.ts)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { spaFallback } from './uiShell.js';

test('the SPA fallback serves index.html even when the dist path contains a dot-folder', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'uishell-'));
  try {
    const dist = path.join(tmp, '.dotfolder', 'ui', 'dist');
    fs.mkdirSync(dist, { recursive: true });
    fs.writeFileSync(path.join(dist, 'index.html'), '<!doctype html><title>shell</title>');
    const app = express();
    // The pre-fix form, kept as the control: an absolute path through a dot-folder.
    app.get('/old/{*splat}', (_req, res) => { res.sendFile(path.join(dist, 'index.html')); });
    app.get('/{*splat}', spaFallback(dist));
    const server = app.listen(0, '127.0.0.1');
    await new Promise((r) => server.once('listening', r));
    const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    try {
      const oldRes = await fetch(`${base}/old/settings`);
      const newRes = await fetch(`${base}/settings`);
      const body = await newRes.text();
      console.log(`old absolute-path form: ${oldRes.status}   root form: ${newRes.status} ${body.includes('<title>shell</title>') ? '(index.html)' : '(not index.html)'}`);
      assert.equal(oldRes.status, 404, 'control: the old form is refused for a dot-folder path');
      assert.equal(newRes.status, 200);
      assert.ok(body.includes('<title>shell</title>'));
      assert.match(newRes.headers.get('cache-control') ?? '', /no-store/);
    } finally {
      await new Promise((r) => server.close(r));
    }
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
