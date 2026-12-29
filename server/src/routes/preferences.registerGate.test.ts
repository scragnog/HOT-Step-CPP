// Live-entrypoint test for the Refined register gate (cover vocal 12st audit Item 2):
// the choice is saved through PUT /api/preferences/settings/sheet-transcriber (the
// YuE2 Models dropdown's route) and every yue2-sheet run that leaves `refined` unset
// (the AR sheet stage, yue2ArTrainRunner) reads it back through the transcriber
// source this route registers. Before the wiring the schema stripped registerGate and
// the source never returned it, so --octave-register-gate could never reach the engine.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

// A fresh DATA_DIR and database, always, before anything reads config.
const DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), 'pref-register-gate-'));
process.env.DATA_DIR = DATA_DIR;

const express = (await import('express')).default;
const database = await import('../db/database.js');
database.initDb();
const preferenceRoutes = (await import('./preferences.js')).default;
const { buildYue2SheetArgs } = await import('../services/training/yue2Sheet.js');

const app = express();
app.use(express.json());
app.use('/api/preferences', preferenceRoutes);
const server = app.listen(0);
await new Promise(resolve => server.once('listening', resolve));
const port = (server.address() as { port: number }).port;
const url = `http://127.0.0.1:${port}/api/preferences/settings/sheet-transcriber`;

test.after(() => new Promise(resolve => server.close(() => {
  database.closeDb(); fs.rmSync(DATA_DIR, { recursive: true, force: true }); resolve(undefined);
})));

let revision: number | undefined;
async function save(body: Record<string, unknown>): Promise<Response> {
  const res = await fetch(url, {
    method: 'PUT', headers: { 'content-type': 'application/json' },
    body: JSON.stringify(revision === undefined ? { body } : { expectedRevision: revision, body }),
  });
  if (res.ok) {
    const json = await res.clone().json() as { document?: { revision?: number } };
    revision = json.document?.revision ?? revision;
  }
  return res;
}
// Exactly what yue2ArTrainRunner passes when the stage leaves the transcriber unset.
const sheetStageArgs = () => buildYue2SheetArgs({ manifest: 'm.json', only: '', force: false, fast: false, datasetSlug: '' });

test('register gate wire: a saved gate + floor reaches the AR sheet stage args', async () => {
  const res = await save({ transcriber: 'sheetsage2-refined', keyMode: false, registerGate: true, registerFloor: 64 });
  assert.equal(res.status, 200, await res.text());
  const got = await (await fetch(url)).json() as { document: { body: Record<string, unknown> } };
  assert.equal(got.document.body.registerGate, true, 'the stored body kept registerGate');
  assert.equal(got.document.body.registerFloor, 64, 'the stored body kept registerFloor');
  assert.deepEqual(sheetStageArgs().slice(-4), ['--refined', '--octave-register-gate', '--register-floor', '64']);
});

test('register gate wire: gate saved without a floor emits only the gate (engine default floor)', async () => {
  const res = await save({ transcriber: 'sheetsage2-refined', keyMode: true, registerGate: true });
  assert.equal(res.status, 200, await res.text());
  assert.deepEqual(sheetStageArgs().slice(-3), ['--refined', '--key-mode', '--octave-register-gate']);
});

test('register gate wire: gate off or plain SheetSage2 emits no gate flag (default unchanged)', async () => {
  assert.equal((await save({ transcriber: 'sheetsage2-refined', keyMode: false, registerGate: false, registerFloor: 70 })).status, 200);
  const off = sheetStageArgs();
  assert.equal(off.includes('--octave-register-gate'), false);
  assert.equal(off.includes('--register-floor'), false);
  assert.equal((await save({ transcriber: 'sheetsage2', keyMode: false, registerGate: true })).status, 200);
  const plain = sheetStageArgs();
  assert.equal(plain.includes('--refined'), false);
  assert.equal(plain.includes('--octave-register-gate'), false);
});

test('register gate wire: an out-of-range floor is refused at the route (400), not at run time', async () => {
  for (const registerFloor of [128, -1, 60.5]) {
    const res = await save({ transcriber: 'sheetsage2-refined', keyMode: false, registerGate: true, registerFloor });
    assert.equal(res.status, 400, `floor ${registerFloor} should be refused`);
  }
});
