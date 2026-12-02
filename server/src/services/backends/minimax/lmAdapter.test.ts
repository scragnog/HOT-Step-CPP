import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { config } from '../../../config.js';
import { listMm3LmAdapters, resolveMm3LmAdapterPath } from './lmAdapter.js';

test('soft prompt tokens are neither listed nor resolved as adapters', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'mm3-adapters-'));
  const previous = config.aceServer.adapters;
  try {
    config.aceServer.adapters = root;
    const dir = path.join(root, 'mm3-lm-adapters', 'run', 'ckpt-1');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'artist_token.safetensors'), '');
    fs.writeFileSync(path.join(dir, 'adapter_model.safetensors'), '');
    assert.deepEqual(listMm3LmAdapters().map(a => path.basename(a.file)), ['adapter_model.safetensors']);
    assert.equal(resolveMm3LmAdapterPath('run/ckpt-1/artist_token.safetensors'), null);
  } finally {
    config.aceServer.adapters = previous;
    fs.rmSync(root, { recursive: true, force: true });
  }
});
