// remoteKeyInstall.test.ts - the key wrapper is in place before any module-evaluation-time fetch.
//   (cd server && node --import tsx --test ../ui/src/services/remoteKeyInstall.test.ts)

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));

test('main.tsx evaluates the installer before every other import', () => {
  const src = fs.readFileSync(path.join(here, '..', 'main.tsx'), 'utf8');
  const first = /^import\s+(?:[^'"]*from\s+)?['"]([^'"]+)['"]/m.exec(src)?.[1];
  console.log(`first import in main.tsx: ${first}`);
  assert.equal(first, './services/remoteKeyInstall');
});

test('importing the installer wraps fetch with the stored key, for a request made right after', async () => {
  const seen: string[] = [];
  const g = globalThis as any;
  g.localStorage = { getItem: () => 'live-key', setItem() {}, removeItem() {} };
  g.document = { cookie: '' };
  g.fetch = async (_u: unknown, init?: RequestInit) => { seen.push(new Headers(init?.headers).get('X-HotStep-Key') ?? '(none)'); return new Response('{}'); };
  await import('./remoteKeyInstall.js');
  await fetch('/api/training/active-models', { method: 'PUT' });
  await fetch('https://huggingface.co/x');
  console.log(`same-origin sent: ${seen[0]}   other origin sent: ${seen[1]}`);
  assert.equal(seen[0], 'live-key');
  assert.equal(seen[1], '(none)');
});
