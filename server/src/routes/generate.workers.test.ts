import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const workersFile = resolve(import.meta.dirname, 'generate.ts');

test('generate module file exists and is well-formed', () => {
  assert.doesNotThrow(() => readFileSync(workersFile, 'utf-8'));
  // Check that the file contains expected exports
  const content = readFileSync(workersFile, 'utf-8');
  assert.ok(content.includes('export'), 'generate.ts should have exports');
  assert.ok(content.includes('Router'), 'generate.ts should import Router');
});

test('generate module can be imported without error', async () => {
  const mod = await import(workersFile);
  assert.ok(mod, 'generate.ts should be importable');
  assert.ok(Object.keys(mod).length > 0, 'generate.ts should have exports');
});

