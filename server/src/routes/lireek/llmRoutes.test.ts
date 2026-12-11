import { test } from 'node:test';
import assert from 'node:assert/strict';
import { hasExcessiveLineReuse, regenerateSection } from './llmRoutes.js';

test('detects more than half of the original nonblank lines, including repeats', () => {
  assert.equal(hasExcessiveLineReuse(' a\nb\nc\nd ', 'a\nb\nx\ny'), false);
  assert.equal(hasExcessiveLineReuse(' a\nb\nc\nd ', ' a \nb\nc\ny'), true);
  assert.equal(hasExcessiveLineReuse('a\nb\nc', 'a\na\na'), false);
  assert.equal(hasExcessiveLineReuse('\n ', 'anything'), false);
});

test('retries a copied section once with higher temperature and strips tags', async () => {
  const calls: any[] = [];
  const provider = { call: async (...args: any[]) => {
    calls.push(args);
    return calls.length === 1 ? '[Verse]\na\nb\nc\nnew' : '```\n[Verse]\nfresh\nlines\n```';
  } };
  const result = await regenerateSection(provider, 'song context', 'a\nb\nc\nd', 'model');
  assert.equal(result, 'fresh\nlines');
  assert.equal(calls.length, 2);
  assert.equal(calls[0][4].temperature, 0.7);
  assert.equal(calls[1][4].temperature, 1);
  assert.match(calls[0][0], /do not reuse/i);
});

test('accepts a fresh section without retry and retains empty response behavior', async () => {
  let calls = 0;
  const provider = { call: async () => { calls++; return calls === 1 ? 'new\nwords' : ''; } };
  assert.equal(await regenerateSection(provider, 'context', 'old\nlines', 'model'), 'new\nwords');
  assert.equal(calls, 1);
  assert.equal(await regenerateSection(provider, 'context', 'old\nlines', 'model'), '');
  assert.equal(calls, 2);
});
