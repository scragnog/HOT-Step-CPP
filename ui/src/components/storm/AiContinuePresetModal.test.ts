// AiContinuePresetModal.test.ts — the modal's server state (aiContinueState(),
// which the modal renders and edits through) against an in-memory
// /api/preferences:
//   (cd server && node --import tsx --test ../ui/src/components/storm/AiContinuePresetModal.test.ts)
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  aiContinueState,
  _resetAiContinueStateForTests,
  TEMPLATE_KEY,
  USER_STYLE_KEY,
  DEFAULT_TEMPLATE,
  loadTemplate,
} from './aiContinuePresetModel';
import { PreferencesFake, tick, withBrowser } from '@/services/preferencesTestFake';
import { MAX_QUERY_RETRIES } from '@/queries/contract';

const isGet = (c: { method: string; path: string }) =>
  c.method === 'GET' && c.path.endsWith('/settings/ai-continue-template');
const isPut = (c: { method: string; path: string }) =>
  c.method === 'PUT' && c.path.endsWith('/settings/ai-continue-template');
const serverTemplate = (fake: {
  docs: Array<{ family: string; body: unknown; revision: number }>;
}) => fake.docs.find((d) => d.family === 'ai-continue-template');

/** Reads go through Query and retry 5xx (contract.ts), so a one-shot failure
 *  is consumed by the first attempt — arm one per attempt to fail them all. */
const failEveryAttempt = (
  fake: PreferencesFake,
  match: (c: { method: string; path: string }) => boolean,
): void => {
  for (let i = 0; i <= MAX_QUERY_RETRIES; i++) fake.failNext(match, 500);
};

/** Reads retry with real delays, so a settled read is not instant anymore. */
const until = async (cond: () => boolean): Promise<void> => {
  for (let i = 0; i < 240 && !cond(); i++) await new Promise((resolve) => setTimeout(resolve, 25));
  if (!cond()) throw new Error('timed out waiting for the entry to settle');
};

test('a second browser hydrates the saved template and mirrors it for other readers', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    fake.seed('ai-continue-template', { template: 'Saved elsewhere {lyrics}' });
    const { template } = aiContinueState();
    assert.equal(template.getSnapshot().value, DEFAULT_TEMPLATE);
    await template.hydrate();
    assert.equal(template.getSnapshot().value, 'Saved elsewhere {lyrics}');
    assert.equal(loadTemplate(), 'Saved elsewhere {lyrics}');
  });
});

test('an edit made while the first read is slow is not overwritten by it, and saves at the read revision', async () => {
  await withBrowser(async (fake, storage) => {
    _resetAiContinueStateForTests();
    storage.setItem(TEMPLATE_KEY, 'Base {lyrics}');
    fake.seed('ai-continue-template', { template: 'Base {lyrics}' });
    const release = fake.hold(isGet);
    const { template } = aiContinueState();
    const hydrating = template.hydrate();
    await tick();
    template.edit('Mine {lyrics}');
    release();
    await hydrating;
    await template.settled();
    assert.equal(template.getSnapshot().value, 'Mine {lyrics}');
    assert.equal(template.getSnapshot().status, 'idle');
    assert.equal(storage.getItem(TEMPLATE_KEY), 'Mine {lyrics}');
    assert.equal(serverTemplate(fake)!.body.template, 'Mine {lyrics}');
    assert.equal(serverTemplate(fake)!.revision, 2);
  });
});

test('an edit of a stale copy is not sent over a newer server value; the user chooses', async () => {
  await withBrowser(async (fake, storage) => {
    _resetAiContinueStateForTests();
    storage.setItem(TEMPLATE_KEY, 'Old {lyrics}');
    fake.seed('ai-continue-template', { template: 'Newer {lyrics}' });
    const release = fake.hold(isGet);
    const { template } = aiContinueState();
    const hydrating = template.hydrate();
    await tick();
    template.edit('Mine {lyrics}');
    release();
    await hydrating;
    await template.settled();
    assert.equal(template.getSnapshot().status, 'conflict');
    assert.equal(template.getSnapshot().serverValue, 'Newer {lyrics}');
    assert.equal(fake.count('PUT'), 0);
    assert.equal(storage.getItem(TEMPLATE_KEY), 'Mine {lyrics}');
    template.useServer();
    assert.equal(template.getSnapshot().value, 'Newer {lyrics}');
    assert.equal(storage.getItem(TEMPLATE_KEY), 'Newer {lyrics}');
  });
});

test('fast edits are saved in order and coalesced: the last one wins, revisions only move forward', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    fake.seed('ai-continue-template', { template: 'v0' });
    const { template } = aiContinueState();
    await template.hydrate();
    const release = fake.hold(isPut);
    template.edit('a');
    await tick();
    template.edit('b');
    template.edit('c');
    release();
    await template.settled();
    assert.deepEqual(
      fake.calls.filter(isPut).map((c) => c.body.body.template),
      ['a', 'c'],
    );
    assert.deepEqual(
      fake.calls.filter(isPut).map((c) => c.body.expectedRevision),
      [1, 2],
    );
    assert.equal(serverTemplate(fake)!.body.template, 'c');
    assert.equal(template.getSnapshot().status, 'idle');
  });
});

test('a 409 pauses saving until reapply; edits made meanwhile are kept and sent then', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    const doc = fake.seed('ai-continue-template', { template: 'v0' });
    const { template } = aiContinueState();
    await template.hydrate();
    fake.touch(doc.id, { template: 'theirs' });
    template.edit('mine');
    await template.settled();
    assert.equal(template.getSnapshot().status, 'conflict');
    assert.equal(template.getSnapshot().serverValue, 'theirs');

    template.edit('mine, edited');
    await template.settled();
    assert.equal(fake.count('PUT'), 1);

    await template.reapply();
    assert.equal(template.getSnapshot().status, 'idle');
    assert.equal(serverTemplate(fake)!.body.template, 'mine, edited');
    assert.equal(fake.calls.filter(isPut).at(-1)!.body.expectedRevision, 2);
  });
});

test('presets: a failed create keeps its label and value; a failed delete stays listed; import collisions wait', async () => {
  await withBrowser(async (fake, storage) => {
    _resetAiContinueStateForTests();
    fake.seed('ai-continue-style', { label: 'Jazz', value: 'more swing' });
    storage.setItem(
      USER_STYLE_KEY,
      JSON.stringify([{ id: 'u1', label: 'Jazz', value: 'less swing' }]),
    );
    const { style } = aiContinueState();
    await style.load();
    assert.equal(style.getSnapshot().importConflicts.length, 1);

    fake.failNext(
      (c) => c.method === 'POST' && c.path === '/api/preferences/presets/ai-continue-style',
    );
    await style.create({ label: 'Calm', value: 'slow down' });
    const failed = style.getSnapshot().entries.find((e) => e.body.label === 'Calm')!;
    assert.equal(failed.status, 'failed');
    assert.equal(failed.body.value, 'slow down');

    const saved = style.getSnapshot().entries.find((e) => e.body.label === 'Jazz')!;
    fake.failNext((c) => c.method === 'DELETE');
    await style.remove(saved.key);
    const still = style.getSnapshot().entries.find((e) => e.key === saved.key)!;
    assert.equal(still.status, 'failed');
    assert.match(still.error!, /Delete failed/);
    await style.reapply(saved.key);
    assert.equal(
      style.getSnapshot().entries.some((e) => e.key === saved.key),
      false,
    );
  });
});

test('a failed save never resends an older value over a newer edit, and waits for retry', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    fake.seed('ai-continue-template', { template: 'base' });
    const { template } = aiContinueState();
    await template.hydrate();
    fake.failNext(isPut, 500);
    const release = fake.hold(isPut);
    template.edit('older');
    await tick();
    template.edit('latest');
    release();
    await template.settled();
    assert.deepEqual(
      fake.calls.filter(isPut).map((c) => c.body.body.template),
      ['older'],
    );
    assert.equal(template.getSnapshot().status, 'failed');
    assert.equal(template.getSnapshot().value, 'latest');
    assert.equal(serverTemplate(fake)!.body.template, 'base');

    await template.reapply();
    assert.equal(template.getSnapshot().status, 'idle');
    assert.equal(serverTemplate(fake)!.body.template, 'latest');
  });
});

test('a 409 pauses saving even when reading the current value back fails', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    const doc = fake.seed('ai-continue-template', { template: 'base' });
    const { template } = aiContinueState();
    await template.hydrate();
    fake.touch(doc.id, { template: 'theirs' });
    failEveryAttempt(fake, (c) => isGet(c));
    template.edit('mine');
    await template.settled();
    assert.equal(template.getSnapshot().status, 'conflict');
    assert.equal(template.getSnapshot().serverValue, null);
    template.edit('mine 2');
    await template.settled();
    assert.equal(fake.count('PUT'), 1);
    assert.equal(serverTemplate(fake)!.body.template, 'theirs');
  });
});

test('presets: a conflict whose read-back fails is not taken as a deletion; reapply refreshes first', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    const d = fake.seed('ai-continue-style', { label: 'One', value: 'base' });
    const { style } = aiContinueState();
    await style.load();
    fake.touch(d.id, { label: 'One', value: 'theirs' });
    failEveryAttempt(fake, (c) => c.method === 'GET' && c.path.includes('/presets/'));
    style.update(d.id, { label: 'One', value: 'mine' });
    await until(
      () => style.getSnapshot().entries.find((x) => x.key === d.id)?.status === 'conflict',
    );
    const e = style.getSnapshot().entries.find((x) => x.key === d.id)!;
    assert.equal(e.status, 'conflict');
    assert.equal(e.serverKnown, false);
    assert.equal(e.id, d.id);
    assert.doesNotMatch(e.error!, /deleted/);

    await style.reapply(d.id);
    assert.equal(fake.docs.filter((x) => x.family === 'ai-continue-style').length, 1);
    assert.equal((fake.docs[0]!.body as { value: string }).value, 'mine');
    assert.equal(style.getSnapshot().entries.find((x) => x.key === d.id)!.status, 'saved');
  });
});

test('presets: a pending delete whose conflict read-back fails is not dropped until the server confirms', async () => {
  await withBrowser(async (fake) => {
    _resetAiContinueStateForTests();
    const d = fake.seed('ai-continue-style', { label: 'One', value: 'base' });
    const { style } = aiContinueState();
    await style.load();
    fake.touch(d.id, { label: 'One', value: 'theirs' });
    failEveryAttempt(fake, (c) => c.method === 'GET' && c.path.includes('/presets/'));
    await style.remove(d.id);
    // Reapply while the server still cannot be read: nothing is decided.
    failEveryAttempt(fake, (c) => c.method === 'GET' && c.path.includes('/presets/'));
    await style.reapply(d.id);
    assert.equal(
      style.getSnapshot().entries.some((x) => x.key === d.id),
      true,
    );
    assert.equal(fake.docs.length, 1);
    // Once it can be read, the delete goes through at the current revision.
    await style.reapply(d.id);
    assert.equal(
      style.getSnapshot().entries.some((x) => x.key === d.id),
      false,
    );
    assert.equal(fake.docs.length, 0);
  });
});
