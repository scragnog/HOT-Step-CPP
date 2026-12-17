import assert from 'node:assert/strict';
import { test } from 'node:test';
import { askText, confirmAction, useConfirmStore } from './confirmStore';

const state = () => useConfirmStore.getState();

test('askText resolves the typed value and closes the dialog', async () => {
  const answer = askText({ title: 'Name this preset', label: 'Name' });
  const pending = state().pending;
  assert.equal(pending?.kind, 'prompt');
  assert.equal(pending?.title, 'Name this preset');
  state().answer('slow-burn');
  assert.equal(await answer, 'slow-burn');
  assert.equal(state().pending, null);
});

test('cancelling a prompt answers null, the same as window.prompt', async () => {
  const answer = askText({ title: 'Image URL' });
  state().answer(null);
  assert.equal(await answer, null);
});

test('a newer prompt replaces the older one and answers it null', async () => {
  const first = askText({ title: 'First' });
  const second = askText({ title: 'Second', defaultValue: 'two' });
  assert.equal(await first, null);
  assert.equal(state().pending?.kind, 'prompt');
  assert.equal(state().pending?.id !== undefined, true);
  state().answer('done');
  assert.equal(await second, 'done');
});

test('confirm and prompt cannot answer each other', async () => {
  const confirm = confirmAction({ title: 'Delete this?', message: 'Gone forever.' });
  state().answer('not a confirm');
  assert.equal(state().pending?.kind, 'confirm');
  state().settle(false);
  assert.equal(await confirm, false);

  const prompt = askText({ title: 'Name' });
  state().settle(true);
  assert.equal(state().pending?.kind, 'prompt');
  state().answer(null);
  assert.equal(await prompt, null);
});

test('a confirm displaced by a prompt answers false', async () => {
  const confirm = confirmAction({ title: 'Delete this?', message: 'Gone forever.' });
  const prompt = askText({ title: 'Name' });
  assert.equal(await confirm, false);
  state().answer('x');
  assert.equal(await prompt, 'x');
});
