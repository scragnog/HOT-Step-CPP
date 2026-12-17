import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  confirmDeleteEntity,
  confirmDeleteMany,
  confirmDiscardChanges,
  confirmOverwritePreset,
  confirmResetQueue,
  joinList,
} from './confirmations';

test('joinList reads as a sentence', () => {
  assert.equal(joinList([]), '');
  assert.equal(joinList(['folders']), 'folders');
  assert.equal(joinList(['folders', 'checkpoints']), 'folders and checkpoints');
  assert.equal(joinList(['folders', 'checkpoints', 'logs']), 'folders, checkpoints and logs');
});

test('a named delete names the thing and says it is permanent', () => {
  const req = confirmDeleteEntity({
    entity: 'run',
    name: 'ladder-07',
    consequences: ['the run folder'],
  });
  assert.equal(req.title, 'Delete run "ladder-07"?');
  assert.match(req.message, /The run folder/);
  assert.match(req.message, /cannot be undone/);
  assert.equal(req.confirmLabel, 'Delete');
  assert.equal(req.danger, true);
});

test('an unnamed delete reads as "this <entity>"', () => {
  assert.equal(confirmDeleteEntity({ entity: 'profile' }).title, 'Delete this profile?');
});

test('bulk delete counts and labels the button', () => {
  const req = confirmDeleteMany({ entityPlural: 'songs', count: 3 });
  assert.equal(req.title, 'Delete 3 songs?');
  assert.equal(req.confirmLabel, 'Delete 3');
});

test('discard and overwrite promise the loss, not the action', () => {
  assert.match(confirmDiscardChanges({ what: 'prompt' }).title, /Discard prompt\?/);
  assert.match(
    confirmOverwritePreset({ name: 'yue2-mix' }).title,
    /Replace the preset "yue2-mix"\?/,
  );
});

test('reset queue pluralises', () => {
  assert.match(confirmResetQueue({ count: 1 }).message, /^1 active and pending generation will/);
  assert.match(confirmResetQueue({ count: 4 }).message, /^4 active and pending generations will/);
});

test('callers can supply translated copy', () => {
  const req = confirmDeleteEntity({ entity: 'run', title: 'Run löschen?', message: 'Endgültig.' });
  assert.equal(req.title, 'Run löschen?');
  assert.equal(req.message, 'Endgültig.');
});
