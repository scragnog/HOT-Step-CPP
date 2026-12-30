import { test } from 'node:test';
import assert from 'node:assert/strict';
import { coverRefusal } from './coverCompatibility';
import { createDraftMirror } from '../../services/studioDraftMirror';
import type { StudioDraftBody } from '../../../../server/src/contracts/studioDrafts';

test('saved covers open between lead-sheet engines, but score-only covers require YuE2', () => {
  const engines = ['yue2', 'heartmula', 'flash', 'ace', 'sa3', 'minimax-m3'];
  for (const saved of engines) for (const active of engines) {
    const expected = saved === active || (engines.indexOf(saved) < 3 && engines.indexOf(active) < 3) ? '' : 'engine';
    assert.equal(coverRefusal(active, { backendId: saved, fields: {} }), expected, `${saved} -> ${active}`);
  }
  for (const active of ['heartmula', 'flash']) {
    assert.equal(coverRefusal(active, { backendId: 'yue2', fields: { 'cover-studio-sourceMode': 'musicxml' } }), 'musicxml');
  }
  assert.equal(coverRefusal('yue2', { backendId: 'yue2', fields: { 'cover-studio-sourceMode': 'musicxml' } }), '');
});

test('autosave, Save and Save as retain both engines and the YuE2 build', async () => {
  const documents = new Map<string, { id: string; revision: number; body: StudioDraftBody }>();
  let pointer: any = null;
  let sequence = 0;
  const api = {
    async create(body: StudioDraftBody) {
      const document = { id: String(++sequence), revision: 1, body: structuredClone(body) };
      documents.set(document.id, document);
      return { document };
    },
    async update(id: string, revision: number, body: StudioDraftBody) {
      assert.equal(documents.get(id)?.revision, revision);
      const document = { id, revision: revision + 1, body: structuredClone(body) };
      documents.set(id, document);
      return { document };
    },
    async remove() { return { removed: true }; },
  };
  const mirror = createDraftMirror({ api: api as never, pointer: { read: () => pointer, write: value => { pointer = value; } }, onError: message => { if (message) assert.fail(message); } });
  const first: StudioDraftBody = { studio: 'cover', backendId: 'yue2', fields: {
    'cover-studio-coverKeyShift': 4, 'cover-studio-flashKeyShift': 0,
    'cover-studio-heartmulaSeed': 37, 'cover-studio-buildSessionId': 'build-1',
  } };
  assert.equal(await mirror.saveNamed(first, 'Original'), true);
  const edited: StudioDraftBody = { ...first, backendId: 'flash', fields: { ...first.fields, 'cover-studio-flashKeyShift': -3, 'cover-studio-coverVocalLanguage': 'uk' } };
  await mirror.save(edited);
  assert.equal(documents.size, 1, 'a saved cover changes only on Save');
  assert.equal(await mirror.saveNamed(edited), true);
  assert.equal(await mirror.saveNamed(edited, 'Copy'), true);
  for (const id of ['1', '2']) {
    const fields = documents.get(id)!.body.fields;
    assert.equal(fields['cover-studio-coverKeyShift'], 4);
    assert.equal(fields['cover-studio-flashKeyShift'], -3);
    assert.equal(fields['cover-studio-coverVocalLanguage'], 'uk');
    assert.equal(fields['cover-studio-heartmulaSeed'], 37);
    assert.equal(fields['cover-studio-buildSessionId'], 'build-1');
  }
});
