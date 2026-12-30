import test from 'node:test';
import assert from 'node:assert/strict';
import Database from 'better-sqlite3';
import { CREATE_STYLE_PRESET, AI_CONTINUE_STYLE_PRESET, HEARTMULA_COVER_PRESET, PRESET_FAMILIES } from './kinds.js';
import { WorkflowError } from '../workflows/workflowJobs.js';
import { TypedDocuments, WorkflowDocuments, type TypedDocumentKind } from '../workflows/revisions.js';
import { getSingleton, importPreset, importSingleton, LOCAL_OWNER, upsertSingleton } from './presets.js';
import { aiContinuePresetBodySchema, aiContinueTemplateBodySchema, type AiContinuePresetBody, type AiContinueTemplateBody } from '../../contracts/preferences.js';

const uniq = (() => { let n = 0; return () => `t.preset-test-${process.pid}-${n++}`; })();
const uniqSingleton = (() => { let n = 0; return () => `t.singleton-test-${process.pid}-${n++}`; })();

function presetStore(): TypedDocuments<AiContinuePresetBody> {
  const db = new Database(':memory:');
  const def: TypedDocumentKind<AiContinuePresetBody> = {
    kind: uniq(), scope: 'installation', schemaVersion: 1, schema: aiContinuePresetBodySchema,
  };
  return new TypedDocuments(new WorkflowDocuments(db), db, def);
}
function singletonStore(): TypedDocuments<AiContinueTemplateBody> {
  const db = new Database(':memory:');
  const def: TypedDocumentKind<AiContinueTemplateBody> = {
    kind: uniqSingleton(), scope: 'installation', schemaVersion: 1, schema: aiContinueTemplateBodySchema,
  };
  return new TypedDocuments(new WorkflowDocuments(db), db, def);
}
const nameOf = (b: AiContinuePresetBody) => b.label;
const preset = (label: string, value: string = 'v1'): AiContinuePresetBody =>
  ({ label, value });

test('importPreset: a fresh name imports; retrying the same source is a no-op, not a duplicate', () => {
  const td = presetStore();
  const item = { storageKey: 'k', sourceHash: 'sha256:a', body: preset('Light touch') };
  const first = importPreset(td, nameOf, item);
  assert.equal(first.outcome, 'imported');
  const again = importPreset(td, nameOf, item);
  assert.equal(again.outcome, 'unchanged');
  assert.equal(again.documentId, first.documentId);
  assert.equal(td.list(LOCAL_OWNER).length, 1);
});

test('importPreset: same name, different content refuses without a resolution; nothing is written', () => {
  const td = presetStore();
  importPreset(td, nameOf, { storageKey: 'k1', sourceHash: 'sha256:a', body: preset('Light touch', '0.5') });
  const conflict = importPreset(td, nameOf, { storageKey: 'k2', sourceHash: 'sha256:b', body: preset('Light touch', '0.9') });
  assert.equal(conflict.outcome, 'name-conflict');
  assert.equal(td.list(LOCAL_OWNER).length, 1);
  assert.equal(td.list(LOCAL_OWNER)[0]!.body.value, '0.5');
});

test('importPreset: resolution "replace" updates the existing document in place', () => {
  const td = presetStore();
  const original = importPreset(td, nameOf, { storageKey: 'k1', sourceHash: 'sha256:a', body: preset('Light touch', '0.5') });
  const replaced = importPreset(td, nameOf, {
    storageKey: 'k2', sourceHash: 'sha256:b', body: preset('Light touch', '0.9'), resolution: 'replace',
  });
  assert.equal(replaced.outcome, 'replaced');
  assert.equal(replaced.documentId, original.documentId);
  assert.equal(td.list(LOCAL_OWNER).length, 1);
  assert.equal(td.list(LOCAL_OWNER)[0]!.body.value, '0.9');
});

test('importPreset: resolution "keep-both" imports a second document under the same name', () => {
  const td = presetStore();
  importPreset(td, nameOf, { storageKey: 'k1', sourceHash: 'sha256:a', body: preset('Light touch', '0.5') });
  const kept = importPreset(td, nameOf, {
    storageKey: 'k2', sourceHash: 'sha256:b', body: preset('Light touch', '0.9'), resolution: 'keep-both',
  });
  assert.equal(kept.outcome, 'imported');
  assert.equal(td.list(LOCAL_OWNER).length, 2);
  assert.deepEqual(td.list(LOCAL_OWNER).map(d => d.body.value).sort(), ['0.5', '0.9']);
});

test('importPreset: a credential-free body that fails its own schema is refused before anything is written', () => {
  const td = presetStore();
  assert.throws(() => importPreset(td, nameOf, { storageKey: 'k', sourceHash: 'sha256:a', body: { name: 'x' } }), WorkflowError);
  assert.deepEqual(td.list(LOCAL_OWNER), []);
});

test('singleton: create on first write, update by revision after; a stale expectedRevision 409s', () => {
  const td = singletonStore();
  assert.equal(getSingleton(td), null);
  const created = upsertSingleton(td, undefined, { template: 'v1' });
  assert.equal(created.revision, 1);
  const updated = upsertSingleton(td, 1, { template: 'v2' });
  assert.equal(updated.revision, 2);
  assert.equal(getSingleton(td)!.body.template, 'v2');
  assert.throws(() => upsertSingleton(td, 1, { template: 'stale' }), (err: unknown) => err instanceof WorkflowError && err.status === 409);
});

test('singleton import: identical content is a no-op; different content needs resolution "replace"', () => {
  const td = singletonStore();
  const first = importSingleton(td, { storageKey: 'hs-ai-continue-template', sourceHash: 'sha256:a', body: { template: 'v1' } });
  assert.equal(first.outcome, 'imported');
  const same = importSingleton(td, { storageKey: 'hs-ai-continue-template', sourceHash: 'sha256:a', body: { template: 'v1' } });
  assert.equal(same.outcome, 'unchanged');
  const conflict = importSingleton(td, { storageKey: 'hs-ai-continue-template', sourceHash: 'sha256:b', body: { template: 'v2' } });
  assert.equal(conflict.outcome, 'name-conflict');
  assert.equal(getSingleton(td)!.body.template, 'v1');
  const replaced = importSingleton(td, {
    storageKey: 'hs-ai-continue-template', sourceHash: 'sha256:b', body: { template: 'v2' }, resolution: 'replace',
  });
  assert.equal(replaced.outcome, 'replaced');
  assert.equal(getSingleton(td)!.body.template, 'v2');
});


test('Create style presets stay separate from AI continuation and support edits and deletion', () => {
  const db = new Database(':memory:');
  const docs = new WorkflowDocuments(db);
  const create = new TypedDocuments(docs, db, CREATE_STYLE_PRESET);
  const continuation = new TypedDocuments(docs, db, AI_CONTINUE_STYLE_PRESET);
  const saved = create.create(LOCAL_OWNER, preset('Evening', 'soft piano'), { origin: 'client' });
  assert.equal(continuation.list(LOCAL_OWNER).length, 0);
  const renamed = create.update(saved.id, LOCAL_OWNER, saved.revision, preset('Night', 'soft piano'), { origin: 'client' });
  const overwritten = create.update(renamed.id, LOCAL_OWNER, renamed.revision, preset('Night', 'brushed drums'), { origin: 'client' });
  assert.deepEqual(create.list(LOCAL_OWNER).map(d => d.body), [preset('Night', 'brushed drums')]);
  create.remove(overwritten.id, LOCAL_OWNER, overwritten.revision);
  assert.equal(create.list(LOCAL_OWNER).length, 0);
});

test('HeartMuLa covers keep four validated fields in a separate preset family', () => {
  const db = new Database(':memory:');
  const docs = new WorkflowDocuments(db);
  const covers = new TypedDocuments(docs, db, HEARTMULA_COVER_PRESET);
  const styles = new TypedDocuments(docs, db, CREATE_STYLE_PRESET);
  const tags = { label: 'Warm', topic: '', genre: 'folk', instrument: '', mood: 'calm' };
  const saved = covers.create(LOCAL_OWNER, tags, { origin: 'client' });
  assert.deepEqual(covers.list(LOCAL_OWNER)[0]!.body, tags);
  assert.equal(styles.list(LOCAL_OWNER).length, 0);
  assert.equal(PRESET_FAMILIES['heartmula-cover'].def.kind, HEARTMULA_COVER_PRESET.kind);
  const updated = covers.update(saved.id, LOCAL_OWNER, saved.revision, { ...tags, genre: '', instrument: 'piano' }, { origin: 'client' });
  assert.equal(updated.body.genre, '');
  for (const bad of [{ ...tags, genre: '', mood: '' }, { ...tags, topic: 'x'.repeat(513) }, { ...tags, mood: 'bad;tag' }, { ...tags, mood: '[bad]' }, { ...tags, mood: 'bad\n' }]) {
    assert.throws(() => covers.create(LOCAL_OWNER, bad, { origin: 'client' }), WorkflowError);
  }
  assert.equal(covers.list(LOCAL_OWNER).length, 1);
});
