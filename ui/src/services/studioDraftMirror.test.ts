// studioDraftMirror.test.ts — revisioned draft mirroring with a fake API.
//   (cd ui && node --import ../server/node_modules/tsx/dist/loader.mjs --test src/services/studioDraftMirror.test.ts)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import type { StudioDraftBody } from '../../../server/src/contracts/studioDrafts';
import { createDraftMirror, type DraftPointer } from './studioDraftMirror';

const conflict = Object.assign(new Error('Document changed elsewhere'), { status: 409 });

function harness(failNext?: (call: string) => Error | null, initialPointer: DraftPointer | null = null) {
  const docs = new Map<string, { revision: number; body: StudioDraftBody }>();
  const calls: string[] = [];
  let pointer = initialPointer;
  let error = '';
  let next = 0;
  const api = {
    async create(body: StudioDraftBody) {
      calls.push('create');
      const failure = failNext?.('create'); if (failure) throw failure;
      const id = `d${++next}`;
      docs.set(id, { revision: 1, body: structuredClone(body) });
      return { document: { id, revision: 1, body } };
    },
    async update(id: string, expectedRevision: number, body: StudioDraftBody) {
      calls.push(`update ${id}@${expectedRevision}`);
      const failure = failNext?.('update'); if (failure) throw failure;
      const doc = docs.get(id)!;
      if (doc.revision !== expectedRevision) throw conflict;
      doc.revision += 1; doc.body = structuredClone(body);
      return { document: { id, revision: doc.revision, body } };
    },
    async remove(id: string, expectedRevision: number) {
      if (docs.get(id)?.revision !== expectedRevision) throw conflict;
      docs.delete(id);
      return { removed: true };
    },
  };
  const store = { read: () => pointer, write: (v: DraftPointer | null) => { pointer = v; } };
  const mirror = createDraftMirror({ api: api as never, pointer: store, onError: m => { error = m; } });
  /** Another editor (a second tab) on the same browser pointer and server. */
  const another = () => {
    let own = '';
    return { mirror: createDraftMirror({ api: api as never, pointer: store, onError: m => { own = m; } }), error: () => own };
  };
  return { mirror, docs, calls, another, pointer: () => pointer, error: () => error };
}

const body = (fields: Record<string, unknown>): StudioDraftBody => ({ studio: 'create', fields });

const cover = (title: string): StudioDraftBody => ({ studio: 'cover', fields: { 'cover-studio-songTitle': title } });

test('New cover detaches the autosave and drops pending writes for the previous cover', async () => {
  const h = harness();
  await h.mirror.save(cover('First'));
  const saving = h.mirror.save(cover('First, revised'));
  void h.mirror.save(cover('First, queued'));
  h.mirror.detach();
  await saving;
  assert.equal(h.pointer(), null);
  assert.deepEqual(h.docs.get('d1')?.body, cover('First, revised'));
  await h.mirror.save(cover('Second'));
  assert.deepEqual(h.calls, ['create', 'update d1@1', 'create']);
  assert.deepEqual(h.docs.get('d2')?.body, cover('Second'));
});

test('New cover detaches the named save and keeps its unsaved edits out of the server', async () => {
  const h = harness();
  await h.mirror.saveNamed(cover('First'), 'First named cover');
  await h.mirror.save(cover('First, unsaved'));
  h.mirror.detach();
  assert.equal(h.pointer(), null);
  assert.equal(h.another().mirror.namedDraft(), null);
  assert.equal(await h.mirror.saveNamed(cover('Second')), false);
  await h.mirror.save(cover('Second'));
  assert.equal(h.docs.get('d1')?.body.fields['cover-studio-draftName'], 'First named cover');
  assert.deepEqual(h.docs.get('d2')?.body, cover('Second'));
  assert.equal(h.docs.size, 2);
});

test('renaming the loaded cover updates its Save target and keeps the working edits', async () => {
  const h = harness();
  await h.mirror.saveNamed(cover('First'), 'Original');
  await h.mirror.save(cover('First, revised'));
  await h.mirror.rename({ id: 'd1', ...h.docs.get('d1')! } as never, 'Renamed');
  assert.equal(h.mirror.namedDraft()?.name, 'Renamed');
  assert.equal(await h.mirror.saveNamed(cover('First, revised')), true);
  assert.equal(h.docs.get('d1')?.body.fields['cover-studio-draftName'], 'Renamed');
  assert.equal(h.docs.get('d1')?.body.fields['cover-studio-songTitle'], 'First, revised');
  assert.equal(h.calls.at(-1), 'update d1@2');
});

test('deleting a loaded cover detaches it and keeps the current form available for a new save', async () => {
  const h = harness();
  await h.mirror.saveNamed(cover('First'), 'Original');
  await h.mirror.save(cover('First, revised'));
  await h.mirror.remove({ id: 'd1', ...h.docs.get('d1')! } as never, () => cover('First, revised'));
  assert.equal(h.pointer(), null);
  assert.equal(h.mirror.namedDraft(), null);
  await h.mirror.save(cover('First, revised'));
  assert.equal(h.docs.size, 0);
  await h.mirror.save(cover('Second'));
  assert.deepEqual(h.docs.get('d2')?.body, cover('Second'));
});

test('first save creates, later saves update with the expected revision, unchanged bodies are skipped', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'a', 'hs-bpm': 0, 'hs-instrumental': false }));
  await h.mirror.save(body({ 'hs-caption': 'a', 'hs-bpm': 0, 'hs-instrumental': false }));
  await h.mirror.save(body({ 'hs-caption': 'b', 'hs-bpm': 0, 'hs-instrumental': false }));
  assert.deepEqual(h.calls, ['create', 'update d1@1']);
  // Resumed draft: false and zero survive exactly.
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': 'b', 'hs-bpm': 0, 'hs-instrumental': false });
  assert.equal(h.pointer()!.revision, 2);
  assert.equal(h.error(), '');
});

test('a conflict keeps both: the other writer keeps its draft, this edit becomes a new one', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'mine' }));
  // A headless caller writes the same draft.
  h.docs.get('d1')!.revision = 5; h.docs.get('d1')!.body = body({ 'hs-caption': 'theirs' });
  await h.mirror.save(body({ 'hs-caption': 'mine, edited' }));
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': 'theirs' });
  assert.deepEqual(h.docs.get('d2')!.body.fields, { 'hs-caption': 'mine, edited' });
  assert.equal(h.pointer()!.id, 'd2');
  assert.match(h.error(), /new draft/);
});

test('two editors sharing one browser pointer never overwrite each other', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'start' }));
  // Two tabs open from the same pointer (d1 at revision 1).
  const tabA = h.another(), tabB = h.another();
  await tabA.mirror.save(body({ 'hs-caption': 'A' }));
  assert.equal(h.pointer()!.revision, 2);
  // B still holds the form it opened with; the shared pointer must not lend it A's revision.
  await tabB.mirror.save(body({ 'hs-caption': 'B' }));
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': 'A' });
  assert.deepEqual(h.docs.get('d2')!.body.fields, { 'hs-caption': 'B' });
  assert.ok(h.calls.includes('update d1@1'));
  assert.match(tabB.error(), /new draft/);
});

test('loading a draft adopts it and drops the old form queued and in-flight saves', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'old' }));
  const other = { id: 'd9', revision: 4, body: body({ 'hs-caption': 'loaded' }) };
  h.docs.set('d9', { revision: 4, body: other.body });
  const inFlight = h.mirror.save(body({ 'hs-caption': 'old, edited' }));
  void h.mirror.save(body({ 'hs-caption': 'old, edited again' }));
  assert.equal(h.mirror.unsaved(body({ 'hs-caption': 'old, edited again' })), true);
  h.mirror.adopt(other as never);
  await inFlight;
  assert.deepEqual(h.pointer(), { id: 'd9', revision: 4, saved: JSON.stringify(other.body) });
  assert.equal(h.mirror.unsaved(other.body), false);
  // The loaded form saves into the loaded draft at its revision.
  await h.mirror.save(body({ 'hs-caption': 'loaded, edited' }));
  assert.deepEqual(h.docs.get('d9')!.body.fields, { 'hs-caption': 'loaded, edited' });
  assert.equal(h.calls.at(-1), 'update d9@4');
});

test('a failed save shows an error, keeps the pointer and retries with the next edit', async () => {
  let fail = true;
  const h = harness(call => call === 'update' && fail ? Object.assign(new Error('offline'), { status: 503 }) : null);
  await h.mirror.save(body({ 'hs-caption': 'a' }));
  await h.mirror.save(body({ 'hs-caption': 'b' }));
  assert.match(h.error(), /Draft not saved: offline/);
  assert.equal(h.pointer()!.revision, 1);
  fail = false;
  await h.mirror.save(body({ 'hs-caption': 'c' }));
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': 'c' });
  assert.equal(h.error(), '');
});

test('edits made while a save is in flight are written last, once', async () => {
  const h = harness();
  const first = h.mirror.save(body({ 'hs-caption': '1' }));
  void h.mirror.save(body({ 'hs-caption': '2' }));
  void h.mirror.save(body({ 'hs-caption': '3' }));
  await first;
  assert.deepEqual(h.calls, ['create', 'update d1@1']);
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': '3' });
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(r => { resolve = r; });
  return { promise, resolve };
}
const doc = (id: string, revision: number, fields: Record<string, unknown>) => ({ document: { id, revision, body: body(fields) } as never, sourceError: null });

test('loading and editing a named draft leaves its saved document alone until Save', async () => {
  const h = harness();
  const saved = doc('named', 1, { 'hs-draftName': 'First take', 'hs-caption': 'original' });
  h.docs.set('named', { revision: 1, body: saved.document.body });
  let form = body({});
  assert.equal(await h.mirror.load('named', {
    get: async () => saved, current: () => form, confirm: () => true, apply: draft => { form = draft; },
  }), true);
  await h.mirror.save(form);
  assert.deepEqual(h.calls, [], 'opening the draft does not autosave it');

  form = body({ ...form.fields, 'hs-caption': 'edited' });
  await h.mirror.save(form);
  assert.equal(h.docs.get('named')!.body.fields['hs-caption'], 'original');
  assert.deepEqual(h.docs.get('d1')!.body.fields, { 'hs-caption': 'edited' });
  form = body({ 'hs-caption': 'edited again' });
  await h.mirror.save(form);
  assert.deepEqual(h.calls, ['create', 'update d1@1']);
  assert.equal(h.mirror.unsaved(form), false);
  assert.equal(h.mirror.namedDraft()?.name, 'First take');
  assert.equal(await h.mirror.saveNamed(form), true);
  assert.equal(h.mirror.namedDraft()?.saved, JSON.stringify(form));
  assert.deepEqual(h.docs.get('named'), { revision: 2,
    body: body({ 'hs-caption': 'edited again', 'hs-draftName': 'First take' }) });
  assert.equal(await h.mirror.saveNamed(form), false);
});

test('Save as loads the new snapshot and preserves both named copies on later edits', async () => {
  const h = harness();
  const saved = doc('named', 1, { 'hs-draftName': 'First take', 'hs-caption': 'original' });
  h.docs.set('named', { revision: 1, body: saved.document.body });
  h.mirror.adopt(saved.document);
  const copy = body({ 'hs-caption': 'copy' });
  assert.equal(await h.mirror.saveNamed(copy, ' Second take '), true);
  assert.equal(h.mirror.namedDraft()?.name, 'Second take');
  assert.equal(h.mirror.unsaved(copy), false);
  const reopened = h.another().mirror;
  assert.equal(reopened.namedDraft()?.name, 'Second take');
  await reopened.save(body({ 'hs-caption': 'working copy' }));
  assert.equal(h.docs.get('named')!.body.fields['hs-caption'], 'original');
  assert.equal(h.docs.get('d1')!.body.fields['hs-caption'], 'copy');
  assert.deepEqual(h.docs.get('d2')!.body.fields, { 'hs-caption': 'working copy' });
});

test('a named draft in a legacy browser pointer is protected at startup', async () => {
  const original = body({ 'hs-draftName': 'First take', 'hs-caption': 'original' });
  const h = harness(undefined, { id: 'named', revision: 1, saved: JSON.stringify(original) });
  h.docs.set('named', { revision: 1, body: original });
  await h.mirror.save(body({ 'hs-caption': 'edited' }));
  assert.deepEqual(h.calls, ['create']);
  assert.equal(h.mirror.namedDraft()?.name, 'First take');
  // Explicit Save also needs the revision the editor opened with.
  h.docs.get('named')!.revision = 2;
  assert.equal(await h.mirror.saveNamed(body({ 'hs-caption': 'edited' })), false);
  assert.equal(h.docs.get('named')!.body.fields['hs-caption'], 'original');
  assert.match(h.error(), /changed elsewhere/);
});

test('normalizing the form on load does not create an autosave for an older named draft', async () => {
  const h = harness();
  h.mirror.adopt(doc('named', 1, { 'hs-draftName': 'First take', 'hs-caption': 'original' }).document);
  const restored = body({ 'hs-caption': 'original', 'hs-instrumental': false });
  h.mirror.captureLoadedForm(JSON.stringify(restored));
  await h.mirror.save(restored);
  assert.deepEqual(h.calls, []);
  assert.equal(h.mirror.namedDraft()?.saved, JSON.stringify(restored));
});

test('Save preserves omitted empty source fields in an older Cover draft', async () => {
  const h = harness();
  const fields = { 'cover-studio-draftName': 'Cover sketch', 'cover-studio-artistCaption': 'original' };
  const saved: StudioDraftBody = { studio: 'cover', fields };
  h.docs.set('cover', { revision: 1, body: saved });
  h.mirror.adopt({ id: 'cover', revision: 1, body: saved } as never);
  const edited: StudioDraftBody = { studio: 'cover',
    fields: { 'cover-studio-artistCaption': 'edited', 'cover-studio-sourceAssetId': '', 'cover-studio-sourceAudioUrl': null } };
  assert.equal(await h.mirror.saveNamed(edited), true);
  assert.deepEqual(h.docs.get('cover')!.body.fields, { ...fields, 'cover-studio-artistCaption': 'edited' });
});

test('load decides after the fetch: an edit made while the draft loads is protected', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'clean' }));
  let form = body({ 'hs-caption': 'clean' });
  const get = deferred<ReturnType<typeof doc>>();
  const applied: StudioDraftBody[] = [];
  const asked: string[] = [];
  const loading = h.mirror.load('d7', { get: () => get.promise, current: () => form,
    confirm: m => { asked.push(m); return false; }, apply: b => applied.push(b) });
  form = body({ 'hs-caption': 'typed while loading' });   // clean at selection, dirty when the GET lands
  get.resolve(doc('d7', 3, { 'hs-caption': 'saved draft' }));
  assert.equal(await loading, false);
  assert.equal(asked.length, 1);
  assert.deepEqual(applied, []);
  assert.equal(h.pointer()!.id, 'd1');
});

test('competing loads: the last one chosen wins, whatever order the fetches finish in', async () => {
  const h = harness();
  const first = deferred<ReturnType<typeof doc>>(), second = deferred<ReturnType<typeof doc>>();
  const applied: unknown[] = [];
  const hooks = (p: Promise<ReturnType<typeof doc>>) => ({ get: () => p, current: () => body({}), confirm: () => true,
    apply: (b: StudioDraftBody) => applied.push(b.fields['hs-caption']) });
  const a = h.mirror.load('dA', hooks(first.promise));
  const b = h.mirror.load('dB', hooks(second.promise));
  second.resolve(doc('dB', 2, { 'hs-caption': 'B' }));
  assert.equal(await b, true);
  first.resolve(doc('dA', 5, { 'hs-caption': 'A' }));
  assert.equal(await a, false);
  assert.deepEqual(applied, ['B']);
  assert.equal(h.pointer()!.id, 'dB');
});

test('a refused draft (wrong backend) changes nothing and says why', async () => {
  const h = harness();
  await h.mirror.save(body({ 'hs-caption': 'mine' }));
  const applied: unknown[] = [];
  const ok = await h.mirror.load('d5', { get: async () => doc('d5', 1, { 'hs-caption': 'mm3 draft' }),
    current: () => body({ 'hs-caption': 'mine' }), confirm: () => true, apply: b => applied.push(b),
    refuse: () => 'This draft was saved for MiniMax-Music3. Switch the backend to MiniMax-Music3 to load it.' });
  assert.equal(ok, false);
  assert.deepEqual(applied, []);
  assert.equal(h.pointer()!.id, 'd1');
  assert.match(h.error(), /saved for MiniMax-Music3/);
});


test('leaving an editor aborts its draft read and a late response cannot adopt or apply it', async () => {
  const h = harness();
  const held = deferred<ReturnType<typeof doc>>();
  let signal: AbortSignal | undefined;
  let applied = 0;
  const loading = h.mirror.load('old', {
    get: (_id, options) => { signal = options?.signal; return held.promise; },
    current: () => body({}), confirm: () => { throw new Error('Stale confirmation'); },
    apply: () => { applied++; },
  });
  h.mirror.cancelLoad();
  assert.equal(signal?.aborted, true);
  held.resolve(doc('old', 1, { 'hs-caption': 'Old' }));
  assert.equal(await loading, false);
  assert.equal(applied, 0);
  assert.equal(h.pointer(), null);
});

test('an empty answer to a save shows a readable error and the next edit recovers', async () => {
  const { studioDraftsApi } = await import('./studioDraftsApi');
  const realFetch = globalThis.fetch;
  let error = '', attempts = 0;
  globalThis.fetch = (async () => ++attempts === 1 ? new Response('', { status: 200 })
    : new Response(JSON.stringify({ document: { id: 'd1', revision: 1 } }), { status: 200 })) as typeof fetch;
  try {
    const mirror = createDraftMirror({ api: studioDraftsApi, pointer: { read: () => null, write: () => {} }, onError: m => { error = m; } });
    await mirror.save(body({ caption: 'first' }));
    assert.equal(error, 'Draft not saved: The server sent an empty response. Your edits stay in this browser.');
    await mirror.save(body({ caption: 'next' }));
    assert.equal(error, '');
    assert.equal(mirror.unsaved(body({ caption: 'next' })), false);
  } finally { globalThis.fetch = realFetch; }
});

const coverForm = (fields: Record<string, unknown>): StudioDraftBody => ({ studio: 'cover', fields });

test('a saved cover gets no copy from viewing or editing it; Save updates that record', async () => {
  const h = harness();
  const fields = { 'cover-studio-songTitle': 'Song', 'cover-studio-prepareStep': 'ready', 'cover-studio-buildMode': false };
  h.docs.set('named', { revision: 1, body: coverForm({ ...fields, 'cover-studio-draftName': 'Mine' }) });
  h.mirror.adopt({ id: 'named', ...h.docs.get('named')! } as never);
  const viewed = coverForm({ ...fields, 'cover-studio-prepareStep': 'structure', 'cover-studio-buildMode': true,
    'cover-studio-scoreSections': [] });
  await h.mirror.save(viewed);
  assert.equal(h.mirror.unsaved(viewed), false);
  assert.equal(await h.mirror.saveNamed(viewed), false, 'nothing to save');
  const edited = coverForm({ ...fields, 'cover-studio-songTitle': 'Renamed section' });
  await h.mirror.save(edited);
  assert.equal(h.mirror.unsaved(edited), true);
  assert.deepEqual(h.calls, []);
  assert.equal(await h.mirror.saveNamed(edited), true);
  assert.deepEqual(h.calls, ['update named@1']);
  assert.equal(h.docs.size, 1);
});

test('the first Save as of a new cover names its autosaved record, even with an autosave in flight', async () => {
  const h = harness();
  const autosaving = h.mirror.save(cover('First'));
  assert.equal(await h.mirror.saveNamed(cover('First'), 'Mine'), true);
  await autosaving;
  assert.deepEqual(h.calls, ['create', 'update d1@1']);
  assert.equal(h.docs.size, 1);
  assert.equal(h.mirror.namedDraft()?.name, 'Mine');
  assert.equal(h.mirror.unsaved(cover('First')), false);
  await h.mirror.save(cover('First, edited'));
  assert.equal(h.calls.length, 2);
  // Save as from a saved cover still makes a second one.
  assert.equal(await h.mirror.saveNamed(cover('First, edited'), 'Copy'), true);
  assert.equal(h.docs.size, 2);
});

test('loading a nameless cover does not write the normalized form back into it', async () => {
  const h = harness();
  h.mirror.adopt({ id: 'old', revision: 1, body: cover('Old') } as never);
  const restored = coverForm({ 'cover-studio-songTitle': 'Old', 'cover-studio-approvedSheet': null });
  h.mirror.captureLoadedForm(JSON.stringify(restored));
  await h.mirror.save(restored);
  assert.deepEqual(h.calls, []);
});
