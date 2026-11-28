// createContent.test.ts — request parity for resumed and applied Create drafts.
// Runs server code (studio drafts, intent normalization), so use the server's tsx:
//   (cd server && node --import tsx --test ../ui/src/components/create/createContent.test.ts)
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { StudioDrafts } from '../../../../server/src/services/studioDrafts/index.js';
import { WorkflowDocuments } from '../../../../server/src/services/workflows/revisions.js';
import { createTrainingCreateDraft, mirroredGenerationDraft } from '../../../../server/src/services/training/review/auditionDraft.js';
import { resolveGenerationIntent } from '../../../../server/src/services/generation/intent.js';
import type { BackendExtensionParam } from '../../../../server/src/services/backends/types.js';
import type { AuditionPreview, AuditionSideResult } from '../../../../server/src/services/training/types.js';
import { applyCreateDraft, createContentFromDraft, createContentParams, createDraftBackendRefusal, createYue2AdapterSelection, missingYue2AdapterFolder, createYue2Replay, liveBackendRefusal } from './createContent';
import { applyTrainingCreateDraft, type TrainingCreateDraftData } from './trainingCreateDraft';
import { createDraftMirror } from '@/services/studioDraftMirror';

// better-sqlite3 is a server dependency; resolve it from there.
const Database = createRequire(new URL('../../../../server/package.json', import.meta.url))('better-sqlite3') as typeof import('better-sqlite3');

// Create's mirrored keys at the form's defaults (CreatePanel).
const DEFAULTS = [
  { studio: 'create', backendId: 'ace-step', fields: {
    'hs-caption': '', 'hs-lyrics': '', 'hs-negative-prompt': '', 'hs-instrumental': false, 'hs-lora-trigger': '',
    'hs-beat-intro': false, 'hs-intro-bars': 2, 'hs-title': '', 'hs-artist': '', 'hs-subject': '', 'hs-bpm': 0,
    'hs-keyScale': '', 'hs-timeSignature': '', 'hs-duration': -1, 'hs-vocalLanguage': 'en', 'hs-vocalGender': '',
    'hs-sourceLatentUrl': '', 'hs-mm3CaptionSources': null, 'hs-yue2CaptionDataset': '',
    'hs-yue2CaptionSource:ds:dataset-1': { mode: 'track', selectedName: 'one' } } },
];

const preview = {
  previewId: 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa', datasetId: 'dataset', kind: 'ab',
  createdAt: '2026-01-01T00:00:00.000Z', seed: 73, caption: 'tagged caption',
  captionInput: 'plain caption', lyrics: 'lines', durationSec: 12, lmModel: 'lm',
  ditModel: 'dit', renderDitModel: 'render dit', vaeModel: 'vae', renderDitAdapter: 'dit adapter',
  renderSteps: 8, bpm: 120, keyscale: 'C', timesignature: '4',
  lmTemperature: 0.7, lmTopP: 0.8, lmCfgScale: 3, lmRepPenalty: 1.2,
} as AuditionPreview;
const base = { slot: 'base', lmAdapter: '', lmAdapterScale: 1, ok: true } as AuditionSideResult;
const adapter = { slot: 'adapter', lmAdapter: 'lm adapter', lmAdapterScale: 0.8, ok: true } as AuditionSideResult;


// Resumed-draft request parity: every captured Create request in the batch 1
// golden set, saved as a Create draft, resumed, and turned back into request
// content by the form's own mapping, still normalizes to the captured body.
interface GoldenCase { id: string; engine: string; branch: string;
  intent: { contract: 'generation-intent/1'; params: Record<string, unknown>; input: Record<string, unknown> };
  expected: Record<string, unknown>; extensions: BackendExtensionParam[] }
const golden = JSON.parse(readFileSync(new URL('../../../../server/src/services/generation/fixtures/batch1-intent-golden.json', import.meta.url), 'utf8')) as GoldenCase[];
const CONTENT_KEYS = ['caption', 'lyrics', 'instrumental', 'bpm', 'keyScale', 'timeSignature', 'vocalLanguage', 'duration', 'taskType', 'title', 'artist', 'subject'];

test('resumed Create drafts reproduce every captured Create request', async () => {
  const store = new StudioDrafts(new Database(':memory:'));
  const cases = golden.filter(c => c.intent.input.source === 'create');
  assert.ok(cases.length >= 15, `only ${cases.length} Create cases`);
  for (const c of cases) {
    const input = c.intent.input;
    const text = (key: string) => typeof input[key] === 'string' ? input[key] : '';
    const fields = { ...DEFAULTS[0].fields, 'hs-caption': input.caption, 'hs-lyrics': input.lyrics,
      'hs-instrumental': input.instrumental, 'hs-bpm': input.bpm, 'hs-keyScale': input.keyScale,
      'hs-timeSignature': input.timeSignature, // MM3 drafts keep a stale ACE length, as the hidden control does.
      'hs-duration': c.engine === 'minimax-m3' ? 200 : input.duration, 'hs-vocalLanguage': input.vocalLanguage,
      'hs-title': text('title'), 'hs-artist': text('artist'), 'hs-subject': text('subject') };
    const saved = store.drafts.create('u', { studio: 'create', backendId: c.engine, fields }, { origin: 'client' });
    const resumed = store.drafts.get(saved.id, 'u').body;
    // CreatePanel's load path: the mirror's load with CreatePanel's refusal and
    // applier. Another active backend refuses it and writes nothing; its own
    // backend applies it through the persisted keys, read back by the form's
    // mapping with the active backend's rules (not the fixture's engine).
    const loadAs = async (active: string) => {
      const storage = new Map<string, unknown>();
      let error = '';
      const mirror = createDraftMirror({ api: {} as never, pointer: { read: () => null, write: () => {} }, onError: m => { error = m; } });
      const loaded = await mirror.load(saved.id, {
        get: async () => ({ document: { ...saved, body: resumed }, sourceError: null }),
        current: () => ({ studio: 'create', fields: {} }), confirm: () => true,
        refuse: draft => createDraftBackendRefusal(draft, active, id => `name:${id}`),
        apply: draft => applyCreateDraft(draft, (key, value) => storage.set(key, value)),
      });
      return { loaded, storage, error };
    };
    for (const other of ['ace', 'yue2', 'minimax-m3'].filter(id => id !== c.engine)) {
      const refused = await loadAs(other);
      assert.equal(refused.loaded, false);
      assert.equal(refused.storage.size, 0);
      assert.equal(refused.error, `This draft was saved for name:${c.engine}. Switch the backend to name:${c.engine} to load it.`);
    }
    const active = c.engine;
    const { loaded, storage } = await loadAs(active);
    assert.equal(loaded, true);
    const content = createContentParams(createContentFromDraft(Object.fromEntries(storage)),
      { mm3Mode: active === 'minimax-m3' }) as Record<string, unknown>;
    for (const key of Object.keys(content)) assert.ok(CONTENT_KEYS.includes(key) && Object.hasOwn(input, key), `${c.id}: unexpected ${key}`);
    const resumedInput = { ...input, ...content };
    assert.deepEqual(resumedInput, input, `${c.id} (${c.branch})`);
    const actual = JSON.parse(JSON.stringify(resolveGenerationIntent({ ...c.intent, input: resumedInput }, c.engine, c.extensions)));
    assert.deepEqual(actual, c.expected, `${c.id} (${c.branch})`);
  }
});

test('YuE2 sends auto duration because its control is hidden', () => {
  const c = createContentFromDraft({ 'hs-duration': 90 });
  assert.equal(createContentParams(c, { mm3Mode: false, yue2Active: true }).duration, -1);
  assert.equal(createContentParams(c, { mm3Mode: false }).duration, 90);
});

test('a resumed draft composes the trigger and beat intro exactly as the form does', () => {
  const content = createContentParams(createContentFromDraft({ 'hs-caption': 'warm synths', 'hs-lora-trigger': 'trig',
    'hs-beat-intro': true, 'hs-intro-bars': 4, 'hs-duration': 90 }), { mm3Mode: true });
  assert.equal(content.caption, 'trig, warm synths, with a clean 4-bar percussive intro and outro for DJ mixing');
  assert.equal(content.duration, -1);
  assert.equal(createContentParams(createContentFromDraft({ 'hs-caption': 'Trig, typed', 'hs-lora-trigger': 'trig' }),
    { mm3Mode: false }).caption, 'Trig, typed');
});

// Saved-preset application parity: a Training Studio audition saved for
// Create, read back through the drafts adapter and applied by Create's own
// applier, writes exactly the former complete handoff (fixture), and the
// resulting request caption carries no trigger.
const former = JSON.parse(readFileSync(new URL('../../../../server/src/services/training/review/former-audition-drafts.json', import.meta.url), 'utf8')) as Array<{
  side: 'base' | 'adapter'; cell: 'bare' | 'adapter'; content: Record<string, unknown>; params: Record<string, unknown>; settings: Record<string, unknown> }>;

test('applying a saved training handoff writes the former handoff exactly', () => {
  const db = new Database(':memory:');
  const docs = new WorkflowDocuments(db);
  const drafts = new StudioDrafts(db, docs);
  assert.equal(former.length, 4);
  for (const fixture of former) {
    const side = fixture.side === 'base' ? base : adapter;
    const created = createTrainingCreateDraft('u', `apply-${fixture.side}-${fixture.cell}`, mirroredGenerationDraft(preview, side, fixture.cell), docs);
    const read = drafts.handoff('u', created.id).data as unknown as TrainingCreateDraftData;
    const writes: Record<string, unknown> = {};
    const set: Record<string, unknown> = {};
    const state: Record<string, unknown> = {};
    for (const key of Object.keys(fixture.params)) state[`set${key[0].toUpperCase()}${key.slice(1)}`] = (v: unknown) => { set[key] = v; };
    const storage = new Map<string, string>([['ace-settings', JSON.stringify({ cacheLmCodes: true, downloadFormat: 'flac' })]]);
    applyTrainingCreateDraft(read, {
      store: { getState: () => state, setState: partial => Object.assign(set, partial) },
      write: (key, value) => { writes[key] = value; },
      storage: { getItem: k => storage.get(k) ?? null, setItem: (k, v) => { storage.set(k, v); } },
      scopedKey: k => `${k}:ace`,
    });
    const { ['ace-settings']: settings, ...content } = writes;
    assert.deepEqual(content, fixture.content, `${fixture.side}/${fixture.cell}`);
    assert.deepEqual(set, fixture.params, `${fixture.side}/${fixture.cell}`);
    assert.deepEqual(settings, { cacheLmCodes: fixture.settings.cacheLmCodes, downloadFormat: 'flac' });
    const request = createContentParams(createContentFromDraft(content), { mm3Mode: false });
    assert.equal(request.caption, fixture.content['hs-caption']);
  }
});

test('switching backend while a draft loads: the backend at apply time decides', async () => {
  let active = 'minimax-m3';
  let error = '';
  const writes = new Map<string, unknown>();
  let finish!: (value: { document: never; sourceError: null }) => void;
  const fetched = new Promise<{ document: never; sourceError: null }>(r => { finish = r; });
  const mirror = createDraftMirror({ api: {} as never, pointer: { read: () => null, write: () => {} }, onError: m => { error = m; } });
  const loading = mirror.load('d1', {
    get: () => fetched, current: () => ({ studio: 'create', fields: {} }), confirm: () => true,
    // CreatePanel's check, chosen while MiniMax-Music3 was active.
    refuse: liveBackendRefusal(() => active, id => (id === 'minimax-m3' ? 'MiniMax-Music3' : id)),
    apply: draft => applyCreateDraft(draft, (key, value) => writes.set(key, value)),
  });
  active = 'ace';  // the user switches before the fetch lands
  finish({ document: { id: 'd1', revision: 1, body: { studio: 'create', backendId: 'minimax-m3', fields: { 'hs-caption': 'mm3', 'hs-duration': 200 } } } as never, sourceError: null });
  assert.equal(await loading, false);
  assert.equal(writes.size, 0);
  assert.equal(error, 'This draft was saved for MiniMax-Music3. Switch the backend to MiniMax-Music3 to load it.');
});

test('YuE2 sends no LoRA-trigger prefix, whatever a saved draft holds (#238)', () => {
  const c = createContentFromDraft({ 'hs-caption': 'pop', 'hs-lora-trigger': 'rock' });
  assert.equal(createContentParams(c, { mm3Mode: false, yue2Active: true }).caption, 'pop');
  assert.equal(createContentParams(c, { mm3Mode: false }).caption, 'rock, pop');
});

test('Create Edit restores a continuation without passing it to shared controls or a cover', () => {
  const continuation = { sourceAudioUrl: '/references/source.wav', start: 2, end: 5 };
  const replay = createYue2Replay({ yue2Continuation: continuation, yue2Cot: 'full',
    yue2Request: { codec_ids: [1, 2] }, yue2Adapters: {}, yue2: {} });
  assert.deepEqual(replay.continuation, continuation);
  assert.deepEqual(replay.shared, { yue2Cot: 'full' });
  const content = { ...createContentFromDraft({ 'hs-caption': 'piano' }), yue2Continuation: replay.continuation };
  const globalParams = { ...replay.shared, seed: 42 };
  const create = { ...globalParams, ...createContentParams(content, { mm3Mode: false, yue2Active: true }) };
  assert.deepEqual(create.yue2Continuation, continuation);
  // Cover Studio copies all yue2* controls from getGlobalParams at submission.
  const cover = { ...Object.fromEntries(Object.entries(globalParams).filter(([key]) => key.startsWith('yue2'))),
    yue2Cover: { sourceId: 'cover-source' }, yue2Abc: 'X:1\nK:C\nC4|' };
  assert.equal('yue2Continuation' in cover, false);
  assert.equal('yue2Continuation' in createContentParams(content, { mm3Mode: false, yue2Active: false }), false);
  // Editing an ordinary song clears the previous per-song continuation.
  assert.equal(createYue2Replay({ yue2Cot: 'full' }).continuation, undefined);
});

test('Create Edit does not carry a Build session marker into one-shot Generate', () => {
  const replay = createYue2Replay({ yue2Build: { session: 'abc' }, yue2Cot: 'full' });
  assert.deepEqual(replay.shared, { yue2Cot: 'full' });
});

test('Create Edit restores the saved YuE2 adapter picks and strengths', () => {
  const sel = createYue2AdapterSelection({ yue2Adapters: {
    ar: { path: '/a/ar.safetensors', scales: { global: 1, attn: 1, mlp: 1, early: 1, mid: 1, late: 1, plan: 0.6, rebase: 0.75 } },
    nar: { path: '/a/nar.safetensors', scales: { global: 1.4, rebase: 0.75 } },
  } });
  assert.equal(sel?.lmAdapterAr, '/a/ar.safetensors');
  assert.equal(sel?.lmAdapterArScalePlan, '0.6');
  assert.equal(sel?.lmAdapterArScale, '1');
  assert.equal(sel?.lmAdapterNar, '/a/nar.safetensors');
  assert.equal(sel?.lmAdapterNarScale, '1.4');
  assert.equal(sel?.lmAdapterNarScalePlan, '');
  assert.equal(createYue2AdapterSelection({ yue2Adapters: {} }), null);
  assert.equal(createYue2AdapterSelection({}), null);
});

test('Create Edit offers the folder of a restored adapter the picker does not list', () => {
  const sel = { lmAdapterAr: '/m/runs/r2/ar.safetensors', lmAdapterNar: '/m/runs/r2/nar.safetensors' };
  assert.equal(missingYue2AdapterFolder(sel, ['/m/runs/r2/ar.safetensors', '/m/runs/r2/nar.safetensors']), null);
  assert.equal(missingYue2AdapterFolder(sel, []), '/m/runs/r2');
  assert.equal(missingYue2AdapterFolder({ lmAdapterAr: '/m/a/ar.safetensors', lmAdapterNar: '/m/b/nar.safetensors' }, []), '/m');
  assert.equal(missingYue2AdapterFolder({ lmAdapterAr: '', lmAdapterNar: '/m/b/nar.safetensors' }, ['/m/b/nar.safetensors']), null);
  assert.equal(missingYue2AdapterFolder({ lmAdapterAr: 'C:\\m\\a\\ar.safetensors' }, []), 'C:\\m\\a');
});
