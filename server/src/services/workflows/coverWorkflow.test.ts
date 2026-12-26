import fs from 'node:fs';
import path from 'node:path';
import { config } from '../../config.js';
import { closeDb, getDb, initDb } from '../../db/database.js';
import { engineBootStatus, engineReady, setEngineReady } from '../../engineState.js';
import { flashBackend } from '../backends/flash/index.js';
import type { GenerationContext } from '../backends/types.js';
import { encodeWav } from '../generation/audioLevel.js';
import { buildEnvelope } from '../generation/envelope.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import Database from 'better-sqlite3';
import { WorkflowJobs, type WorkflowDeps } from './workflowJobs.js';
import { WorkflowDocuments } from './revisions.js';
import { coverScoreDetails, createCoverKinds, effectiveCoverRequest, type CoverRenderInput } from './coverWorkflow.js';
import type { AudioIntentItem } from '../../contracts/audioQueue.js';
import { structureHash } from '../../contracts/yue2Prepare.js';
import { coverRenderSchema } from '../../contracts/studioWorkflows.js';
import { getActiveBackendId, listBackends, setActiveBackendId } from '../backends/registry.js';
import { createBuildSession, generateBuildTakes, getBuildSession, keepBuildTake } from '../yue2Takes.js';

const input: CoverRenderInput = {
  documentId: '11111111-1111-4111-8111-111111111111', revision: 1,
  expectedBackend: 'ace', engineParams: { seed: 42, loraScale: 0.7, style: 'global style' },
  title: 'Song', artistName: 'Artist', targetArtistName: 'Target', lyrics: '[Verse]\nLine', caption: 'Cover style',
  instrumental: false, lyricsSource: null, scoreSource: null, analysis: { bpm: 100, key: 'C minor' },
  settings: { coResident: false, cacheLmCodes: true },
  controls: {
    sa3Transform: 0.3, sa3Adapters: '',
    bpmOverride: null, bpmCorrection: 2, keyOverride: null, tempoScale: 0.5,
    pitchShift: 2, noFsq: false, audioCoverStrength: 0.5, coverNoiseStrength: 0,
    coverNoiseMethod: '', vocalLanguage: 'en', sourceLatentUrl: '', timbreOverridePath: '',
    presetAdapterPath: 'adapter.safetensors', presetReferencePath: '',
    triggerUseFilename: true, triggerPlacement: 'prepend', voices: 'both', keepChords: false,
    tempoMode: 'free', coverBpm: 120, keyShift: 0, cfgScale: 1, lyricSchedule: 'off',
    lmAdapterAr: '', lmAdapterNar: '', pairMode: 'base', yue2Pick: {},
    captionMode: 'custom', captionTracks: [],
  },
};

function setup(opts: { leadSheetDefault?: () => import('../../contracts/studioWorkflows.js').CoverLeadSheetSource;
  transcribe?: (signal: AbortSignal, source?: string) => Promise<{ abc: string; scoreSource?: string }>;
  onRepair?: (repair?: boolean) => void;
  audioStatus?: 'pending' | 'succeeded'; capability?: ((backend: string) => Promise<boolean>) | null;
  datasetAnalysis?: () => { bpm: number; key: string; scale: string } | null;
  analyze?: () => Promise<{ bpm: number | null; key: string; scale: string } | null>;
  metadata?: () => Promise<{ artist: string; title: string; album: string; duration: number | null }> } = {}) {
  const db = new Database(':memory:');
  const documents = new WorkflowDocuments(db);
  const items = new Map<string, AudioIntentItem>();
  const audio: WorkflowDeps['audio'] = {
    enqueue: ({ idempotencyKey, request, meta }) => {
      const prior = [...items.values()].find(i => i.idempotencyKey === idempotencyKey);
      if (prior) return { item: prior, created: false };
      const item = { id: `audio-${items.size + 1}`, idempotencyKey, request, meta: meta || null,
        status: opts.audioStatus || 'succeeded', result: { audioUrls: ['/audio/test.wav'], songIds: ['song-1'] },
        error: null, engine: 'ace', jobId: 'job-1', attempt: 1, previousJobIds: [],
        waiting: null, cancelRequested: false, createdAt: 1, updatedAt: 1, elapsedSeconds: null } as AudioIntentItem;
      items.set(item.id, item);
      return { item, created: true };
    },
    get: id => items.get(id)!,
    cancel: id => { const item = items.get(id)!; item.status = 'cancelled'; return item; },
  };
  const jobs = new WorkflowJobs({ db, audio, audioPollMs: 1 });
  for (const kind of createCoverKinds({ documents, leadSheetDefault: opts.leadSheetDefault || (() => 'sheetsage2'),
    asset: (id, user) => {
      if (user !== 'owner' || id !== '22222222-2222-4222-8222-222222222222') throw new Error('asset owner mismatch');
      return { url: '/references/source.wav', path: '/fake/source.wav', filename: 'source.wav', sha256: 'sha' };
    },
    metadata: opts.metadata || (async () => ({ artist: '', title: '', album: '', duration: null })),
    datasetAnalysis: opts.datasetAnalysis || (() => null),
    analyze: opts.analyze || (async () => ({ bpm: 100, key: 'C', scale: 'minor' })),
    transcribe: async (_url, _label, _user, signal, _force, source, repair) => { opts.onRepair?.(repair); return opts.transcribe?.(signal, source) || { abc: 'X:1\nQ:1/4=120\nK:C\nC|' }; },
    capability: opts.capability === null ? undefined : opts.capability || (async backend => backend === 'ace' || backend === 'yue2'),
    caption: async () => ({ text: 'Resolved style' }),
  })) jobs.register(kind);
  const submit = (kind: string, key: string, body: Record<string, unknown>) =>
    jobs.submit({ kind, idempotencyKey: key, input: body }, 'owner');
  const open = async () => {
    const job = submit('cover-open', 'open', { assetId: '22222222-2222-4222-8222-222222222222' }).job;
    await jobs.settled();
    return jobs.get(job.id).result as { documentId: string; revision: number };
  };
  return { db, documents, jobs, items, submit, open };
}

test('dataset sidecar analysis skips Essentia; a non-match still runs it', async () => {
  let calls = 0;
  const analyze = async () => { calls++; return { bpm: 100, key: 'C', scale: 'minor' }; };
  const matched = setup({ datasetAnalysis: () => ({ bpm: 132, key: 'D minor', scale: 'minor' }), analyze });
  const found = await matched.open();
  assert.deepEqual(matched.documents.get(found.documentId, 'owner').data.analysis,
    { bpm: 132, key: 'D minor', scale: 'minor' });
  assert.equal(calls, 0);
  const unmatched = setup({ datasetAnalysis: () => null, analyze });
  const other = await unmatched.open();
  assert.deepEqual(unmatched.documents.get(other.documentId, 'owner').data.analysis,
    { bpm: 100, key: 'C minor', scale: 'minor' });
  assert.equal(calls, 1);
});

test('an ACE cover queues while Flash remains active', async t => {
  const root = fs.mkdtempSync(path.resolve('.test-cover-queue-'));
  const previous = config.data.dir;
  t.after(() => {
    closeDb();
    config.data.dir = previous;
    fs.rmSync(root, { recursive: true, force: true });
  });
  config.data.dir = root;
  initDb();
  setActiveBackendId('flash');
  const s = setup({ capability: null });
  const opened = await s.open();
  const job = s.submit('cover-render', 'queued-ace', { ...input, ...opened }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'succeeded', s.jobs.get(job.id).error || '');
  assert.equal([...s.items.values()][0].request.expectedBackend, 'ace');
  assert.equal(getActiveBackendId(), 'flash');
});

test('ACE transforms retain source tempo/key defaults and preset precedence', () => {
  const request = effectiveCoverRequest(input, { assetId: 'asset', sha256: 'sha', analysis: { bpm: 90, key: 'G major' } }, '/references/source.wav');
  assert.equal(request.bpm, 100, 'current UI analysis overrides the persisted detection');
  assert.equal(request.keyScale, 'D minor');
  assert.equal(request.tempoScale, 0.5);
  assert.equal(request.loraPath, 'adapter.safetensors');
  assert.equal(request.loraScale, 0.7, 'manual adapter scale survives the preset');
  assert.equal(request.triggerWord, 'adapter');
  assert.equal(request.sourceAudioUrl, '/references/source.wav');
  assert.equal(request.artistName, 'Target');
  const fallback = effectiveCoverRequest({ ...input, analysis: null,
    controls: { ...input.controls, bpmCorrection: 1, tempoScale: 1, pitchShift: 0,
      presetAdapterPath: '', triggerUseFilename: false } }, { assetId: 'asset', sha256: 'sha' }, '/references/source.wav');
  assert.equal(fallback.bpm, 120);
  assert.equal(fallback.keyScale, 'C major');
  assert.equal(fallback.tempoScale, undefined);
  assert.equal(fallback.pitchShift, undefined);
});

test('YuE2 requires score approval and preserves caption/tempo/key fallbacks', () => {
  const yue = { ...input, expectedBackend: 'yue2' as const,
    controls: { ...input.controls, captionMode: 'track:gone',
      captionTracks: [{ name: 'other', styled: 'Dataset style', bpm: 100 }],
      yue2Pick: { lmAdapterArScale: 0.6 }, keyShift: 2, keepChords: true } };
  assert.throws(() => effectiveCoverRequest(yue, { assetId: 'asset', sha256: 'sha' }, '/references/source.wav'), /approve/);
  const request = effectiveCoverRequest(yue, { assetId: 'asset', sha256: 'sha',
    approvedAbc: 'X:1\nK:C\nC|' }, '/references/source.wav');
  assert.equal(request.caption, 'Dataset style', 'missing track degrades to nearest BPM');
  assert.equal((request.yue2Cover as any).key, 'D');
  assert.equal((request.yue2Cover as any).tempo, 'free');
  assert.equal((request.yue2Pick as any).lmAdapterArScale, 0.6);
  assert.equal(request.yue2Cot, 'full');
  assert.equal(request.sourceAudioUrl, '/references/source.wav');
  assert.equal(request.artistName, 'Target', 'covering band names the saved file');
  assert.equal(request.sourceArtist, 'Artist');
});

test('SA3 dispatch forwards its own controls without score approval or global caption leaks', () => {
  const sa3 = { ...input, expectedBackend: 'sa3' as const,
    engineParams: { seed: 73, randomSeed: false, caption: 'stale', masteringEnabled: true,
      stableStepSteps: 12, yue2Cot: 'full', duration: 25 },
    controls: { ...input.controls, sa3Transform: 0.7, sa3Adapters: 'texture:0.6,space:1' } };
  const request = effectiveCoverRequest(sa3, { assetId: 'asset', sha256: 'sha' }, '/references/source.mp3');
  assert.equal(request.backend, 'sa3');
  assert.equal(request.expectedBackend, 'sa3');
  assert.equal(request.taskType, 'cover');
  assert.equal(request.style, input.caption);
  assert.equal(request.caption, input.caption);
  assert.equal(request.sourceAudioUrl, '/references/source.mp3');
  assert.equal(request.seed, 73);
  assert.equal(request.randomSeed, false);
  assert.equal(request.masteringEnabled, true);
  assert.equal(request.stableStepSteps, 12);
  assert.deepEqual(request.sa3Cover, { transform: 0.7, adapters: 'texture:0.6,space:1' });
  assert.equal(request.duration, 0);
  assert.equal(request.instrumental, true);
  assert.equal(request.lyrics, '');
  assert.equal(request.artistName, 'Target');
  assert.equal(request.sourceArtist, 'Artist');
  assert.equal(request.yue2Cot, undefined);
});

test('cover schema accepts SA3 defaults and rejects invalid transforms and unknown backends', () => {
  const { sa3Transform, sa3Adapters, ...legacyControls } = input.controls;
  const parsed = coverRenderSchema.parse({ ...input, expectedBackend: 'sa3', controls: legacyControls });
  assert.equal(parsed.controls.sa3Transform, 0.3);
  assert.equal(parsed.controls.sa3Adapters, '');
  for (const transform of [0, 1, NaN, Infinity]) {
    assert.equal(coverRenderSchema.safeParse({ ...parsed,
      controls: { ...parsed.controls, sa3Transform: transform } }).success, false);
  }
  assert.equal(coverRenderSchema.safeParse({ ...input, expectedBackend: 'unknown' }).success, false);
  assert.throws(() => effectiveCoverRequest({ ...input, expectedBackend: 'unknown' } as unknown as CoverRenderInput,
    { assetId: 'asset', sha256: 'sha', approvedAbc: 'X:1\nK:C\nC|' }, '/references/source.wav'),
  { status: 400 });
});

test('HeartMuLa uses approved ABC, explicit tags and sectioned lyrics without YuE2 controls', async () => {
  const body = coverRenderSchema.parse({ ...input, expectedBackend: 'heartmula', seed: 73,
    heartmulaTags: { topic: 'Travel', genre: 'Folk', instrument: 'Piano', mood: 'Calm' },
    engineParams: { seed: 5, heartmulaTemperature: 0.8, heartmulaTags: 'stale tags', heartmulaTopK: 200 },
    controls: { ...input.controls, pairMode: 'pair' }, lyrics: '[verse 1]\nLine\n[CHORUS]\nAgain' });
  const approvedAbc = 'X:1\nM:4/4\nL:1/4\nQ:1/4=90\nK:C\nV:Vocal\n"C"C4|';
  assert.throws(() => effectiveCoverRequest(body, { assetId: 'asset', sha256: 'sha' }, '/references/source.wav'),
    { status: 409, message: 'Review and approve the score first' });
  const request = effectiveCoverRequest(body, { assetId: 'asset', sha256: 'sha', approvedAbc }, '/references/source.wav');
  assert.equal(request.backend, 'heartmula');
  assert.equal(request.taskType, 'cover');
  assert.equal(request.duration, -1);
  assert.equal(request.seed, 73);
  assert.equal(request.randomSeed, false);
  assert.equal(request.heartmulaTemperature, 0.8);
  assert.equal(request.heartmulaTopK, 200);
  assert.equal(request.heartmulaTags, 'topic:[travel]; genre:[folk]; instrument:[piano]; mood:[calm]');
  assert.equal(request.lyrics, '[Verse]\nLine\n[Chorus]\nAgain');
  const rolls = request.heartmulaCover as { bpm: number; length: number; pianoroll: number[] };
  assert.equal(rolls.bpm, 90);
  assert.equal(rolls.length, 16);
  assert.equal(rolls.pianoroll.length, 16 * 256);
  assert.equal(request.yue2Abc, undefined);
  assert.throws(() => effectiveCoverRequest({ ...body, heartmulaTags: undefined }, { assetId: 'asset', sha256: 'sha', approvedAbc }, 'url'),
    /four HeartMuLa tag fields/);
  const s = setup({ capability: async backend => backend === 'heartmula' });
  const opened = await s.open();
  const updated = s.documents.update(opened.documentId, 'owner', opened.revision, data => ({ ...data, approvedAbc }));
  const job = s.submit('cover-render', 'heartmula-ready', { ...body, ...opened, revision: updated.revision }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'succeeded');
  assert.equal([...s.items.values()][0].request.backend, 'heartmula');
  assert.ok([...s.items.values()][0].request.heartmulaCover, 'the audio queue retains the engine input');
  const result = s.jobs.get(job.id).result as { request: Record<string, unknown> };
  assert.equal(result.request.heartmulaCover, undefined, 'the persisted workflow result omits the rolls');
  assert.equal(result.request.heartmulaCoverRows, 16);
  assert.equal(result.request.heartmulaCoverBpm, 90);
  assert.ok(JSON.stringify(result).length < 4096);
  s.db.close();
});

test('SA3 queues the captured full source without lyrics or an approved score', async () => {
  const s = setup({ capability: async backend => backend === 'sa3' });
  const opened = await s.open();
  const job = s.submit('cover-render', 'sa3-render', { ...input, ...opened,
    expectedBackend: 'sa3', lyrics: '', instrumental: false }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'succeeded');
  const request = [...s.items.values()][0].request as Record<string, unknown>;
  assert.equal(request.sourceAudioUrl, '/references/source.wav');
  assert.equal(request.instrumental, true);
  assert.equal(request.style, input.caption);
});

test('SA3 top-level overrides win over compatibility controls and use cover step defaults', () => {
  const parsed = coverRenderSchema.parse({ ...input, expectedBackend: 'sa3',
    strength: 0.9, seed: 0, adapter: 'texture:0.25', steps: 12,
    engineParams: { seed: 99, randomSeed: true, stableStepSteps: 32 } });
  const request = effectiveCoverRequest(parsed, { assetId: 'asset', sha256: 'sha' }, '/references/source.wav');
  assert.equal(request.seed, 0);
  assert.equal(request.randomSeed, false);
  assert.equal(request.sa3Steps, 12);
  assert.deepEqual(request.sa3Cover, { transform: 0.9, adapters: 'texture:0.25' });
  const defaults = effectiveCoverRequest({ ...input, expectedBackend: 'sa3' },
    { assetId: 'asset', sha256: 'sha' }, '/references/source.wav');
  assert.equal(defaults.sa3Steps, 8);
  assert.deepEqual(defaults.sa3Cover, { transform: 0.3, adapters: '' });
  for (const bad of [{ strength: 1 }, { strength: 0 }, { steps: 0 }, { steps: 65 },
    { seed: 0.5 }, { adapter: '../texture:1' }, { adapter: 'texture:NaN' }]) {
    assert.equal(coverRenderSchema.safeParse({ ...parsed, ...bad }).success, false);
  }
});

test('Cover\'s own Lyric Timing choice wins over a saved global yue2LyricSchedule', () => {
  const asset = { assetId: 'asset', sha256: 'sha', approvedAbc: 'X:1\nK:C\nC|' };
  const biasedGlobal = { ...input, expectedBackend: 'yue2' as const,
    engineParams: { ...input.engineParams, yue2LyricSchedule: 'bias' },
    controls: { ...input.controls, lyricSchedule: 'off' as const } };
  assert.equal(effectiveCoverRequest(biasedGlobal, asset, '/references/source.wav').yue2LyricSchedule, 'off');
  const offGlobal = { ...input, expectedBackend: 'yue2' as const,
    engineParams: { ...input.engineParams, yue2LyricSchedule: 'off' },
    controls: { ...input.controls, lyricSchedule: 'bias' as const } };
  assert.equal(effectiveCoverRequest(offGlobal, asset, '/references/source.wav').yue2LyricSchedule, 'bias');
  const maskedCover = { ...input, expectedBackend: 'yue2' as const,
    engineParams: { ...input.engineParams, yue2LyricSchedule: 'off' },
    controls: { ...input.controls, lyricSchedule: 'mask' as const } };
  assert.equal(effectiveCoverRequest(maskedCover, asset, '/references/source.wav').yue2LyricSchedule, 'mask');
});

test('score tempo correction and key use the existing ABC transforms', () => {
  assert.deepEqual(coverScoreDetails('X:1\nQ:1/4=120\nK:Am\nC|', 0.5), { bpm: 60, key: 'A Minor' });
  assert.deepEqual(coverScoreDetails('X:1\nQ:1/4=120\nK:C\nC|', 2), { bpm: 240, key: 'C Major' });
  assert.throws(() => coverScoreDetails('X:1\nK:C\nC|', 1), /tempo/);
});

test('dettato repairer switch: new drafts run it, an explicit off is kept on the draft', async () => {
  const seen: Array<boolean | undefined> = [];
  const s = setup({ onRepair: r => seen.push(r) });
  const open = s.submit('cover-open', 'repair-open', { assetId: '22222222-2222-4222-8222-222222222222', leadSheetSource: 'dettato' });
  await s.jobs.settled();
  const opened = s.jobs.get(open.job.id).result as { documentId: string; revision: number };
  assert.equal(s.documents.get(opened.documentId, 'owner').data.dettatoRepair, undefined, 'a draft without the field reads as on');
  s.submit('cover-transcribe', 'repair-off', { ...opened, force: false, dettatoRepair: false });
  await s.jobs.settled();
  assert.equal(s.documents.get(opened.documentId, 'owner').data.dettatoRepair, false);
  const next = { documentId: opened.documentId, revision: s.documents.get(opened.documentId, 'owner').revision };
  s.submit('cover-transcribe', 'repair-kept', { ...next, force: true });
  await s.jobs.settled();
  assert.deepEqual(seen, [false, false], 'the draft keeps the choice when a later request omits it');
});

test('headless asset open, idempotency, stale transcript and replay', async () => {
  const s = setup();
  const body = { assetId: '22222222-2222-4222-8222-222222222222' };
  const first = s.submit('cover-open', 'same', body);
  assert.equal(s.submit('cover-open', 'same', body).job.id, first.job.id);
  assert.throws(() => s.submit('cover-open', 'same', { assetId: '33333333-3333-4333-8333-333333333333' }));
  await s.jobs.settled();
  const opened = s.jobs.get(first.job.id).result as { documentId: string; revision: number };
  assert.equal(s.documents.get(opened.documentId, 'owner').data.assetId, body.assetId);
  const job = s.submit('cover-transcribe', 'sheet', { ...opened, force: false }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'succeeded');
  assert.equal(s.documents.get(opened.documentId, 'owner').revision, 2);
  const stale = s.submit('cover-transcribe', 'stale', { ...opened, force: false }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(stale.id).status, 'failed');
  const replay = s.jobs.replay(job.id, 'owner', 0);
  assert.ok(replay.events.some(e => (e.data as any)?.status === 'succeeded'));
});

test('incomplete transcriptions and dataset sidecars reach the editor without stale timing', async () => {
  const abc = 'X:1\nK:C\nC|';
  for (const scoreSource of ['sheetsage2', 'dataset']) {
    const s = setup({ transcribe: async () => ({ abc, scoreSource }) });
    const opened = await s.open();
    const old = s.documents.get(opened.documentId, 'owner');
    s.documents.update(old.id, 'owner', old.revision, { ...old.data,
      abc: 'old', approvedAbc: 'old', leadSheet: { abc: 'old', timing: 'stale' } });
    const job = s.submit('cover-transcribe', 'missing-tempo', { ...opened, revision: 2 }).job;
    await s.jobs.settled();
    assert.equal(s.jobs.get(job.id).status, 'succeeded', scoreSource);
    const saved = s.documents.get(opened.documentId, 'owner');
    assert.equal(saved.data.abc, abc);
    assert.equal(saved.data.scoreSource, scoreSource);
    assert.equal(saved.data.approvedAbc, '');
    assert.equal(saved.data.leadSheet, undefined);
    assert.equal((s.jobs.get(job.id).result as any).abc, abc);
    assert.throws(() => effectiveCoverRequest({ ...input, expectedBackend: 'heartmula',
      heartmulaTags: { topic: '', genre: '', instrument: '', mood: '' } },
    { assetId: 'a', sha256: 'h', approvedAbc: abc }, '/references/source.wav'), /explicit Q: tempo/);
  }
});

test('Models default is snapshotted for new drafts and explicit choices win', async () => {
  let selected: 'sheetsage2' | 'sheetsage2-refined' = 'sheetsage2-refined';
  let used: string | undefined;
  const s = setup({ leadSheetDefault: () => selected,
    transcribe: async (_signal, source) => { used = source; return { abc: 'X:1\nQ:1/4=120\nK:C\nC|' }; } });
  const first = await s.open();
  assert.equal(s.documents.get(first.documentId, 'owner').data.leadSheetSource, selected);
  selected = 'sheetsage2';
  const transcription = s.submit('cover-transcribe', 'default', first).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(transcription.id).status, 'succeeded');
  assert.equal(used, 'sheetsage2-refined');
  const explicit = s.submit('cover-open', 'explicit', { assetId: '22222222-2222-4222-8222-222222222222', leadSheetSource: 'muscriptor' }).job;
  await s.jobs.settled();
  assert.equal((s.jobs.get(explicit.id).result as any).leadSheetSource, 'muscriptor');
  const second = s.submit('cover-open', 'second', { assetId: '22222222-2222-4222-8222-222222222222' }).job;
  await s.jobs.settled();
  assert.equal((s.jobs.get(second.id).result as any).leadSheetSource, 'sheetsage2');
});

test('changing source clears approval and rejects an in-flight transcription', async () => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const s = setup({ transcribe: async () => { await gate; return { abc: 'X:1\nQ:1/4=120\nK:C\nC|' }; } });
  const opened = await s.open();
  s.documents.update(opened.documentId, 'owner', 1, { ...s.documents.get(opened.documentId, 'owner').data,
    abc: 'old', approvedAbc: 'old', scoreSource: 'sheetsage2' });
  const ref = { ...opened, revision: 2 };
  const pending = s.submit('cover-transcribe', 'pending', ref).job;
  await new Promise(resolve => setImmediate(resolve));
  const changed = s.submit('cover-source', 'change', { ...ref, leadSheetSource: 'muscriptor' }).job;
  // cover-source has its own lane, so it can invalidate a running Prepare.
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(s.jobs.get(changed.id).status, 'succeeded');
  const data = s.documents.get(opened.documentId, 'owner').data;
  assert.equal(data.approvedAbc, '');
  assert.equal(data.abc, '');
  assert.equal(data.scoreSource, undefined);
  release();
  await s.jobs.settled();
  assert.equal(s.jobs.get(pending.id).status, 'failed');
  assert.equal(s.documents.get(opened.documentId, 'owner').data.leadSheetSource, 'muscriptor');
});

test('audio content change through cover-source clears approval even with the same source', async () => {
  const s = setup();
  const opened = await s.open();
  s.documents.update(opened.documentId, 'owner', 1, { ...s.documents.get(opened.documentId, 'owner').data,
    sha256: 'old-bytes', approvedAbc: 'old', abc: 'old' });
  const change = s.submit('cover-source', 'audio', { ...opened, revision: 2, leadSheetSource: 'sheetsage2' }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(change.id).status, 'succeeded');
  const data = s.documents.get(opened.documentId, 'owner').data;
  assert.equal(data.sha256, 'sha');
  assert.equal(data.approvedAbc, '');
  assert.equal(data.analysis, null);
});

test('Flash saves the studio source and cover artists in the Library row', async t => {
  const root = fs.mkdtempSync(path.resolve('.test-flash-library-'));
  const previous = { dir: config.data.dir, ready: engineReady, status: engineBootStatus };
  t.after(() => {
    closeDb();
    config.data.dir = previous.dir;
    setEngineReady(previous.ready, previous.status);
    fs.rmSync(root, { recursive: true, force: true });
  });
  config.data.dir = root;
  initDb();
  getDb().prepare('INSERT INTO users (id, username) VALUES (?, ?)').run('owner', 'owner');
  setEngineReady(true, 'Flash test');
  const wav = encodeWav({ sampleRate: 48000, numChannels: 1, channels: [new Float32Array(48000)], sourceFormat: 's16' }, 's16');
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const { pathname, searchParams } = new URL(url);
    if (pathname === '/flash/props') return Response.json({ lm: ['lm.gguf'], dit: ['dit.gguf'], decoder: ['decoder.gguf'] });
    if (pathname === '/flash/synth') return Response.json({ job_id: 'flash-test' });
    if (pathname === '/job' && searchParams.has('result')) return new Response(new Uint8Array(wav));
    if (pathname === '/job') return Response.json({ status: 'done', flash_plan: { bpm: 120, keyscale: 'C', timesignature: '4/4' } });
    assert.fail('Unexpected engine request ' + pathname);
  });

  async function save(id: string, request: Record<string, unknown>) {
    const params = { ...request, backendOverride: 'flash', flashStream: false, postProcessingEnabled: false };
    const envelope = buildEnvelope(params, 'owner', id, Date.now());
    const ctx = { envelope, signal: new AbortController().signal, attempt: { effective: {}, engineJobIds: [] },
      hooks: { onEngineJob() {} }, pollUntilDone: async () => {} } as unknown as GenerationContext;
    const outcome = await flashBackend.generate({ id, userId: 'owner', envelope, params, status: 'pending',
      attempts: [], createdAt: Date.now() }, ctx);
    const row = getDb().prepare('SELECT generation_params FROM songs WHERE id = ?').get(outcome.songIds[0]) as { generation_params: string };
    return JSON.parse(row.generation_params);
  }

  const cover = effectiveCoverRequest({ ...input, expectedBackend: 'flash' }, {
    assetId: 'asset', sha256: 'sha', metadata: { artist: '', title: '', album: '', duration: 23 },
    approvedAbc: 'X:1\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\nV:Vocal\nC8|',
  }, '/references/source.wav');
  const saved = await save('cover', cover);
  const lyric = await save('lyric', { caption: 'Piano', source: 'lyric-studio' });
  assert.equal(saved.flashCover.sourceId, '/references/source.wav');
  assert.deepEqual([saved.source, saved.artistName, saved.sourceArtist, lyric.source],
    ['cover-studio', input.targetArtistName, input.artistName, 'lyric-studio']);
});

function flashRequest(bars: number, language = '', bpm = 92, duration = 195.8) {
  return effectiveCoverRequest({ ...input, expectedBackend: 'flash',
    controls: { ...input.controls, vocalLanguage: language },
    engineParams: { flashPlanLanguage: 'no', flashPlanCaption: 'Create only', flashPlanCaptionPrompt: true,
      flashPlanAdapter: 'keep' } }, { assetId: 'asset', sha256: 'sha',
    metadata: { artist: '', title: '', album: '', duration },
    approvedAbc: `X:1\nM:4/4\nL:1/8\nQ:1/4=${bpm}\nK:C\nV:Vocal\n${'C8|'.repeat(bars)}` }, '/references/source.wav');
}

test('Flash takes language only from the cover and leaves Create plan overrides out', () => {
  const auto = flashRequest(73);
  for (const key of ['flashPlanLanguage', 'flashPlanCaption', 'flashPlanCaptionPrompt']) {
    assert.equal(Object.hasOwn(auto, key), false, key);
  }
  assert.equal(auto.flashPlanAdapter, 'keep');
  assert.equal(flashRequest(73, 'uk').flashPlanLanguage, 'uk');
});

test('Flash keeps a short source tail but follows cuts, repeats and tempo changes up to 600 seconds', () => {
  assert.equal(flashRequest(73).duration, 195.8);
  for (const [bars, bpm] of [[60, 92], [90, 92], [73, 120]]) {
    assert.ok(Math.abs(Number(flashRequest(bars, '', bpm).duration) - bars * 240 / bpm) < 1e-6);
  }
  assert.equal(flashRequest(240).duration, 600);
});

test('source replacement refreshes metadata and Flash probes a missing duration', async () => {
  let duration = 23;
  const s = setup({ metadata: async () => ({ artist: 'new', title: 'new', album: '', duration }), capability: async () => true });
  const opened = await s.open();
  const original = s.documents.get(opened.documentId, 'owner').data;
  s.documents.update(opened.documentId, 'owner', 1, { ...original, sha256: 'old', metadata: { duration: 5 } });
  const change = s.submit('cover-source', 'replace-metadata', { ...opened, revision: 2, leadSheetSource: 'sheetsage2' }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(change.id).status, 'succeeded');
  const changed = s.documents.get(opened.documentId, 'owner');
  assert.equal((changed.data.metadata as any).duration, 23);
  assert.equal((changed.data.metadata as any).artist, 'new');
  s.documents.update(opened.documentId, 'owner', changed.revision, { ...changed.data, metadata: null,
    approvedAbc: 'X:1\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\n% verse\nV:Vocal\nC8|' });
  const revision = changed.revision + 1;
  const render = s.submit('cover-render', 'flash-probe', { ...input, documentId: opened.documentId, revision, expectedBackend: 'flash' }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(render.id).status, 'succeeded', s.jobs.get(render.id).error || '');
  assert.equal([...s.items.values()][0].request.duration, 2, 'the approved bar is shorter than the probed recording');
  duration = 0;
  const failed = s.submit('cover-render', 'flash-unreadable', { ...input, documentId: opened.documentId, revision, expectedBackend: 'flash' }).job;
  await s.jobs.settled();
  assert.match(s.jobs.get(failed.id).error || '', /Could not read the source recording duration/);
});

test('score sources accept stored import values and native; approved imports need no transcriber', async () => {
  for (const scoreSource of ['dataset', 'musicxml', 'sheetsage2', 'muscriptor', 'yourmt3-chordnet']) {
    assert.equal(coverRenderSchema.parse({ ...input, scoreSource }).scoreSource, scoreSource);
  }
  let calls = 0;
  const s = setup({ transcribe: async () => { calls++; throw new Error('not installed'); } });
  const doc = s.documents.create('owner', 'cover-draft', { assetId: '22222222-2222-4222-8222-222222222222',
    sha256: 'sha', approvedAbc: 'X:1\nK:C\nC|', scoreSource: 'musicxml' });
  const job = s.submit('cover-render', 'imported', { ...input, documentId: doc.id, revision: 1, expectedBackend: 'yue2' }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'succeeded');
  assert.equal(calls, 0);
  assert.equal(s.documents.get(doc.id, 'owner').data.leadSheetSource, undefined, 'existing imports stay unchanged');
});

test('caption resolution advances the draft and rejects an old render snapshot', async () => {
  const s = setup();
  const opened = await s.open();
  const caption = s.submit('cover-caption', 'caption', { ...opened,
    artistId: 1, provider: '', model: '', force: false }).job;
  await s.jobs.settled();
  assert.equal((s.jobs.get(caption.id).result as any).caption, 'Resolved style');
  assert.equal(s.documents.get(opened.documentId, 'owner').revision, 2);
  const stale = s.submit('cover-render', 'stale-caption', { ...input, ...opened }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(stale.id).status, 'failed');
  assert.equal(s.items.size, 0);
});

test('cancel rejects a late transcription result and restart never reruns it', async () => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const s = setup({ transcribe: async () => { await gate; return { abc: 'X:1\nK:C\nC|' }; } });
  const opened = await s.open();
  const job = s.submit('cover-transcribe', 'cancel', { ...opened, force: false }).job;
  assert.equal(s.jobs.cancel(job.id).cancelRequested, true);
  release();
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'cancelled');
  assert.equal(s.documents.get(opened.documentId, 'owner').revision, 1);
  const hanging = setup({ transcribe: async () => new Promise(() => {}) });
  const other = await hanging.open();
  const running = hanging.submit('cover-transcribe', 'restart', { ...other, force: false }).job;
  const replacement = new WorkflowJobs({ db: hanging.db, audio: {
    enqueue: () => { throw new Error('must not rerun'); },
    get: () => { throw new Error('must not rerun'); },
    cancel: () => { throw new Error('must not rerun'); },
  } });
  replacement.reconcileAfterRestart();
  assert.equal(replacement.get(running.id).status, 'interrupted');
  assert.ok(replacement.replay(running.id, 'owner', 0).events.some(e => (e.data as any)?.status === 'interrupted'));
});

test('source replacement makes a late transcription fail its revision guard', async () => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const s = setup({ transcribe: async () => { await gate; return { abc: 'X:1\nK:C\nC|' }; } });
  const opened = await s.open();
  const job = s.submit('cover-transcribe', 'replace', { ...opened, force: false }).job;
  const current = s.documents.get(opened.documentId, 'owner');
  s.documents.update(opened.documentId, 'owner', opened.revision,
    { ...current.data, assetId: '33333333-3333-4333-8333-333333333333' });
  release();
  await s.jobs.settled();
  assert.equal(s.jobs.get(job.id).status, 'failed');
  assert.equal(s.documents.get(opened.documentId, 'owner').data.abc, '');
});

test('approved ACE render uses the captured asset and returns the audio result', async () => {
  const s = setup();
  const opened = await s.open();
  const job = s.jobs.submit({
    kind: 'cover-render', idempotencyKey: 'render-success',
    input: { ...input, ...opened }, generationTimeoutMinutes: 180,
  }, 'owner').job;
  await s.jobs.settled();
  const result = s.jobs.get(job.id).result as any;
  assert.equal(result.audioIntentId, 'audio-1');
  assert.equal(s.items.get(result.audioIntentId)?.request.generationTimeoutMinutes, 180);
  assert.deepEqual(result.audio.songIds, ['song-1']);
  assert.equal(result.request.sourceAudioUrl, '/references/source.wav');
  assert.equal(result.request.expectedBackend, 'ace');
});

test('render rejects edit and deletion during capability lookup before audio enqueue', async () => {
  for (const change of ['edit', 'delete'] as const) {
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const s = setup({ capability: async () => { await gate; return true; } });
    const opened = await s.open();
    const job = s.submit('cover-render', change, { ...input, ...opened }).job;
    const current = s.documents.get(opened.documentId, 'owner');
    if (change === 'edit') s.documents.update(opened.documentId, 'owner', opened.revision,
      { ...current.data, caption: 'New caption' });
    else s.db.prepare('DELETE FROM workflow_documents WHERE id = ?').run(opened.documentId);
    release();
    await s.jobs.settled();
    assert.equal(s.jobs.get(job.id).status, 'failed');
    assert.equal(s.items.size, 0);
  }
});

test('two cover submissions survive a browser disconnect and server restart', async () => {
  let release!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const s = setup({ capability: async () => { await gate; return true; } });
  const opened = await s.open();
  const first = s.submit('cover-render', 'first', { ...input, ...opened }).job;
  const second = s.submit('cover-render', 'second', { ...input, ...opened,
    title: 'Second cover' }).job;
  assert.equal(s.items.size, 0);
  assert.equal(s.jobs.get(first.id).status, 'running');
  assert.equal(s.jobs.get(second.id).status, 'pending');
  const restarted = new WorkflowJobs({ db: s.db, audio: {
    enqueue: () => { throw new Error('must not resubmit'); },
    get: () => { throw new Error('must not poll'); },
    cancel: () => { throw new Error('must not cancel'); },
  } });
  restarted.reconcileAfterRestart();
  assert.equal(restarted.get(first.id).status, 'interrupted');
  assert.equal(restarted.get(second.id).status, 'pending');
  assert.equal((restarted.get(second.id).input as CoverRenderInput).title, 'Second cover');
  release();
  await s.jobs.settled();
});

test('a waiting cover lets the next engine reach the audio queue', async () => {
  const s = setup({ audioStatus: 'pending', capability: async () => true });
  const opened = await s.open();
  const first = s.submit('cover-render', 'first', { ...input, ...opened }).job;
  const second = s.submit('cover-render', 'second', { ...input, ...opened, expectedBackend: 'sa3' }).job;
  try {
    for (let n = 0; n < 50 && s.items.size < 2; n++) await new Promise(resolve => setTimeout(resolve, 2));
    assert.deepEqual([...s.items.values()].map(item => item.request.expectedBackend), ['ace', 'sa3']);
    s.jobs.cancel(first.id);
    assert.equal([...s.items.values()][1].status, 'pending');
  } finally {
    for (const { id } of [second, first]) if (!s.jobs.get(id).cancelRequested) s.jobs.cancel(id);
    await s.jobs.settled();
  }
});

test('render cancellation cancels the audio intent', async () => {
  const s = setup({ audioStatus: 'pending' });
  const opened = await s.open();
  const job = s.submit('cover-render', 'render', { ...input, ...opened }).job;
  for (let n = 0; n < 50 && s.items.size === 0; n++) await new Promise(resolve => setTimeout(resolve, 2));
  assert.equal(s.items.size, 1);
  s.jobs.cancel(job.id);
  await s.jobs.settled();
  assert.equal([...s.items.values()][0].status, 'cancelled');
  assert.equal(s.jobs.get(job.id).status, 'cancelled');
});

for (const expectedBackend of ['yue2', 'heartmula'] as const) test(`${expectedBackend} Prepare renders its exported lyrics and refuses stale confirmations`, async () => {
  const abc = 'X:1\nM:4/4\nL:1/4\nQ:1/4=90\nK:C\n% intro\nV: Vocal\nZ|\n% verse\nV: Vocal\nC4|';
  const confirmedPrepare = (score = abc) => ({ version: 2, sourceKey: 'src', abc: score, sectionIds: ['s1', 's2'], paste: '',
    blocks: [{ id: 'b1', text: 'hello', tag: 'Verse' }],
    assignments: { s1: { kind: 'instrumental' }, s2: { kind: 'words', blockIds: ['b1'] } },
    excluded: [], lyricRevision: 3, flagged: [], nextId: 4,
    confirmed: { structure: { structureHash: structureHash(score) }, lyrics: { structureHash: structureHash(score), lyricRevision: 3 } } });
  const prepare = confirmedPrepare();
  const s = setup({ capability: async () => true });
  const opened = await s.open();
  const doc = s.documents.get(opened.documentId, 'owner');
  const approved = s.documents.update(opened.documentId, 'owner', opened.revision, { ...doc.data, approvedAbc: prepare.abc });
  const yue = { ...input, ...opened, revision: approved.revision, expectedBackend, lyrics: '[stale]\nold words',
    heartmulaTags: { topic: '', genre: '', instrument: '', mood: '' } };
  const ok = s.submit('cover-render', 'prepared', { ...yue, prepare }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(ok.id).status, 'succeeded');
  assert.equal((s.jobs.get(ok.id).result as any).request.lyrics, expectedBackend === 'yue2'
    ? '[intro]\n\n[verse]\nhello' : '[Intro]\n\n[Verse]\nhello');
  const stale = s.submit('cover-render', 'stale-lyrics', { ...yue, prepare: { ...prepare, lyricRevision: 9 } }).job;
  const moved = s.submit('cover-render', 'other-score', { ...yue,
    prepare: confirmedPrepare(abc.replace('C4|', 'E4|')) }).job;
  // Instrumental mode cannot drop confirmed words, nor sing an all-instrumental map.
  const muted = s.submit('cover-render', 'muted', { ...yue, instrumental: true, prepare }).job;
  const allInstrumental = { ...prepare, blocks: [], assignments: { s1: { kind: 'instrumental' }, s2: { kind: 'instrumental' } } };
  const sung = s.submit('cover-render', 'sung', { ...yue, prepare: allInstrumental }).job;
  const quiet = s.submit('cover-render', 'quiet', { ...yue, instrumental: true, prepare: allInstrumental }).job;
  await s.jobs.settled();
  assert.match(s.jobs.get(stale.id).error ?? '', /Confirm the lyrics/);
  assert.match(s.jobs.get(moved.id).error ?? '', /score changed/);
  assert.match(s.jobs.get(muted.id).error ?? '', /have words; turn off Instrumental/);
  assert.match(s.jobs.get(sung.id).error ?? '', /turn on Instrumental/);
  assert.equal(s.jobs.get(quiet.id).status, 'succeeded');
  assert.equal(s.items.size, 2);
});

test('the Melody to Ins choice in engineParams reaches the YuE2 render request', () => {
  const asset = { assetId: 'asset', sha256: 'sha', approvedAbc: 'X:1\nK:C\nC|' };
  const resting = { ...input, expectedBackend: 'yue2' as const, instrumental: true,
    engineParams: { ...input.engineParams, yue2InstrumentalMode: 'resting' } };
  assert.equal(effectiveCoverRequest(resting, asset, '/references/source.wav').yue2InstrumentalMode, 'resting');
  const plain = { ...input, expectedBackend: 'yue2' as const, instrumental: true };
  assert.equal(effectiveCoverRequest(plain, asset, '/references/source.wav').yue2InstrumentalMode, undefined);
});


test('MM3 panel request omits retired controls and carries the plank launder settings', t => {
  const root = fs.mkdtempSync(path.resolve('.test-mm3-cover-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  t.mock.getter(config.data, 'audioDir', () => path.join(root, 'audio'));
  fs.mkdirSync(path.join(root, 'mm3-planks'));
  fs.writeFileSync(path.join(root, 'mm3-planks', 'source.mm3plank.json'), JSON.stringify({
    laundered: true, launderSteps: 45, launderSeed: 0, launderCaption: 'acoustic guitar and vocals',
  }));
  const parsed = coverRenderSchema.parse({ ...input, expectedBackend: 'minimax-m3',
    mm3Cover: { plank: 'source.mm3plank', semanticOnly: true, trimSeconds: 12, arSeed: -1 } });
  const request = effectiveCoverRequest(parsed, { assetId: 'asset', sha256: 'sha' }, '/references/source.wav');
  assert.equal(request.mm3PlankSemanticOnly, true);
  assert.equal(request.mm3PlankTrimSeconds, 12);
  assert.equal(request.mm3ForceBias, '');
  assert.equal(request.mm3ForcePattern, undefined);
  assert.equal(request.mm3ForceContinue, false);
  assert.equal(effectiveCoverRequest(coverRenderSchema.parse({ ...parsed, mm3Cover: { ...parsed.mm3Cover, forceContinue: true } }),
    { assetId: 'asset', sha256: 'sha' }, '/references/source.wav').mm3ForceContinue, true);
  assert.equal(request.mm3A2aStrength, '');
  assert.equal(request.mm3PlankLaundered, true);
  assert.equal(request.mm3PlankLaunderSteps, 45);
  assert.equal(request.mm3PlankLaunderSeed, 0);
  assert.equal(request.mm3PlankLaunderCaption, 'acoustic guitar and vocals');
  // Existing API callers can still use the controls removed from the panel.
  assert.doesNotThrow(() => coverRenderSchema.parse({ ...parsed, mm3Cover: {
    ...parsed.mm3Cover, semanticOnly: false, soundStrength: 0.1, soundHold: 0.2,
    forceBias: 16, pattern: { prefixSeconds: 5 },
  } }));
});

test('MM3 cover modes map to guide fields, and a plank without a guide asks for a Re-encode', t => {
  const root = fs.mkdtempSync(path.resolve('.test-mm3-modes-'));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  t.mock.getter(config.data, 'audioDir', () => path.join(root, 'audio'));
  const planks = path.join(root, 'mm3-planks');
  fs.mkdirSync(planks);
  const render = (mm3Cover: Record<string, unknown>) => effectiveCoverRequest(coverRenderSchema.parse({ ...input,
    expectedBackend: 'minimax-m3', mm3Cover: { plank: 'src.mm3plank', semanticOnly: true, trimSeconds: 20, arSeed: -1, ...mm3Cover } }),
  { assetId: 'asset', sha256: 'sha' }, '/references/source.wav');
  // Pin, and drafts saved before modes existed, stay on the plank.
  assert.equal(render({}).mm3PlankPath, 'src.mm3plank');
  assert.equal(render({}).mm3GuidePath, undefined);
  assert.throws(() => render({ mode: 'follow' }), /Re-encode/);
  fs.writeFileSync(path.join(planks, 'src.guide'), '');
  const follow = render({ mode: 'follow-depth', strength: 0.9, candidates: 32, stateFix: 'depth' });
  assert.equal(follow.mm3PlankPath, '');
  assert.equal(follow.mm3GuidePath, 'src.guide');
  assert.equal(follow.mm3GuideOutside, -100);
  assert.equal(follow.mm3GuideStateFix, 1);
  assert.equal(follow.mm3GuideSeconds, 20);
  assert.equal(follow.mm3CoverMode, 'follow-depth');
  const product = render({ mode: 'product', weight: 1, candidates: 8 });
  assert.equal(product.mm3GuideProduct, 1);
  assert.equal(product.mm3GuideK, 8);
  assert.equal(product.mm3GuideStateFix, undefined);
  assert.throws(() => render({ mode: 'blend' }), /Re-encode/);
  fs.writeFileSync(path.join(planks, 'src.mm3hiddens'), '');
  const blend = render({ mode: 'blend', blend: 25, strength: 0.9, candidates: 32 });
  assert.equal(blend.mm3BlendPath, 'src.mm3hiddens');
  assert.equal(blend.mm3BlendAmount, 0.25);
});

test('YuE2: a score-only draft sends no recording and a musicxml cover; an audio draft carries the guide', () => {
  const abc = 'X:1\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\n% verse\nV: Vocal\nC8|\n';
  const yue2 = { ...input, expectedBackend: 'yue2' as const, targetArtistName: 'Band',
    engineParams: { ...input.engineParams, mm3RefinerEnabled: true, mm3RefinerMix: 0.5 },
    controls: { ...input.controls, guide: { scale: 0.4 } } };
  const only = effectiveCoverRequest(yue2, { assetId: '', sha256: '', scoreOnly: true, approvedAbc: abc }, '');
  assert.equal('sourceAudioUrl' in only, false);
  assert.deepEqual((only.yue2Cover as Record<string, unknown>).sourceKind, 'musicxml');
  assert.equal('guide' in (only.yue2Cover as object), false, 'a score has no recording to follow');
  assert.deepEqual([only.artist, only.mm3RefinerEnabled, only.mm3RefinerMix], ['Band', true, 0.5]);
  const audio = effectiveCoverRequest(yue2, { assetId: 'a', sha256: 's', approvedAbc: abc }, '/references/source.wav');
  assert.equal(audio.sourceAudioUrl, '/references/source.wav');
  assert.deepEqual((audio.yue2Cover as Record<string, unknown>).guide, { scale: 0.4 });
});

test('cover-open takes a score or an asset, never both; a score-only draft is refused by every other step', async () => {
  const s = setup();
  assert.throws(() => s.submit('cover-open', 'both', { assetId: '22222222-2222-4222-8222-222222222222', score: { abc: 'X:1\nK:C\nC|' } }));
  assert.throws(() => s.submit('cover-open', 'neither', {}));
  const job = s.submit('cover-open', 'score', { score: { abc: '  X:1\nK:C\nC|  ' } }).job;
  await s.jobs.settled();
  const opened = s.jobs.get(job.id).result as { documentId: string; revision: number };
  assert.deepEqual(s.documents.get(opened.documentId, 'owner').data.approvedAbc, 'X:1\nK:C\nC|');
  const t = s.submit('cover-transcribe', 'tx', { ...opened, force: false }).job;
  await s.jobs.settled();
  assert.equal(s.jobs.get(t.id).status, 'failed');
});

test('cover-build-save queues the kept build once, from the session params alone', async t => {
  const dir = fs.mkdtempSync(path.resolve('.test-cover-build-save-'));
  const previous = config.data.dir;
  config.data.dir = dir;
  t.after(() => { config.data.dir = previous; fs.rmSync(dir, { recursive: true, force: true }); });
  const wav = Buffer.alloc(44 + 1920);
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(2, 22);
  wav.writeUInt32LE(48000, 24); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(1920, 40);
  for (const b of listBackends().filter(x => x.id !== 'yue2' && x.releaseVram)) t.mock.method(b as Required<typeof b>, 'releaseVram', async () => {});
  const results = new Map<string, unknown[]>();
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    const u = new URL(String(url));
    if (u.pathname === '/yue2/synth') {
      const req = JSON.parse(String(init?.body)) as { seed?: number; codec_ids?: number[]; songs?: Array<{ seed: number }> };
      const id = String(results.size + 1);
      const seeds = req.songs?.map(x => x.seed) ?? [req.seed ?? 1];
      results.set(id, seeds.map((seed, song) => ({ song, seed: String(seed), noise_seed: String(seed), variation: 0,
        semantic_ids: [...(req.codec_ids ?? []), ...Array<number>(400).fill(1)], frames: (req.codec_ids?.length ?? 0) + 400 })));
      return Response.json({ id });
    }
    if (u.pathname === '/yue2/align') return Response.json({ words: [] });
    if (u.searchParams.has('result')) return new Response(new Uint8Array(wav), { headers: { 'content-type': 'audio/wav' } });
    return Response.json({ status: 'done', tracks: results.get(u.searchParams.get('id')!) });
  });
  const abc = ['X:1', 'M:3/4', 'L:1/8', 'Q:1/8=120', 'K:C', '% verse', 'V: Vocal', 'C6|D6|', ''].join('\n');
  const params = { title: 'Built', caption: 'ambient', lyrics: '[verse]\nfirst line here' };
  const made = createBuildSession(params, { style: 'ambient', cot: 'off', abc, lyrics: params.lyrics, lm_batch_size: 1, synth_batch_size: 1 }, 'owner');
  const s = setup();
  const attempt = () => s.submit('cover-build-save', `save-${s.items.size}-${Math.random()}`, { sessionId: made.id }).job;

  const early = attempt(); await s.jobs.settled();
  assert.equal(s.jobs.get(early.id).status, 'failed', 'nothing kept yet');
  assert.match(JSON.stringify(s.jobs.get(early.id).error), /Keep at least one take/);
  assert.equal(s.items.size, 0);

  generateBuildTakes(made.id, 'owner', 0, 1, 0);
  for (let i = 0; i < 400 && getBuildSession(made.id, 'owner').pending.length; i++) await new Promise(r => setTimeout(r, 5));
  const built = getBuildSession(made.id, 'owner');
  assert.equal(built.error, null);
  keepBuildTake(made.id, 'owner', built.takes[0].id, built.revision);

  const ok = attempt(); await s.jobs.settled();
  assert.equal(s.jobs.get(ok.id).status, 'succeeded', JSON.stringify(s.jobs.get(ok.id).error));
  const request = [...s.items.values()][0].request as Record<string, unknown>;
  assert.deepEqual(request.yue2Build, { session: made.id });
  assert.deepEqual([request.yue2BatchSize, request.yue2Variations, request.batchSize, request.randomSeed], [1, 1, 1, true]);
  assert.equal(request.title, 'Built');
});
