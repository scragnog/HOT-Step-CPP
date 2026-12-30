import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
import { createDraftMirror } from '@/services/studioDraftMirror';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import { queryClient } from '@/queries/client';
import { leadSheetReadinessPath, leadSheetScoreUpdate } from './leadSheetSource';

// Execute the actual orchestration handlers without importing the studio's audio/CSS dependencies.
function handler(name: 'locked' | 'saveLocked', state: Record<string, unknown>): boolean;
function handler(name: string, state: Record<string, unknown>): () => Promise<void>;
function handler(name: string, state: Record<string, unknown>): boolean | (() => Promise<void>) {
  const source = ts.createSourceFile('CoverStudio.tsx', readFileSync(new URL('../CoverStudio.tsx', import.meta.url), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  let arrow: ts.Expression | undefined;
  const visit = (node: ts.Node) => {
    if (ts.isVariableDeclaration(node) && node.name.getText(source) === name) arrow = node.initializer;
    if (name === 'autoStart' && ts.isCallExpression(node) && node.expression.getText(source) === 'useEffect'
      && node.arguments[0]?.getText(source).includes('void handleTranscribe()')) arrow = node.arguments[0];
    if ((name === 'locked' || name === 'saveLocked') && ts.isJsxSelfClosingElement(node) && node.tagName.getText(source) === 'SavedCovers') {
      const lock = node.attributes.properties.find(p => ts.isJsxAttribute(p) && p.name.getText(source) === name);
      if (lock && ts.isJsxAttribute(lock) && lock.initializer && ts.isJsxExpression(lock.initializer)) arrow = lock.initializer.expression;
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
  assert.ok(arrow, name);
  const body = ts.transpileModule(`const run = ${arrow.getText(source)}; return run;`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
  }).outputText;
  return new Function('state', `with (state) { ${body} }`)(state);
}

test('readiness queries reach the complete mounted API route for default and explicit sources', async () => {
  const original = globalThis.fetch;
  const urls: string[] = [];
  globalThis.fetch = async url => {
    urls.push(String(url));
    return new Response(JSON.stringify({ source: 'sheetsage2', ready: true }));
  };
  queryClient.clear();
  try {
    for (const source of [undefined, 'sheetsage2', 'sheetsage2-refined', 'muscriptor', 'yourmt3-chordnet'] as const) {
      await queryClient.query(snapshotOptions('cover', leadSheetReadinessPath(source)));
      assert.equal(urls.at(-1), `/api/yue2-cover/readiness${source ? `?source=${source}` : ''}`);
    }
  } finally { globalThis.fetch = original; queryClient.clear(); }
});

test('a library transcription retains its draft, then approval and source change use successive revisions', async () => {
  const calls: unknown[][] = [];
  const state: Record<string, any> = {
    token: 'session', sourceAudioUrl: '/audio/library.wav', sourceAssetId: '', sourceSongId: 'library',
    coverDraftId: '', coverDraftRevision: 0, sourceChangeRef: { current: false },
    sourceKey: 'library-source', sourceKeyRef: { current: 'library-source' }, sourceLookupRef: { current: 1 },
    sheetRequestRef: { current: 0 }, coverWorkflowJobRef: { current: '' }, sourceHydratedRef: { current: '' },
    sheetAbc: '', dettatoRepair: true, selectedSource: 'sheetsage2', advancedMode: false, heartmulaMode: false,
    sourceMode: 'audio', sourceFileName: 'library.wav', sheetPreparing: false, approvedSheet: null,
    prepareYue2Source: async () => ({ audioUrl: '/audio/library.wav', songId: 'library' }),
    apiClient: { get: async () => new Blob(['audio']) },
    uploadMut: { mutateAsync: async () => ({ asset_id: 'library-asset' }) },
    leadSheetScoreUpdate,
    coverWorkflowApi: {
      open: async () => ({ job: { id: 'open' } }),
      transcribe: async (...args: unknown[]) => { calls.push(['transcribe', ...args]); return { job: { id: 'transcribe' } }; },
      approveScore: async (...args: unknown[]) => {
        calls.push(['approve', ...args]); return { document: { revision: 3 }, abc: 'score', sourceId: 'asset', sourceLabel: 'library' };
      },
      source: async (...args: unknown[]) => { calls.push(['source', ...args]); return { job: { id: 'source' } }; },
    },
    waitForCoverJob: async (id: string) => ({ result: id === 'open'
      ? { documentId: 'library-draft', revision: 1, leadSheetSource: 'sheetsage2' }
      : id === 'transcribe' ? { documentId: 'library-draft', revision: 2, abc: 'score' }
      : { documentId: 'library-draft', revision: 4, leadSheetSource: 'muscriptor' } }),
  };
  for (const name of ['SheetError', 'SheetActivity', 'PendingTranscription', 'CoverDraftId', 'CoverDraftRevision', 'ApprovedSheet', 'SheetAbc',
    'ScoreSections', 'SheetScoreSource', 'ChordQuality', 'LeadSheetSource', 'SheetAudioUrl', 'SourceChanging']) {
    const key = name[0].toLowerCase() + name.slice(1);
    state[`set${name}`] = (value: unknown) => { state[key] = value; };
  }
  state.acceptTranscript = (abc: string) => { state.sheetAbc = abc; };
  await handler('handleTranscribe', state)();
  assert.equal(state.sheetError, '');
  assert.equal(state.coverDraftId, 'library-draft');
  assert.equal(state.coverDraftRevision, 2);
  await handler('handleApproveSheet', state)();
  assert.equal(state.sheetError, '');
  assert.equal(state.coverDraftRevision, 3);
  assert.ok(state.approvedSheet);
  await (handler('changeLeadSheetSource', state) as (choice: string) => Promise<void>)('muscriptor');
  assert.equal(state.sheetError, '');
  assert.deepEqual(calls, [
    ['transcribe', 'library-draft', 1, false, true], ['approve', 'library-draft', 2, 'score'],
    ['source', 'library-draft', 3, 'muscriptor'],
  ]);
  assert.equal(state.coverDraftRevision, 4);
  assert.equal(state.leadSheetSource, 'muscriptor');
  assert.equal(state.approvedSheet, null);
  assert.equal(state.sheetAbc, '');
});

test('a restored recording that changes the source key does not start transcription', () => {
  let calls = 0;
  const state = {
    leadSheetMode: true, token: 'session', sourceMode: 'audio', sourceAudioUrl: '/audio/previous.wav',
    sourceAssetId: '',
    isUploading: false, isAnalyzing: false, sourceChanging: false, sheetAbc: '', sheetPreparing: false,
    sheetJobId: '', readiness: { ready: true }, handleTranscribe: () => { state.pendingTranscription = null; calls++; },
    pendingTranscription: null as number | null, sourceLookupRef: { current: 1 },
  };
  const run = handler('autoStart', state);
  run();
  assert.equal(calls, 0);
  state.pendingTranscription = 1;
  state.isAnalyzing = true;
  run();
  assert.equal(calls, 0);
  state.isAnalyzing = false;
  run();
  run();
  assert.equal(calls, 1);
});

test('Saved covers and New stay available during transcription, including its temporary upload', () => {
  const state = { sheetActivity: 'transcribe', sheetPreparing: true, sourceChanging: false, isUploading: false,
    preparingRenders: 0, scoreDetailsSaving: false, build: { busy: false } };
  assert.equal(handler('locked', state), false);
  assert.equal(handler('saveLocked', state), true);
  assert.equal(handler('locked', { ...state, isUploading: true }), false);
  assert.equal(handler('locked', { ...state, sheetActivity: 'approve' }), true);
  assert.equal(handler('locked', { ...state, isGenerating: true }), false, 'a queued render holds its own request');
  assert.equal(handler('locked', { ...state, preparingRenders: 1 }), true, 'its draft is still being made');
});

test('opening a saved cover cancels only after confirmation and ignores a late same-source transcript', async () => {
  const cancelled: string[] = [];
  let finish!: (value: unknown) => void;
  const response = new Promise(resolve => { finish = resolve; });
  const state: Record<string, any> = {
    token: 'session', sourceAudioUrl: '/audio/same.wav', sourceAssetId: 'asset', sourceChangeRef: { current: false },
    sourceKey: 'same', sourceKeyRef: { current: 'same' }, sourceLookupRef: { current: 1 },
    coverDraftId: 'draft', coverDraftRevision: 1, advancedMode: false, dettatoRepair: true, sheetAbc: '',
    sheetRequestRef: { current: 0 }, coverWorkflowJobRef: { current: '' }, sheetJobRef: { current: '' },
    coverOpenRef: { current: 0 }, captionRequestRef: { current: 0 }, presetRequestRef: { current: 0 },
    captionJobRef: { current: '' }, scoreDraftRef: { current: null }, playScore: () => {},
    coverWorkflowApi: { transcribe: async () => ({ job: { id: 'old' } }) },
    waitForCoverJob: () => response, workflowApi: { cancel: async (id: string) => { cancelled.push(id); } },
    leadSheetScoreUpdate, acceptTranscript: (abc: string) => { state.sheetAbc = abc; },
  };
  for (const name of ['SheetError', 'PendingTranscription', 'SheetActivity', 'SheetJobId', 'SheetJob',
    'BgCaptionPending', 'HeartmulaErrorOf', 'CompletedSource', 'ScoreHighlight', 'ActiveSectionOf',
    'ScoreDetailsConfirm', 'Replaced', 'CoverDraftRevision', 'ApprovedSheet']) {
    state[`set${name}`] = (value: unknown) => { state[name[0].toLowerCase() + name.slice(1)] = value; };
  }
  state.handleCancelSheet = handler('handleCancelSheet', state);
  const reset = handler('resetCoverActivity', state);
  const running = handler('handleTranscribe', state)();
  await Promise.resolve();
  assert.equal(state.coverWorkflowJobRef.current, 'old');
  const mirror = createDraftMirror({ api: {} as never, pointer: { read: () => null, write: () => {} },
    onError: message => { if (message) assert.fail(message); } });
  const load = (confirm: boolean) => mirror.load('saved', {
    current: () => ({ studio: 'cover', fields: { 'cover-studio-lyrics': 'unsaved' } }),
    get: async () => ({ document: { id: 'saved', revision: 1, kind: 'draft', updatedAt: 1, createdAt: 1,
      schemaVersion: 1, provenance: { origin: 'client', at: 1 },
      body: { studio: 'cover', fields: { 'cover-studio-sheetAbc': 'saved score' } } }, sourceError: null }),
    confirm: () => confirm,
    apply: body => { reset(); state.sheetAbc = body.fields['cover-studio-sheetAbc']; },
  });
  assert.equal(await load(false), false);
  assert.equal(cancelled.length, 0);
  assert.equal(await load(true), true);
  assert.deepEqual(cancelled, ['old']);
  assert.equal(state.sheetActivity, null);
  assert.equal(state.sheetError, '');
  state.coverWorkflowJobRef.current = 'new';
  finish({ result: { revision: 2, abc: 'late' } });
  await running;
  assert.equal(state.sheetAbc, 'saved score');
  assert.equal(state.coverDraftRevision, 1);
  assert.equal(state.coverWorkflowJobRef.current, 'new');
});
