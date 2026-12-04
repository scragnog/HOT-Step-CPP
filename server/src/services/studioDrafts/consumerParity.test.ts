// Slice I consumer parity: what Create, Cover and Repaint mirror into their
// drafts.
// Request parity for resumed and applied drafts: ui/src/components/create/createContent.test.ts.
import test from 'node:test';
import assert from 'node:assert/strict';
import Database from 'better-sqlite3';
import { StudioDrafts, validateDraft, withoutStaleSourceResults } from './index.js';
import type { StudioDraftBody } from '../../contracts/studioDrafts.js';

// Each studio's mirrored keys at their UI defaults (CreatePanel, CoverStudio,
// RepaintStudio), so false, zero, null and '' all round-trip.
const DEFAULTS: StudioDraftBody[] = [
  { studio: 'create', backendId: 'ace-step', fields: {
    'hs-caption': '', 'hs-lyrics': '', 'hs-negative-prompt': '', 'hs-instrumental': false, 'hs-lora-trigger': '',
    'hs-beat-intro': false, 'hs-intro-bars': 2, 'hs-title': '', 'hs-artist': '', 'hs-subject': '', 'hs-bpm': 0,
    'hs-keyScale': '', 'hs-timeSignature': '', 'hs-duration': -1, 'hs-vocalLanguage': 'en', 'hs-vocalGender': '',
    'hs-sourceLatentUrl': '', 'hs-mm3CaptionSources': null, 'hs-yue2CaptionDataset': '',
    'hs-yue2CaptionSource:ds:dataset-1': { mode: 'track', selectedName: 'one' } } },
  { studio: 'cover', fields: Object.fromEntries(Object.entries({
    sourceFileName: '', sourceAudioUrl: '', sourceAssetId: '', sourceSongId: '', metadata: null, analysis: null,
    songArtist: '', songTitle: '', lyrics: '', lyricsSource: null, datasetAnalysis: false, selectedArtistId: null,
    selectedPreset: null, artistCaption: '', audioCoverStrength: 0.5, coverNoiseStrength: 0, coverNoiseMethod: '',
    tempoScale: 1, pitchShift: 0, bpmCorrection: 1, bpmOverride: null, keyOverride: null, noFsq: false,
    coverInstrumental: false, sourceLatentUrl: '', coverVocalLanguage: 'en', coverTimbreOverride: '', sepLevel: 1,
    sourceMode: 'musicxml', advancedMode: false, pairMode: 'pair', yue2Ar: 'ar.gguf', yue2Nar: 'nar.gguf',
    coverVoices: 'both', keepChords: true, coverTempoMode: 'set', coverBpm: 120, coverKeyShift: -7,
    coverCfgScale: 1, coverLyricSchedule: 'bias', captionMode: 'custom', sheetAbc: 'X:1\nK:C\nC',
    scoreSections: [{ start: 0, end: 4 }], scoreCuts: [], scoreTempoScale: { abc: 'X:1', factor: 1 }, sheetAudioUrl: '',
    approvedSheet: { abc: 'X:1', sourceId: 'source', sourceLabel: 'score', audioUrl: '', key: 'C' },
    selectedYue2ArtistId: 17, selectedYue2LyricsSetId: 23, coveringBand: 'Test band', buildMode: false, buildSessionId: '', draftName: 'Named draft',
  }).map(([k, v]) => [`cover-studio-${k}`, v])) },
  { studio: 'repaint', fields: Object.fromEntries(Object.entries({
    sourceSong: null, sourceAssetId: '', sourceAudioUrl: '', sourceName: '', regionStart: 0, regionEnd: 0,
    lyrics: '', repaintMode: 'balanced', crossfadeFrames: 10, styleCaption: '',
  }).map(([k, v]) => [`hs-repaint-${k}`, v])) },
];

test('each studio mirror passes draft validation and resumes byte-identical', () => {
  const store = new StudioDrafts(new Database(':memory:'));
  for (const body of DEFAULTS) {
    validateDraft(body);
    const saved = store.drafts.create('u', body, { origin: 'client' });
    assert.deepEqual(store.drafts.get(saved.id, 'u').body, body, body.studio);
  }
});

test('a resumed Create draft keeps its caption choices until its source changes', () => {
  const store = new StudioDrafts(new Database(':memory:'));
  const body = structuredClone(DEFAULTS[0]);
  body.fields['hs-mm3CaptionSources'] = { mode: 'track', selectedTitle: 'a', customCaption: 'mine', tracks: [{ title: 'a', caption: 'x' }] };
  const saved = store.drafts.create('u', body, { origin: 'client' });
  const edited = { ...body, fields: { ...body.fields, 'hs-caption': 'edited' } };
  // The PUT route's merge (routes/studioDrafts.ts).
  const kept = store.drafts.update(saved.id, 'u', saved.revision,
    (current: StudioDraftBody) => withoutStaleSourceResults(current, edited), { origin: 'client' });
  assert.deepEqual(kept.body.fields['hs-mm3CaptionSources'], body.fields['hs-mm3CaptionSources']);
  assert.equal(kept.body.fields['hs-caption'], 'edited');
  const moved = { ...edited, fields: { ...edited.fields, 'hs-sourceLatentUrl': '/latents/other.npy' } };
  const reset = store.drafts.update(saved.id, 'u', kept.revision,
    (current: StudioDraftBody) => withoutStaleSourceResults(current, moved), { origin: 'client' });
  assert.equal(Object.hasOwn(reset.body.fields, 'hs-mm3CaptionSources'), false);
  assert.equal(reset.body.fields['hs-caption'], 'edited');
});
