import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import Database from 'better-sqlite3';
import { StudioDrafts, validateDraft } from './index.js';
import { recordAudioAsset } from '../assets/audioAssets.js';

function fixture() {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'cover-setup-'));
  fs.mkdirSync(path.join(dataDir, 'references'));
  fs.writeFileSync(path.join(dataDir, 'references', 'src.wav'), 'x');
  const db = new Database(':memory:');
  db.exec(`CREATE TABLE songs (id TEXT, user_id TEXT, title TEXT, lyrics TEXT, caption TEXT, backend TEXT, generation_params TEXT);
    CREATE TABLE artists (id INTEGER PRIMARY KEY, name TEXT);
    CREATE TABLE workflow_jobs (user_id TEXT, kind TEXT, status TEXT, input TEXT, result TEXT);
    INSERT INTO artists VALUES (7, 'Target')`);
  const store = new StudioDrafts(db);
  const asset = recordAudioAsset(db, { userId: 'u', url: '/references/src.wav', filename: 'src.wav', size: 1, sha256: 'a' });
  const song = (id: string, params: object, backend: string) => db.prepare('INSERT INTO songs VALUES (?,?,?,?,?,?,?)')
    .run(id, 'u', 'Tune (Original Cover)', 'row words', 'row style', backend, JSON.stringify(params));
  const open = (id: string) => store.coverSetup('u', id, { dataDir,
    audioPath: url => path.join(dataDir, url.replace(/^\//, '')) });
  return { db, dataDir, asset, song, open };
}

test('a cover opens with the render\'s own choices, and says when the source is gone', () => {
  const s = fixture();
  try {
    s.song('one', { source: 'cover-studio', sourceAudioUrl: '/references/src.wav', sourceArtist: 'Original',
      artistName: 'Target', lyrics: 'sung', style: 'warm', seed: 5, tempoScale: 1.1 }, 'ace');
    s.db.prepare('INSERT INTO workflow_jobs VALUES (?,?,?,?,?)').run('u', 'cover-render', 'succeeded',
      JSON.stringify({ title: 'Tune', artistName: 'Original', targetArtistName: 'Target', lyrics: 'typed', caption: 'warm',
        instrumental: false, controls: { tempoScale: 1.1, audioCoverStrength: 0.7, pairMode: 'base' } }),
      JSON.stringify({ audio: { songIds: ['one'] } }));
    const { body, sourceMissing } = s.open('one');
    validateDraft(body);
    assert.equal(sourceMissing, false);
    assert.equal(body.backendId, 'ace');
    assert.equal(body.sourceAssetId, s.asset.id);
    assert.equal(body.fields['cover-studio-songArtist'], 'Original');
    assert.equal(body.fields['cover-studio-songTitle'], 'Tune');
    assert.equal(body.fields['cover-studio-lyrics'], 'typed');
    assert.equal(body.fields['cover-studio-audioCoverStrength'], 0.7);
    assert.equal(body.fields['cover-studio-selectedArtistId'], 7);

    fs.rmSync(path.join(s.dataDir, 'references', 'src.wav'));
    const gone = s.open('one');
    assert.equal(gone.sourceMissing, true);
    assert.equal(gone.body.sourceAssetId, undefined);
    assert.equal(gone.body.fields['cover-studio-sourceAudioUrl'], '');
    assert.equal(gone.body.fields['cover-studio-lyrics'], 'typed');
  } finally { fs.rmSync(s.dataDir, { recursive: true, force: true }); s.db.close(); }
});

test('a cover with no job record opens from the song alone', () => {
  const s = fixture();
  try {
    s.song('two', { source: 'cover-studio', backend: 'yue2', sourceArtist: 'Original', artistName: 'Target', lyrics: 'sung',
      caption: 'bright', yue2Abc: 'X:1', yue2Cot: 'melody',
      yue2Cover: { sourceId: '/references/src.wav', voices: 'vocal', tempo: 96, keyShift: 2, cfgScale: 1.5 },
      yue2Pick: { lmAdapterAr: 'ar.gguf', lmAdapterNar: 'nar.gguf' } }, 'yue2');
    const { body } = s.open('two');
    validateDraft(body);
    assert.equal(body.backendId, 'yue2');
    assert.equal(body.fields['cover-studio-songTitle'], 'Tune');
    assert.equal(body.fields['cover-studio-sheetAbc'], 'X:1');
    assert.equal(body.fields['cover-studio-coverTempoMode'], 'set');
    assert.equal(body.fields['cover-studio-coverBpm'], 96);
    assert.equal(body.fields['cover-studio-coverKeyShift'], 2);
    assert.equal(body.fields['cover-studio-pairMode'], 'custom');
    assert.equal(body.fields['cover-studio-coveringBand'], 'Target');
    s.song('plain', { source: 'create' }, 'ace');
    assert.throws(() => s.open('plain'), /did not make/);
    assert.throws(() => s.open('missing'), /not found/);
  } finally { fs.rmSync(s.dataDir, { recursive: true, force: true }); s.db.close(); }
});
