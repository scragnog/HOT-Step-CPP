import test from 'node:test';
import assert from 'node:assert/strict';
import Database from 'better-sqlite3';
import fs from 'node:fs';
import path from 'node:path';
import { expectedBackendMismatch, fillGeneratedSongMetadata, markGenerationJobCancelled, setGenerationJobLedgerForTests } from './generate.js';
import { GenerationJobLedger } from '../services/generation/jobLedger.js';

test('expectedBackendMismatch is null when the caller named no expectation', () => {
  assert.equal(expectedBackendMismatch({}, 'ace'), null);
  assert.equal(expectedBackendMismatch({ backend: 'yue2' }, 'ace'), null); // backend is log-only, not read here
  assert.equal(expectedBackendMismatch(null, 'ace'), null);
  assert.equal(expectedBackendMismatch(undefined, 'ace'), null);
});

test('expectedBackendMismatch is null when the expectation already matches the active backend', () => {
  assert.equal(expectedBackendMismatch({ expectedBackend: 'ace' }, 'ace'), null);
});

test('expectedBackendMismatch reports both ids when the active backend moved on', () => {
  assert.deepEqual(
    expectedBackendMismatch({ expectedBackend: 'yue2' }, 'ace'),
    { expectedBackend: 'yue2', activeBackend: 'ace' },
  );
});

test('expectedBackendMismatch ignores a non-string expectedBackend rather than comparing it', () => {
  for (const bad of [42, true, {}, [], null]) {
    assert.equal(expectedBackendMismatch({ expectedBackend: bad }, 'ace'), null);
  }
});

test('a job cancelled before its lane turn stays cancelled across a restart', () => {
  const db = new Database(':memory:');
  const ledger = new GenerationJobLedger(db);
  setGenerationJobLedgerForTests(ledger);
  try {
    const job = { id: 'waiting', userId: 'u', createdAt: Date.now(), status: 'pending' } as Parameters<typeof markGenerationJobCancelled>[0];
    ledger.opened(job);
    markGenerationJobCancelled(job);
    assert.equal(job.status, 'cancelled');
    // Restart before the lane ever ran the job: a new process opens the same database.
    assert.equal(new GenerationJobLedger(db).get('waiting')!.status, 'cancelled');
  } finally { setGenerationJobLedgerForTests(null); }
});

test('a direct YuE2 submission with a Prepare document is checked, then queued without it', async () => {
  const { withoutPrepareDocument } = await import('./generate.js');
  const { structureHash } = await import('../contracts/yue2Prepare.js');
  const abc = ['X:1', 'K:C', '% intro', 'V: Vocal', 'Z|', '% verse', 'V: Vocal', 'C4|'].join(String.fromCharCode(10));
  const hash = structureHash(abc);
  const doc = { version: 2, sourceKey: 'xml', abc, sectionIds: ['s1', 's2'], paste: '',
    blocks: [{ id: 'b1', text: 'hello', tag: 'Verse' }],
    assignments: { s1: { kind: 'instrumental' }, s2: { kind: 'words', blockIds: ['b1'] } },
    excluded: [], lyricRevision: 1, flagged: [], nextId: 4,
    confirmed: { structure: { structureHash: hash }, lyrics: { structureHash: hash, lyricRevision: 1 } } };
  const lyrics = ['[intro]', '', '[verse]', 'hello'].join(String.fromCharCode(10));
  const params = { backend: 'yue2', yue2Abc: abc, lyrics, instrumental: false, yue2Prepare: doc };
  const ok = withoutPrepareDocument(params);
  assert.ok('submission' in ok);
  assert.equal(ok.submission.yue2Prepare, undefined);
  assert.equal(ok.submission.lyrics, lyrics);
  const error = (p: object) => { const r = withoutPrepareDocument(p); return 'error' in r ? r.error : ''; };
  assert.match(error({ ...params, yue2Prepare: { ...doc, lyricRevision: 2 } }), /Confirm the lyrics/);
  assert.match(error({ ...params, yue2Abc: abc.replace('C4|', 'E4|') }), /score changed/);
  assert.match(error({ ...params, lyrics: '[verse]' }), /not the confirmed Prepare lyrics/);
  assert.match(error({ ...params, instrumental: true }), /turn off Instrumental/);
  // Callers without a document are untouched.
  const plain = { backend: 'yue2', yue2Abc: abc, lyrics: 'anything' };
  assert.deepEqual(withoutPrepareDocument(plain), { submission: plain });
});


test('automatic metadata fills missing fields independently and skips a complete plan', async t => {
  const { db, dir, read, put } = metadataFixture(t);
  put.run('plan', 'u', '/audio/track.wav', 90, 'D Major');
  put.run('tempo-only', 'u', '/audio/track.wav', 91, '');
  put.run('key-only', 'u', '/audio/track.wav', 0, 'E Minor');
  put.run('blank', 'u', '/audio/track.wav', null, null);
  const analyze = async () => ({ bpm: 123, key: 'F#', scale: 'minor', loudness: null, danceability: null });

  assert.equal(await fillGeneratedSongMetadata(db, dir, 'u', 'plan', async () => assert.fail('Plan already complete')), false);
  assert.equal(await fillGeneratedSongMetadata(db, dir, 'other', 'blank', async () => assert.fail('Wrong owner')), false);
  for (const id of ['tempo-only', 'key-only', 'blank']) {
    assert.equal(await fillGeneratedSongMetadata(db, dir, 'u', id, analyze), true);
  }
  assert.deepEqual(read.get('plan'), { bpm: 90, key_scale: 'D Major' });
  assert.deepEqual(read.get('tempo-only'), { bpm: 91, key_scale: 'F# Minor' });
  assert.deepEqual(read.get('key-only'), { bpm: 123, key_scale: 'E Minor' });
  assert.deepEqual(read.get('blank'), { bpm: 123, key_scale: 'F# Minor' });
});

test('automatic metadata respects edits and audio replacements made during measurement', async t => {
  const { db, dir, read, put } = metadataFixture(t);
  put.run('edited', 'u', '/audio/track.wav', 0, '');
  put.run('replaced', 'u', '/audio/track.wav', 0, '');
  put.run('failed', 'u', '/audio/track.wav', 0, '');
  const estimate = { bpm: 125, key: 'E', scale: 'minor', loudness: null, danceability: null };

  assert.equal(await fillGeneratedSongMetadata(db, dir, 'u', 'edited', async () => {
    db.prepare("UPDATE songs SET bpm = 95 WHERE id = 'edited'").run();
    return estimate;
  }), true);
  assert.deepEqual(read.get('edited'), { bpm: 95, key_scale: 'E Minor' });

  assert.equal(await fillGeneratedSongMetadata(db, dir, 'u', 'replaced', async () => {
    db.prepare("UPDATE songs SET audio_url = '/audio/new.wav' WHERE id = 'replaced'").run();
    return estimate;
  }), false);
  assert.deepEqual(read.get('replaced'), { bpm: 0, key_scale: '' });

  await assert.rejects(fillGeneratedSongMetadata(db, dir, 'u', 'failed', async () => null), /Essentia could not/);
  assert.deepEqual(read.get('failed'), { bpm: 0, key_scale: '' });
});

function metadataFixture(t: { after: (callback: () => void) => void }) {
  const db = new Database(':memory:');
  const dir = fs.mkdtempSync(path.resolve('.test-generated-metadata-'));
  t.after(() => {
    db.close();
    fs.unlinkSync(path.join(dir, 'track.wav'));
    fs.rmdirSync(dir);
  });
  fs.writeFileSync(path.join(dir, 'track.wav'), '');
  db.exec('CREATE TABLE songs (id TEXT PRIMARY KEY, user_id TEXT, audio_url TEXT, bpm INTEGER, key_scale TEXT)');
  return {
    db, dir,
    read: db.prepare('SELECT bpm, key_scale FROM songs WHERE id = ?'),
    put: db.prepare('INSERT INTO songs VALUES (?, ?, ?, ?, ?)'),
  };
}
