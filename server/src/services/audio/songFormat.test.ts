import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { AddressInfo } from 'node:net';

const dataDir = fs.mkdtempSync(path.resolve('.test-song-format-'));
process.env.DATA_DIR = dataDir;
const { config, parseSongSaveFormat, reloadEnvConfig } = await import('../../config.js');
const { encodeFlac, editFiles, flacInfo, readAudioAsWav, storeRenders } = await import('./songFormat.js');
const { parseWav, wavHeader } = await import('../streamSessions/wav.js');
const { getPeaks } = await import('./peaks.js');
const { cropWavFile, fadeWavFile } = await import('../audioCrop.js');
const { decodeWavMono } = await import('../audioActivity.js');
const { ensureEngineFormat, engineFormatPath } = await import('../audioConvert.js');
const { runPostProcessingChain } = await import('../generation/postProcessing.js');
const { initDb, closeDb, getDb } = await import('../../db/database.js');

const audioDir = path.join(dataDir, 'audio');
assert.equal(config.data.audioDir, audioDir, 'test must use its isolated library');
fs.mkdirSync(audioDir, { recursive: true });
const at = (name: string) => path.join(audioDir, name);
const RATE = 44100;

/** Two seconds of stereo tone plus noise, in the three layouts the app renders. */
function makeWav(kind: 's16' | 's24' | 'f32', peak = 0.9): Buffer {
  const frames = RATE * 2;
  const bytes = kind === 's16' ? 2 : kind === 's24' ? 3 : 4;
  const data = Buffer.alloc(frames * 2 * bytes);
  let seed = 1;
  for (let i = 0; i < frames * 2; i++) {
    seed = (seed * 48271) % 2147483647;
    const v = i === 1000 ? peak : 0.5 * Math.sin(i / 40) + 0.3 * (seed / 2147483647 - 0.5);
    if (kind === 's16') data.writeInt16LE(Math.round(v * 32767), i * 2);
    else if (kind === 's24') data.writeIntLE(Math.round(v * 8388607), i * 3, 3);
    else data.writeFloatLE(v, i * 4);
  }
  return Buffer.concat([wavHeader({ audioFormat: kind === 'f32' ? 3 : 1, channels: 2, sampleRate: RATE, bitsPerSample: bytes * 8 }, data.length), data]);
}
function samples(wav: Buffer): Float32Array {
  const file = path.join(dataDir, 'mono.wav');
  fs.writeFileSync(file, wav);
  return decodeWavMono(file)!.samples;
}
const logs: string[] = [];
const log = (_level: string, message: string) => { logs.push(message); };
const edit = (name: string, change: (wav: string) => void) => editFiles([{ file: at(name), edit: change }]);
const store = (...names: string[]) => storeRenders(names.map(n => n && `/audio/${n}`), log);

test.beforeEach(() => {
  // reloadEnvConfig() can move the data folder; never run these against a real library.
  assert.equal(config.data.audioDir, audioDir);
  config.data.songSaveFormat = 'flac';
  logs.length = 0;
});

test('engine conversion follows edits to a float WAV in the library', async () => {
  const file = at('edited-float.wav');
  fs.writeFileSync(file, makeWav('f32'));
  const before = ensureEngineFormat(file);
  await edit('edited-float.wav', wav => cropWavFile(wav, 0, 1));
  const after = ensureEngineFormat(file);
  assert.ok(parseWav(after).frames < parseWav(before).frames);
  assert.ok(!fs.existsSync(file + '.engine.wav'));
});

test('external files and explicit cache directories keep their existing cache paths', () => {
  const external = path.join(dataDir, 'external.wav');
  const library = at('explicit.wav');
  const cache = path.join(dataDir, 'explicit-cache');
  fs.writeFileSync(external, makeWav('f32'));
  fs.writeFileSync(library, makeWav('f32'));
  assert.equal(engineFormatPath(external), external + '.engine.wav');
  assert.equal(engineFormatPath(library, cache), path.join(cache, 'explicit.wav.engine.wav'));
});

test('only an explicit flac turns the setting on', () => {
  for (const v of [undefined, '', 'wav', 'mp3', '1']) assert.equal(parseSongSaveFormat(v), 'wav');
  assert.equal(parseSongSaveFormat(' FLAC '), 'flac');
  const reload = (line: string) => { reloadEnvConfig(`DATA_DIR=${dataDir}\n${line}\n`); return config.data.songSaveFormat; };
  assert.equal(reload(''), 'wav');
  assert.equal(reload('SONG_SAVE_FORMAT=flac'), 'flac');
});

test('WAV setting leaves the render alone', async () => {
  config.data.songSaveFormat = 'wav';
  fs.writeFileSync(at('plain.wav'), makeWav('s16'));
  assert.deepEqual(await store('plain.wav'), ['/audio/plain.wav']);
  assert.ok(fs.existsSync(at('plain.wav')));
});

test('16- and 24-bit renders come back sample for sample, and URLs stay aligned', async () => {
  const s16 = makeWav('s16'), s24 = makeWav('s24');
  fs.writeFileSync(at('a.wav'), s16);
  fs.writeFileSync(at('b.wav'), s24);
  assert.deepEqual(await store('a.wav', '', 'b.wav'), ['/audio/a.flac', '', '/audio/b.flac']);
  assert.ok(!fs.existsSync(at('a.wav')) && !fs.existsSync(at('b.wav')));
  assert.ok(readAudioAsWav(at('a.flac')).equals(s16));
  assert.deepEqual(flacInfo(at('b.flac')), { sampleRate: RATE, channels: 2, bitsPerSample: 24, frames: RATE * 2 });
  assert.deepEqual(samples(readAudioAsWav(at('b.flac'))), samples(s24));
});

test('a float render is kept to 24 bits, and a second trip changes nothing', async () => {
  const f32 = makeWav('f32', 1);
  fs.writeFileSync(at('f.wav'), f32);
  assert.deepEqual(await store('f.wav'), ['/audio/f.flac']);
  const back = readAudioAsWav(at('f.flac'));
  const [was, is] = [parseWav(f32), parseWav(back)].map(w => new Float32Array(new Uint8Array(w.data).buffer));
  assert.equal(is.length, was.length);
  let worst = 0;
  for (let i = 0; i < was.length; i++) worst = Math.max(worst, Math.abs(was[i] - is[i]));
  assert.ok(worst <= 1 / 8388608, `off by ${worst}`);
  await edit('f.flac', () => {});
  assert.ok(readAudioAsWav(at('f.flac')).equals(back));
});

test('float audio FLAC would clip or cannot hold stays WAV', async () => {
  for (const [name, peak] of [['over', 1.2], ['under', -1.01], ['nan', NaN]] as const) {
    const wav = makeWav('f32', peak);
    fs.writeFileSync(at(`${name}.wav`), wav);
    assert.deepEqual(await store(`${name}.wav`), [`/audio/${name}.wav`]);
    assert.ok(fs.readFileSync(at(`${name}.wav`)).equals(wav));
    assert.match(logs.pop()!, /Kept .* as WAV: it peaks above full scale/);
  }
});

test('any failure keeps the WAV and leaves no FLAC or partial file', async (t) => {
  const wav = makeWav('s16');
  const kept = async (name: string, why: RegExp) => {
    assert.deepEqual(await store(`${name}.wav`), [`/audio/${name}.wav`]);
    assert.ok(fs.readFileSync(at(`${name}.wav`)).equals(wav));
    assert.deepEqual(fs.readdirSync(audioDir).filter(f => f.startsWith(`${name}.`)), [`${name}.wav`]);
    assert.match(logs.pop()!, why);
  };

  // A FLAC of other audio with the same length: only the sample check can tell.
  const other = Buffer.from(wav); other[5000] ^= 1;
  fs.writeFileSync(path.join(dataDir, 'other.wav'), other);
  await encodeFlac(path.join(dataDir, 'other.wav'), path.join(dataDir, 'other.flac'));
  fs.writeFileSync(at('verify.wav'), wav);
  const sync = t.mock.method(fs, 'fsyncSync', () => {
    const part = fs.readdirSync(audioDir).find(f => f.endsWith('.part'))!;
    fs.copyFileSync(path.join(dataDir, 'other.flac'), at(part));
  });
  await kept('verify', /does not decode to the same samples/);
  sync.mock.restore();

  fs.writeFileSync(at('locked.wav'), wav);
  const unlink = t.mock.method(fs, 'unlinkSync', () => { throw new Error('EBUSY'); });
  await kept('locked', /EBUSY/);
  unlink.mock.restore();
});

test('once the WAV is gone, the song points at the FLAC whatever else fails', async (t) => {
  const wav = makeWav('s16');
  fs.writeFileSync(at('log.wav'), wav);
  assert.deepEqual(await storeRenders(['/audio/log.wav'], () => { throw new Error('ENOSPC'); }), ['/audio/log.flac']);
  assert.ok(readAudioAsWav(at('log.flac')).equals(wav));

  fs.writeFileSync(at('gone.wav'), wav);
  const unlink = t.mock.method(fs, 'unlinkSync', (file: string) => { fs.rmSync(file); throw new Error('EIO'); });
  assert.deepEqual(await store('gone.wav'), ['/audio/gone.flac']);
  unlink.mock.restore();
  assert.ok(readAudioAsWav(at('gone.flac')).equals(wav));
});

test('an existing FLAC is never replaced', async () => {
  for (const name of ['c', 'c_mastered']) {
    fs.writeFileSync(at(`${name}.flac`), 'other audio');
    fs.writeFileSync(at(`${name}.wav`), makeWav('s16'));
    assert.deepEqual(await store(`${name}.wav`), [`/audio/${name}.wav`]);
    assert.equal(fs.readFileSync(at(`${name}.flac`), 'utf8'), 'other audio');
  }
});

test('a group edit changes every file or none', async (t) => {
  for (const ext of ['wav', 'flac']) {
    const names = [`g1.${ext}`, `g2.${ext}`];
    for (const n of ['g1', 'g2']) fs.writeFileSync(at(`${n}.wav`), makeWav('s16'));
    if (ext === 'flac') await store('g1.wav', 'g2.wav');
    const before = names.map(n => fs.readFileSync(at(n)));
    const crop = (commit?: () => void, last = (wav: string) => { cropWavFile(wav, 0, 1); }) => editFiles([
      { file: at(names[0]), edit: wav => { cropWavFile(wav, 0, 1); } }, { file: at(names[1]), edit: last }], commit);
    const untouched = () => {
      assert.deepEqual(names.map(n => fs.readFileSync(at(n)).equals(before[names.indexOf(n)])), [true, true]);
      assert.deepEqual(fs.readdirSync(audioDir).filter(f => /^g\d\./.test(f)).sort(), names);
    };

    await assert.rejects(crop(undefined, () => { throw new Error('bad edit'); }), /bad edit/);
    untouched();
    await assert.rejects(crop(() => { throw new Error('database is locked'); }), /database is locked/);
    untouched();

    // Another program holds the second file: no rename over it, and no write into it.
    const real = { rename: fs.renameSync, copy: fs.copyFileSync };
    const held = (to: unknown) => { if (to === at(names[1])) throw new Error('EBUSY'); };
    const mocks = [
      t.mock.method(fs, 'renameSync', (from: string, to: string) => { held(to); real.rename(from, to); }),
      t.mock.method(fs, 'copyFileSync', (from: string, to: string) => { held(to); real.copy(from, to); }),
    ];
    await assert.rejects(crop(), /EBUSY/);
    untouched();
    for (const m of mocks) m.mock.restore();

    // Replaced, but the disk does not confirm it, neither then nor when it is put back.
    const open = fs.openSync;
    const flush = t.mock.method(fs, 'openSync', (file: string, flags: string) => {
      if (file === at(names[0]) && flags === 'r+') throw new Error('EIO');
      return open(file, flags);
    });
    await assert.rejects(crop(), /^Error: EIO$/);
    untouched();
    flush.mock.restore();

    // A file that can be neither replaced nor put back: its audio stays in the named backup.
    let writes = 0;
    const stuck = (from: string, to: string) => { if (to === at(names[0]) && writes++) throw new Error('EBUSY'); real.copy(from, to); };
    const broken = [t.mock.method(fs, 'renameSync', stuck), t.mock.method(fs, 'copyFileSync', stuck)];
    await assert.rejects(crop(() => { throw new Error('database is locked'); }), (err: Error) => {
      const backup = /before the edit is in (\S+)$/.exec(err.message)![1];
      assert.ok(fs.readFileSync(at(backup)).equals(before[0]));
      fs.rmSync(at(backup));
      return true;
    });
    for (const m of broken) m.mock.restore();
    fs.writeFileSync(at(names[0]), before[0]);
    untouched();

    // The player streaming a file is no obstacle.
    const reader = fs.openSync(at(names[1]), 'r');
    try { await crop(); } finally { fs.closeSync(reader); }
    for (const n of names) assert.equal(parseWav(readAudioAsWav(at(n))).frames, RATE);
    assert.deepEqual(fs.readdirSync(audioDir).filter(f => /^g\d\./.test(f)).sort(), names);
    for (const n of names) fs.rmSync(at(n));
  }
});

test('readers and edits give a FLAC song what they give its WAV', async () => {
  const wav = makeWav('s16');
  for (const n of ['w.wav', 'x.wav']) fs.writeFileSync(at(n), wav);
  await store('x.wav');

  const envelope = (name: string) => { const p = getPeaks(at(name)); return [p.unsupported, p.duration, p.sampleRate, p.channels, p.min, p.max]; };
  assert.deepEqual(envelope('x.flac'), envelope('w.wav'));
  assert.deepEqual(decodeWavMono(at('x.flac')), decodeWavMono(at('w.wav')));
  assert.ok(ensureEngineFormat(at('x.flac')).equals(ensureEngineFormat(at('w.wav'))));

  const cropped = cropWavFile(at('w.wav'), 0.25, 1.5);
  await edit('x.flac', f => { assert.deepEqual(cropWavFile(f, 0.25, 1.5), cropped); });
  fadeWavFile(at('w.wav'), 'out', 0.5, 'linear');
  await edit('x.flac', f => { fadeWavFile(f, 'out', 0.5, 'linear'); });
  const edited = fs.readFileSync(at('w.wav'));
  assert.ok(readAudioAsWav(at('x.flac')).equals(edited));
  // The engine copy is keyed by the file's state, so it follows the edit.
  assert.ok(ensureEngineFormat(at('x.flac')).equals(edited));
  assert.deepEqual(fs.readdirSync(audioDir).filter(f => f.startsWith('x.')), ['x.flac']);

  const chain = async (name: string) => {
    const r = await runPostProcessingChain([`/audio/${name}`], { gainOffsetDb: -3, qualityEvalEnabled: true, qualityEvalTarget: 'both' } as never,
      1, 'test', () => {}, () => {});
    return [r.masteredUrls, r.qualityScores, fs.readFileSync(at(`${path.parse(name).name}_mastered.wav`))];
  };
  const [fromFlac, flacScores, flacMaster] = await chain('x.flac');
  const [, wavScores, wavMaster] = await chain('w.wav');
  assert.deepEqual(fromFlac, ['/audio/x_mastered.wav']);
  assert.deepEqual(flacScores, wavScores);
  assert.deepEqual(flacMaster, wavMaster);
});

test('crop, fade, download and mastering routes take a FLAC song', async (t) => {
  const express = (await import('express')).default;
  const { default: authRoutes } = await import('../../routes/auth.js');
  const { default: songRoutes } = await import('../../routes/songs.js');
  const { default: downloadRoutes } = await import('../../routes/download.js');
  const { default: masteringRoutes } = await import('../../routes/mastering.js');
  initDb();
  t.after(closeDb);
  const app = express();
  app.use(express.json());
  app.use('/api/auth', authRoutes);
  app.use('/api/songs', songRoutes);
  app.use('/api/download', downloadRoutes);
  app.use('/api/mastering', masteringRoutes);
  const server = app.listen(0, '127.0.0.1');
  t.after(() => new Promise<void>((resolve, reject) => server.close(err => err ? reject(err) : resolve())));
  await new Promise<void>(resolve => server.once('listening', resolve));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api`;
  const { token, user } = await (await fetch(`${base}/auth/auto`)).json();

  const wav = makeWav('s16');
  fs.writeFileSync(at('r.wav'), wav);
  await store('r.wav');
  const get = async (q: string) => Buffer.from(await (await fetch(`${base}/download/none?audioUrl=/audio/r.flac&${q}`)).arrayBuffer());
  assert.ok((await get('format=wav')).equals(wav));
  const mp3 = await get('format=mp3');
  assert.ok(mp3.toString('latin1', 0, 3) === 'ID3' || mp3[0] === 0xff, 'an MP3, not a renamed FLAC');

  getDb().prepare("INSERT INTO songs (id, user_id, title, audio_url, duration) VALUES ('s1', ?, 'T', '/audio/r.flac', 2)").run(user.id);
  const post = (route: string, body: object) => fetch(`${base}/${route}`, { method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify(body) });
  const crop = () => post('songs/s1/crop', { inPoint: 0.5, outPoint: 2 });
  const [first, second] = await Promise.all([crop(), crop()]);
  assert.deepEqual([first.status, second.status].sort(), [200, 409]);
  assert.equal(flacInfo(at('r.flac')).frames, RATE * 1.5);

  // A master that cannot be edited fails the request with nothing changed, so a retry edits once.
  const row = (id: string) => getDb().prepare('SELECT audio_url, mastered_audio_url, duration FROM songs WHERE id = ?').get(id) as
    { audio_url: string; mastered_audio_url: string; duration: number };
  fs.writeFileSync(at('r_mastered.wav'), 'not audio');
  fs.writeFileSync(at('r.lrc'), '[00:01.00] a\n');
  fs.writeFileSync(at('r.lyrics.json'), JSON.stringify({ lines: [{ start: 1, end: 1.2, words: [{ word: 'a', start: 1, end: 1.2 }] }] }));
  getDb().prepare("UPDATE songs SET mastered_audio_url = '/audio/r_mastered.wav' WHERE id = 's1'").run();
  const files = () => ['r.flac', 'r_mastered.wav', 'r.lrc', 'r.lyrics.json'].map(n => createHash('md5').update(fs.readFileSync(at(n))).digest('hex'));
  const before = files();
  const cut = () => post('songs/s1/crop', { inPoint: 0.25, outPoint: 1.5 });
  const fade = () => post('songs/s1/fade', { kind: 'out', lengthSec: 0.5, curve: 'linear' });
  for (const request of [cut, fade]) assert.equal((await request()).status, 500);
  assert.deepEqual(files(), before);
  assert.equal(row('s1').duration, 1.5);
  fs.writeFileSync(at('r_mastered.wav'), readAudioAsWav(at('r.flac')));

  // Bounds JavaScript would quietly turn into numbers are refused before anything is edited.
  const ready = files();
  for (const [inPoint, outPoint] of [['0.25', 1.5], [0.25, '1.5'], [false, 1.5], [[0.25], 1.5], [{}, 1.5], [null, 1.5]]) {
    assert.equal((await post('songs/s1/crop', { inPoint, outPoint })).status, 400, JSON.stringify([inPoint, outPoint]));
  }
  assert.deepEqual(files(), ready);
  assert.equal(row('s1').duration, 1.5);

  // A disk that fills up halfway through the word timings stops the crop, and the good ones stay.
  const write = fs.writeFileSync;
  const full = t.mock.method(fs, 'writeFileSync', (file: string, data: string, options: never) => {
    if (!String(file).includes('r.lyrics.json')) return write(file, data, options);
    write(file, data.slice(0, 10));
    throw new Error('ENOSPC');
  });
  assert.equal((await cut()).status, 500);
  full.mock.restore();
  assert.deepEqual(files(), ready);
  assert.equal(row('s1').duration, 1.5);

  for (const request of [cut, fade]) assert.equal((await request()).status, 200);
  assert.equal(flacInfo(at('r.flac')).frames, RATE * 1.25);
  assert.ok(readAudioAsWav(at('r.flac')).equals(fs.readFileSync(at('r_mastered.wav'))));
  assert.match(fs.readFileSync(at('r.lrc'), 'utf8'), /00:00\.75/);
  assert.equal(JSON.parse(fs.readFileSync(at('r.lyrics.json'), 'utf8')).lines[0].words[0].start, 0.75);
  assert.equal(row('s1').duration, 1.25);
  // Word timings nobody can read are no reason to refuse a crop.
  fs.writeFileSync(at('r.lyrics.json'), 'not json');
  assert.equal((await post('songs/s1/crop', { inPoint: 0, outPoint: 1.1 })).status, 200);
  assert.equal(fs.readFileSync(at('r.lyrics.json'), 'utf8'), 'not json');

  const exe = path.join(path.dirname(config.aceServer.exe), process.platform === 'win32' ? 'mastering.exe' : 'mastering');
  if (!fs.existsSync(exe)) { t.diagnostic('mastering tool not built: re-mastering not checked'); return; }
  fs.writeFileSync(path.join(config.data.dir, 'references', 'ref.wav'), makeWav('s16', 0.5));
  const remaster = () => post('mastering/run', { songId: 's1', referenceName: 'ref.wav' });
  const masters = () => fs.readdirSync(audioDir).filter(f => f.startsWith('r_mastered')).sort();
  const live = fs.readFileSync(at('r_mastered.wav'));
  // The database refuses the new master: the old one has to be there still, and named by the row.
  getDb().exec("CREATE TRIGGER full BEFORE UPDATE ON songs BEGIN SELECT RAISE(ABORT, 'disk full'); END");
  assert.equal((await remaster()).status, 500);
  getDb().exec('DROP TRIGGER full');
  assert.deepEqual(masters(), ['r_mastered.wav']);
  assert.ok(fs.readFileSync(at('r_mastered.wav')).equals(live));
  assert.equal(row('s1').mastered_audio_url, '/audio/r_mastered.wav');

  fs.writeFileSync(at('r_mastered.wav.engine.wav'), 'old cache');
  assert.equal((await remaster()).status, 200);
  assert.ok(!fs.existsSync(at('r_mastered.wav.engine.wav')));
  const remastered = row('s1').mastered_audio_url;
  assert.match(remastered, /^\/audio\/r_mastered_[0-9a-f]{8}\.(flac|wav)$/);
  assert.deepEqual(masters(), [path.basename(remastered)]);
  // Another song using the same file keeps it.
  getDb().prepare("INSERT INTO songs (id, user_id, title, audio_url) VALUES ('s2', ?, 'T', ?)").run(user.id, remastered);
  assert.equal((await remaster()).status, 200);
  assert.deepEqual(masters(), [remastered, row('s1').mastered_audio_url].map(u => path.basename(u)).sort());
});

test('a Flash song whose library row fails keeps its audio', async (t) => {
  const { flashBackend } = await import('../backends/flash/index.js');
  const { setEngineReady } = await import('../../engineState.js');
  initDb();
  t.after(closeDb);
  setEngineReady(true, 'test');
  const wav = makeWav('s16');
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    const { pathname, searchParams } = new URL(url);
    if (pathname === '/flash/props') return Response.json({ lm: ['lm.gguf'], dit: ['dit.gguf'], decoder: ['decoder.gguf'] });
    if (pathname === '/flash/synth') return Response.json({ job_id: '1' });
    if (pathname === '/job') return searchParams.has('result') ? new Response(new Uint8Array(wav))
      : Response.json({ status: 'done', flash_plan: { models: {}, bpm: 120, keyscale: 'C major', timesignature: '4' } });
    return new Response(null, { status: 503 });
  });
  const ctx = {
    envelope: { common: { caption: 'Kept song', lyrics: '', seed: 42 }, models: {}, options: { flash: { flashStream: false } }, submission: {}, userId: 'nobody' },
    attempt: { effective: { models: {} }, engineJobIds: [] }, hooks: { onEngineJob() {}, onArtifact() {} },
    pollUntilDone: async () => {}, signal: new AbortController().signal,
  } as never;
  const flashFiles = () => fs.readdirSync(audioDir).filter(f => f.startsWith('kept-song'));
  getDb().exec("CREATE TRIGGER full BEFORE INSERT ON songs BEGIN SELECT RAISE(ABORT, 'disk full'); END");
  const job = { id: 'flash-row', params: { postProcessingEnabled: false } } as never;
  await assert.rejects(flashBackend.generate(job, ctx), (err: Error) => {
    assert.match(err.message, /could not be added to the library: disk full/);
    assert.deepEqual(flashFiles(), [/kept as (\S+)$/.exec(err.message)![1]]);
    return true;
  });
  assert.match(flashFiles()[0], /\.flac$/);
  assert.ok(readAudioAsWav(at(flashFiles()[0])).equals(wav));
  getDb().exec('DROP TRIGGER full');
});

test.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
