import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { AddressInfo } from 'node:net';

const dataDir = fs.mkdtempSync(path.resolve('.test-song-format-'));
process.env.DATA_DIR = dataDir;
const { config, parseSongSaveFormat, reloadEnvConfig } = await import('../../config.js');
const { encodeFlac, editAudioFile, flacInfo, readAudioAsWav, storeRenders } = await import('./songFormat.js');
const { parseWav, wavHeader } = await import('../streamSessions/wav.js');
const { getPeaks } = await import('./peaks.js');
const { cropWavFile, fadeWavFile } = await import('../audioCrop.js');
const { decodeWavMono } = await import('../audioActivity.js');
const { ensureEngineFormat } = await import('../audioConvert.js');
const { runPostProcessingChain } = await import('../generation/postProcessing.js');
const { initDb, closeDb, getDb } = await import('../../db/database.js');

const audioDir = config.data.audioDir;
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
const store = (...names: string[]) => storeRenders(names.map(n => n && `/audio/${n}`), log);

test.beforeEach(() => {
  // reloadEnvConfig() can move the data folder; never run these against a real library.
  assert.equal(config.data.audioDir, audioDir);
  config.data.songSaveFormat = 'flac';
  logs.length = 0;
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
  await editAudioFile(at('f.flac'), () => {});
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

test('an existing FLAC is only replaced by a new master', async () => {
  fs.writeFileSync(at('c.flac'), 'another song');
  fs.writeFileSync(at('c.wav'), makeWav('s16'));
  assert.deepEqual(await store('c.wav'), ['/audio/c.wav']);
  assert.equal(fs.readFileSync(at('c.flac'), 'utf8'), 'another song');

  fs.writeFileSync(at('c_mastered.flac'), 'old master');
  fs.writeFileSync(at('c_mastered.wav'), makeWav('s16'));
  assert.deepEqual(await store('c_mastered.wav'), ['/audio/c_mastered.flac']);
  assert.equal(flacInfo(at('c_mastered.flac')).frames, RATE * 2);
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
  assert.deepEqual(await editAudioFile(at('x.flac'), f => cropWavFile(f, 0.25, 1.5)), cropped);
  fadeWavFile(at('w.wav'), 'out', 0.5, 'linear');
  await editAudioFile(at('x.flac'), f => fadeWavFile(f, 'out', 0.5, 'linear'));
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

test('crop and download routes take a FLAC song', async (t) => {
  const express = (await import('express')).default;
  const { default: authRoutes } = await import('../../routes/auth.js');
  const { default: songRoutes } = await import('../../routes/songs.js');
  const { default: downloadRoutes } = await import('../../routes/download.js');
  initDb();
  t.after(closeDb);
  const app = express();
  app.use(express.json());
  app.use('/api/auth', authRoutes);
  app.use('/api/songs', songRoutes);
  app.use('/api/download', downloadRoutes);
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
  const crop = () => fetch(`${base}/songs/s1/crop`, { method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${token}` }, body: JSON.stringify({ inPoint: 0.5, outPoint: 2 }) });
  const [first, second] = await Promise.all([crop(), crop()]);
  assert.deepEqual([first.status, second.status].sort(), [200, 409]);
  assert.equal(flacInfo(at('r.flac')).frames, RATE * 1.5);
});

test.after(() => fs.rmSync(dataDir, { recursive: true, force: true }));
