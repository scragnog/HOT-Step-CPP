// songFormat.ts — the "Save songs as" setting (SONG_SAVE_FORMAT).
//
// Finished renders can be stored as FLAC. The engine, the post chain and the
// sample-level edits read WAV only, so this module owns both directions:
// storeRenders() turns a finished WAV into a FLAC, and readAudioAsWav() gives
// any reader the WAV bytes back.
//
// The WAV is the only copy of the song, so it goes last: encode beside it,
// prove the FLAC decodes to the same samples, then delete. Whatever fails, the
// WAV stays and the song keeps pointing at it.
//
// FLAC stores integers. 16- and 24-bit WAVs come back bit-exact. A 32-bit float
// WAV is stored as 24-bit, within one 24-bit step (-138 dB) of the original. Float
// samples above full scale have no integer value and would clip, so such a file
// stays WAV.

import { execFile, execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { config, getFFmpegPath } from '../../config.js';
import { parseWav, wavHeader, type ParsedWav } from '../streamSessions/wav.js';

const execFileAsync = promisify(execFile);
const TIMEOUT_MS = 300_000;

const errorText = (err: unknown): string => err instanceof Error ? err.message : String(err);

/** Make sure a file is on the disk, before the copy it replaces can go. */
function flush(file: string): void {
  const fd = fs.openSync(file, 'r+');
  try { fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
}

export const isFlac = (file: string): boolean => path.extname(file).toLowerCase() === '.flac';

function ffmpegPath(): string {
  const exe = getFFmpegPath();
  if (!exe) throw new Error('ffmpeg is not available');
  return exe;
}

/** The STREAMINFO block every FLAC file opens with. */
export function flacInfo(file: string): { sampleRate: number; channels: number; bitsPerSample: number; frames: number } {
  const b = Buffer.alloc(42);
  const fd = fs.openSync(file, 'r');
  try { fs.readSync(fd, b, 0, 42, 0); } finally { fs.closeSync(fd); }
  if (b.toString('latin1', 0, 4) !== 'fLaC') throw new Error(`${path.basename(file)} is not a FLAC file`);
  // 20 bits sample rate, 3 bits channels - 1, 5 bits depth - 1, 36 bits frame count.
  const bits = b.readBigUInt64BE(18);
  return {
    sampleRate: Number(bits >> 44n),
    channels: Number((bits >> 41n) & 7n) + 1,
    bitsPerSample: Number((bits >> 36n) & 31n) + 1,
    frames: Number(bits & 0xfffffffffn),
  };
}

/** A file's bytes, as WAV when the file is FLAC. 16-bit FLAC gives 16-bit PCM and
 *  24-bit gives 32-bit float, which holds it exactly: the two layouts the app
 *  renders, so every WAV reader already takes them. */
export function readAudioAsWav(file: string): Buffer {
  if (!isFlac(file)) return fs.readFileSync(file);
  const info = flacInfo(file);
  const [format, codec, audioFormat, bitsPerSample] = info.bitsPerSample <= 16
    ? ['s16le', 'pcm_s16le', 1, 16] as const : ['f32le', 'pcm_f32le', 3, 32] as const;
  const data = execFileSync(ffmpegPath(),
    ['-v', 'error', '-i', file, '-map', '0:a:0', '-c:a', codec, '-f', format, '-'],
    { timeout: TIMEOUT_MS, maxBuffer: Infinity, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  const expected = info.frames * info.channels * bitsPerSample / 8;
  if (expected && data.length !== expected) {
    throw new Error(`${path.basename(file)} decoded to ${data.length} bytes, expected ${expected}`);
  }
  return Buffer.concat([wavHeader({ audioFormat, channels: info.channels, sampleRate: info.sampleRate, bitsPerSample }, data.length), data]);
}

/** Run `fn` on a WAV path: the file itself, or a temporary decoded copy of a FLAC. */
export async function withWavFile<T>(file: string, fn: (wav: string) => T | Promise<T>): Promise<T> {
  if (!isFlac(file)) return fn(file);
  const dir = path.join(config.data.dir, 'tmp');
  fs.mkdirSync(dir, { recursive: true });
  const wav = path.join(dir, `song_${randomUUID()}.wav`);
  try {
    fs.writeFileSync(wav, readAudioAsWav(file));
    return await fn(wav);
  } finally {
    fs.rmSync(wav, { force: true });
  }
}

/** Why FLAC cannot hold this WAV, or '' when it can. */
function flacProblem(wav: ParsedWav): string {
  if (!wav.frames) return 'it holds no audio';
  if (wav.audioFormat === 1) return wav.bitsPerSample > 24 ? 'it is 32-bit integer audio' : '';
  // Copied because Float32Array needs a 4-byte aligned start (and Buffer.slice() does not copy).
  const samples = new Float32Array(new Uint8Array(wav.data).buffer);
  // Written this way round so NaN fails too.
  for (const v of samples) if (!(Math.abs(v) <= 1)) return 'it peaks above full scale, which FLAC would clip';
  return '';
}

const md5Of = (stdout: string) => /MD5=([0-9a-f]{32})/i.exec(stdout)?.[1];

/** Encode `wavPath` as `flacPath`. Throws, leaving `flacPath` as it was, unless the
 *  FLAC decodes to the WAV's samples. */
export async function encodeFlac(wavPath: string, flacPath: string): Promise<void> {
  const wav = parseWav(await fs.promises.readFile(wavPath));
  const problem = flacProblem(wav);
  if (problem) throw new Error(problem);

  const bits = wav.bitsPerSample === 16 ? 16 : 24;
  const part = `${flacPath}.${randomUUID()}.part`;
  const run = async (args: string[]) => (await execFileAsync(ffmpegPath(), ['-v', 'error', '-y', ...args],
    { timeout: TIMEOUT_MS, windowsHide: true })).stdout;
  // The WAV's samples at 24 bits, the widest FLAC written here: for 16- and 24-bit input that is every bit.
  const md5 = ['-map', '0:a:0', '-c:a', 'pcm_s24le', '-f', 'md5', '-'];
  try {
    const source = md5Of(await run(['-i', wavPath, '-map', '0:a:0', '-c:a', 'flac',
      ...(bits === 16 ? ['-sample_fmt', 's16'] : ['-sample_fmt', 's32', '-bits_per_raw_sample', '24']),
      '-f', 'flac', part, ...md5]));
    flush(part);
    const info = flacInfo(part);
    if (info.frames !== wav.frames || info.sampleRate !== wav.sampleRate || info.channels !== wav.channels || info.bitsPerSample !== bits) {
      throw new Error(`the FLAC holds ${info.frames} samples at ${info.sampleRate} Hz, ${info.channels} ch, ${info.bitsPerSample} bit; `
        + `the WAV holds ${wav.frames} at ${wav.sampleRate} Hz, ${wav.channels} ch`);
    }
    if (!source || md5Of(await run(['-i', part, ...md5])) !== source) throw new Error('the FLAC does not decode to the same samples');
    fs.renameSync(part, flacPath);
  } finally {
    fs.rmSync(part, { force: true });
  }
}

type Log = (level: 'INFO' | 'WARNING', message: string) => void;

/** Store finished renders the way the setting asks. Call it once nothing else will
 *  read or write the WAVs, and before anyone is told their URLs. Takes /audio URLs
 *  ('' for a slot without a file) and returns them index-aligned, with the new URL
 *  for each file that became a FLAC. Never throws. */
export async function storeRenders(urls: string[], log: Log): Promise<string[]> {
  if (config.data.songSaveFormat !== 'flac') return urls;
  const stored: string[] = [];
  for (const url of urls) stored.push(await storeRender(url, log));
  return stored;
}

async function storeRender(url: string, log: Log): Promise<string> {
  if (!/\.wav$/i.test(url)) return url;
  // A log that cannot be written has no say in which file the song points at.
  const say: Log = (level, message) => { try { log(level, message); } catch { /* the audio matters more */ } };
  const mb = (file: string) => (fs.statSync(file).size / 1048576).toFixed(1);
  const name = path.basename(url);
  const wavPath = path.join(config.data.audioDir, name);
  const flacName = name.replace(/\.wav$/i, '.flac');
  const flacPath = path.join(config.data.audioDir, flacName);
  let sizes = '';
  try {
    if (fs.existsSync(flacPath)) throw new Error(`${flacName} already exists`);
    await encodeFlac(wavPath, flacPath);
    try {
      sizes = ` (${mb(wavPath)} MB → ${mb(flacPath)} MB)`;
      fs.unlinkSync(wavPath);
    } catch (err) {
      // With the WAV gone all the same, the FLAC is the only copy left and has to stay.
      if (fs.existsSync(wavPath)) {
        fs.rmSync(flacPath, { force: true });
        throw err;
      }
    }
  } catch (err) {
    say('WARNING', `[FLAC] Kept ${name} as WAV: ${errorText(err)}`);
    return url;
  }
  say('INFO', `[FLAC] Saved ${flacName}${sizes}`);
  return url.replace(/\.wav$/i, '.flac');
}

/** Put `source` in `file`'s place. Windows refuses to rename over a file the player
 *  has open, but does let it be written to. */
function replaceFile(source: string, file: string): void {
  try { fs.renameSync(source, file); } catch { fs.copyFileSync(source, file); }
  flush(file);
}

function sameBytes(a: string, b: string): boolean {
  try { return fs.readFileSync(a).equals(fs.readFileSync(b)); } catch { return false; }
}

/** One file of a group edit. `edit` changes the copy it is given; for a FLAC that copy is a WAV. */
export interface FileEdit { file: string; edit: (copy: string) => void }

/** Edit files that belong together, so that all of them change or none does. Every edit
 *  runs on a copy, and the files are replaced once all the copies are ready. When a
 *  replacement or `commit` (the matching database change) fails, all of them are put back. */
export async function editFiles(edits: FileEdit[], commit: () => void = () => {}): Promise<void> {
  const id = randomUUID();
  const items = edits.map(e => ({ ...e, next: `${e.file}.${id}.new`, backup: `${e.file}.${id}.bak` }));
  const stranded = new Set<string>();
  try {
    for (const { file, edit, next } of items) {
      if (isFlac(file)) {
        await withWavFile(file, async wav => { edit(wav); await encodeFlac(wav, next); });
      } else {
        fs.copyFileSync(file, next);
        edit(next);
      }
    }
    const replaced: typeof items = [];
    try {
      for (const item of items) {
        fs.copyFileSync(item.file, item.backup);
        flush(item.backup);
        replaced.push(item);
        replaceFile(item.next, item.file);
      }
      commit();
    } catch (err) {
      for (const { file, backup } of replaced) {
        // A file that could not be replaced is often still whole, and just as locked now.
        if (sameBytes(file, backup)) continue;
        try { replaceFile(backup, file); } catch {
          // No backup left means the rename put it back and only the flush failed.
          if (fs.existsSync(backup) && !sameBytes(file, backup)) stranded.add(backup);
        }
      }
      if (!stranded.size) throw err;
      throw new Error(`${errorText(err)}. Not every file could be put back; the audio from before the edit is in `
        + [...stranded].map(f => path.basename(f)).join(', '), { cause: err });
    }
  } finally {
    for (const { next, backup } of items) {
      for (const file of [next, ...(stranded.has(backup) ? [] : [backup])]) {
        try { fs.rmSync(file, { force: true }); } catch { /* a leftover copy; the edit itself is settled */ }
      }
    }
  }
}
