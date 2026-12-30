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
    // On disk before the WAV can go.
    const fd = fs.openSync(part, 'r+');
    try { fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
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
  const name = path.basename(url);
  const wavPath = path.join(config.data.audioDir, name);
  const flacName = name.replace(/\.wav$/i, '.flac');
  const flacPath = path.join(config.data.audioDir, flacName);
  try {
    // A master is made again under the same name; anything else already there is another song's audio.
    if (fs.existsSync(flacPath) && !/_mastered\.flac$/i.test(flacName)) throw new Error(`${flacName} already exists`);
    const before = fs.statSync(wavPath).size;
    await encodeFlac(wavPath, flacPath);
    try { fs.unlinkSync(wavPath); } catch (err) {
      fs.rmSync(flacPath, { force: true });
      throw err;
    }
    log('INFO', `[FLAC] Saved ${flacName} (${(before / 1048576).toFixed(1)} MB → ${(fs.statSync(flacPath).size / 1048576).toFixed(1)} MB)`);
    return url.replace(/\.wav$/i, '.flac');
  } catch (err) {
    log('WARNING', `[FLAC] Kept ${name} as WAV: ${err instanceof Error ? err.message : String(err)}`);
    return url;
  }
}

/** Change an audio file in place with an edit that only knows WAV. */
export async function editAudioFile<T>(file: string, edit: (wav: string) => T): Promise<T> {
  return withWavFile(file, async wav => {
    const result = edit(wav);
    if (wav !== file) await encodeFlac(wav, file);
    return result;
  });
}
