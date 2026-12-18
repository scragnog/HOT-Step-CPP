// training/flashPreview.ts — checkpoint previews for Flash LM runs.
//
// One take = one full Flash render (/flash/synth, not streamed) of a dataset track's caption
// and lyrics, with a rung's adapter as `lora` at the run's strength and a fixed seed, so rungs
// compare like with like. The base take (no adapter, step 0) is the reference every rung is
// heard against. A take's WAV and a `<name>.wav.json` record land in `<run>/previews/`; the
// record keeps `music_end`, how the LM ended the music (its stop token, or a length or context
// limit), which the ladder shows as "ended on its own".
//
// The run folder belongs to the trainer until it has started, so the base take is rendered to
// memory (`renderFlashTake`) and written (`saveFlashTake`) once the folder exists.

import fs from 'node:fs';
import path from 'node:path';
import { randomInt } from 'node:crypto';
import { config } from '../../config.js';
import type { FlashLadderPreview } from '../../contracts/flashTraining.js';
import { engineReady } from '../../engineState.js';
import { aceClient, type AceJobStatus } from '../aceClient.js';
import { isEngineSuspended } from '../aceEngineProcess.js';
import { flashBackend, flashLmScore } from '../backends/flash/index.js';
import { flashCaption, flashLyrics, flashUsableSamples } from './flashPrepare.js';
import type { FlashPreviewPrompt } from './flashRuns.js';
import type { TrainingSample } from './types.js';

/** The prompt: the picked track's caption and lyrics, else the first sung track's (as YuE2 picks). */
export function resolveFlashPreviewPrompt(samples: TrainingSample[], songId?: string): FlashPreviewPrompt {
  const usable = flashUsableSamples(samples);
  const song = (songId && usable.find(s => s.sampleId === songId))
    ?? usable.find(s => !s.isInstrumental && s.lyrics.trim()) ?? usable[0];
  if (!song) throw new Error('The dataset has no track with a caption for previews to use');
  return { songId: song.sampleId, title: song.tagTitle || song.filename, caption: flashCaption(song), lyrics: flashLyrics(song) };
}

/** Sung tracks first, for the preview picker. */
export function flashPreviewSongs(samples: TrainingSample[]): Array<{ id: string; title: string }> {
  return flashUsableSamples(samples).filter(s => !s.isInstrumental && s.lyrics.trim())
    .map(s => ({ id: s.sampleId, title: s.tagTitle || s.filename }));
}

export const isEndedOnItsOwn = (musicEnd: string | undefined): boolean | null =>
  musicEnd === undefined || musicEnd === '' ? null : musicEnd !== 'length' && musicEnd !== 'context';

// ── one render ───────────────────────────────────────────────────────────

interface FlashSynthStatus extends AceJobStatus { flash_plan?: { music_end?: string; duration?: number }; error?: string }

export interface FlashTake {
  wav: Buffer;
  record: Omit<FlashLadderPreview, 'audioUrl'>;
}

export interface FlashRenderInput {
  prompt: FlashPreviewPrompt;
  /** Rung adapter file; absent renders the base model. */
  adapter?: string;
  /** DiT rung used together with the fixed LM adapter. */
  ditAdapter?: string;
  step: number;
  seed: number;
  scale: number;
  depth: number;
  extra: boolean;
  loss?: number;
  /** Write a score before the music, or not; absent leaves it to the engine (on). */
  abc?: boolean;
  signal?: AbortSignal;
}

/** Render one take on the running engine with the user's selected Flash models. */
export async function renderFlashTake(input: FlashRenderInput): Promise<FlashTake> {
  if (isEngineSuspended() || !engineReady) throw new Error('The engine is not running; previews need it up');
  const models = await flashBackend.models!();
  const { lm, abc } = flashLmScore({ flashAbc: input.abc }, String(models.defaults?.lm ?? ''), models.buckets.lm ?? []);
  const [dit, decoder] = (['dit', 'decoder'] as const).map(k => String(models.defaults?.[k] ?? ''));
  const t0 = Date.now();
  const res = await fetch(config.aceServer.url + '/flash/synth', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      caption: input.prompt.caption, lyrics: input.prompt.lyrics, seed: input.seed, depth: input.depth, stream: false,
      lm, dit, decoder, abc, ...(input.adapter ? { lora: input.adapter, lora_scale: input.scale } : {}),
      ...(input.ditAdapter ? { dit_lora: input.ditAdapter, dit_lora_scale: input.scale } : {}),
    }),
    signal: AbortSignal.timeout(10_000),
  });
  if (!res.ok) throw new Error((await res.json().catch(() => null) as { error?: string } | null)?.error || `Flash engine returned HTTP ${res.status}`);
  const { job_id: jobId } = await res.json() as { job_id: string };
  const abort = () => { void aceClient.cancelJob(jobId).catch(() => {}); };
  input.signal?.addEventListener('abort', abort, { once: true });
  try {
    for (;;) {
      if (input.signal?.aborted) throw new Error('Cancelled');
      const status = await aceClient.pollJob(jobId) as FlashSynthStatus;
      if (status.status === 'done') break;
      if (status.status === 'failed') throw new Error(status.error || 'The Flash render failed');
      if (status.status === 'cancelled') throw new Error('The Flash render was cancelled');
      await new Promise(r => setTimeout(r, 500));
    }
    const detail = await aceClient.pollJob(jobId) as FlashSynthStatus;
    const result = await aceClient.getJobResult(jobId);
    if (!result.ok) throw new Error('Could not download the Flash render');
    const wav = Buffer.from(await result.arrayBuffer());
    const musicEnd = detail.flash_plan?.music_end;
    return {
      wav,
      record: {
        id: `${input.step}-${input.seed}-${t0}`, step: input.step, base: !input.adapter && !input.ditAdapter, file: '', seconds: wavSeconds(wav),
        seed: input.seed, caption: input.prompt.caption, renderBase: lm, loss: input.loss,
        ms: Date.now() - t0, ts: Date.now(), extra: input.extra, endedOnItsOwn: isEndedOnItsOwn(musicEnd),
      },
    };
  } finally {
    input.signal?.removeEventListener('abort', abort);
  }
}

/** Seconds of 16-bit PCM from the RIFF header (fmt at 12, data length found by scan). */
function wavSeconds(wav: Buffer): number {
  if (wav.length < 44 || wav.toString('ascii', 0, 4) !== 'RIFF') return 0;
  const rate = wav.readUInt32LE(24), block = wav.readUInt16LE(32);
  let at = 12;
  while (at + 8 <= wav.length) {
    const id = wav.toString('ascii', at, at + 4), size = wav.readUInt32LE(at + 4);
    if (id === 'data') return rate && block ? Math.min(size, wav.length - at - 8) / block / rate : 0;
    at += 8 + size + (size & 1);
  }
  return 0;
}

// ── the previews folder ──────────────────────────────────────────────────

export const flashPreviewDir = (runDir: string) => path.join(runDir, 'previews');

export function flashPreviewFile(step: number, base: boolean, seed: number, extra: boolean): string {
  const stem = base ? 'base' : `step${String(step).padStart(6, '0')}`;
  return extra ? `${stem}-s${seed}.wav` : `${stem}.wav`;
}

/** Write a take; the WAV lands before its record, so a listed take always plays. */
export function saveFlashTake(runDir: string, take: FlashTake): FlashLadderPreview {
  const dir = flashPreviewDir(runDir);
  // The run folder is the trainer's to create and the user's to delete: never bring it back for a late take.
  if (!fs.existsSync(runDir)) throw new Error('The run folder is gone; the take was not saved');
  fs.mkdirSync(dir, { recursive: true });
  const file = flashPreviewFile(take.record.step, take.record.base, take.record.seed, take.record.extra);
  fs.writeFileSync(path.join(dir, file), take.wav);
  const record = { ...take.record, file };
  fs.writeFileSync(path.join(dir, `${file}.json`), JSON.stringify(record, null, 2), 'utf8');
  return { ...record, audioUrl: '' };
}

/** Records with audio, then the ones cleanup pruned (`pruned: true`, no audio). */
export function listFlashPreviews(runDir: string): FlashLadderPreview[] {
  const dir = flashPreviewDir(runDir);
  let names: string[];
  try { names = fs.readdirSync(dir); } catch { return []; }
  return names.filter(n => n.endsWith('.wav.json')).flatMap(n => {
    try {
      const rec = JSON.parse(fs.readFileSync(path.join(dir, n), 'utf8')) as FlashLadderPreview;
      const file = n.slice(0, -5);
      return [{ ...rec, file, ...(names.includes(file) ? {} : { pruned: true }) }];
    } catch { return []; }
  }).sort((a, b) => a.step - b.step || Number(a.extra) - Number(b.extra) || a.ts - b.ts);
}

/** Has the run the fixed-seed take for this rung (or the base)? */
export const flashTakeDone = (runDir: string, step: number, base: boolean, seed: number): boolean =>
  fs.existsSync(path.join(flashPreviewDir(runDir), flashPreviewFile(step, base, seed, false)));

/** A random seed for an extra take: never the run's fixed one. */
export const extraSeed = (fixed: number): number => { for (;;) { const s = randomInt(1, 2 ** 31); if (s !== fixed) return s; } };
