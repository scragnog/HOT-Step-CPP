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
import { setTimeout as wait } from 'node:timers/promises';
import { config } from '../../config.js';
import type { FlashLadderPreview, FlashPreviewOptions } from '../../contracts/flashTraining.js';
import { engineReady } from '../../engineState.js';
import { aceClient, type AceJobStatus } from '../aceClient.js';
import { isEngineSuspended } from '../aceEngineProcess.js';
import { flashBackend, flashLmScore } from '../backends/flash/index.js';
import { flashCaption, flashLyrics, flashUsableSamples } from './flashPrepare.js';
import { patchFlashManifest, type FlashPreviewPrompt, type FlashRunInfo } from './flashRuns.js';
import { buildSamples } from './datasetScan.js';
import type { TrainingDatasetRow, TrainingSample } from './types.js';
import { datasetGenerationLyrics } from './yue2JointTrainRunner.js';

/** The prompt, by AceDit's and YuE2's rules: a picked track gives its caption and lyrics. Otherwise the first sung
 *  track gives the caption, and the lyrics are the newest Lyric Studio generation for the dataset's artist (words
 *  no rung trained on) unless `lyricsSource` is 'dataset' or there is none, then that track's own. */
export function resolveFlashPreviewPrompt(
  ds: Pick<TrainingDatasetRow, 'lyricsSetId' | 'sourceDir'>, samples: TrainingSample[],
  preview: Pick<FlashPreviewOptions, 'songId' | 'lyricsSource'>,
): FlashPreviewPrompt {
  const usable = flashUsableSamples(samples);
  const chosen = preview.songId ? usable.find(s => s.sampleId === preview.songId) : undefined;
  const song = chosen ?? usable.find(s => !s.isInstrumental && s.lyrics.trim()) ?? usable[0];
  if (!song) throw new Error('The dataset has no track with a caption for previews to use');
  const prompt = { songId: song.sampleId, title: song.tagTitle || song.filename, caption: flashCaption(song), lyrics: flashLyrics(song) };
  const gen = chosen || preview.lyricsSource === 'dataset' ? undefined : datasetGenerationLyrics(ds);
  if (gen) return { ...prompt, title: gen.title || prompt.title, lyrics: gen.lyrics, generationId: gen.id };
  return song.language ? { ...prompt, language: song.language } : prompt;
}

/** The run's stored prompt. A run trained without previews gets one now, and keeps it. */
export async function flashRunPrompt(ds: TrainingDatasetRow, run: FlashRunInfo): Promise<FlashPreviewPrompt> {
  if (run.manifest.previewPrompt) return run.manifest.previewPrompt;
  const previewPrompt = resolveFlashPreviewPrompt(ds, await buildSamples(ds), run.manifest.preview);
  patchFlashManifest(run.dir, { previewPrompt });
  run.manifest.previewPrompt = previewPrompt;
  return previewPrompt;
}

/** Sung tracks first, for the preview picker. */
export function flashPreviewSongs(samples: TrainingSample[]): Array<{ id: string; title: string }> {
  return flashUsableSamples(samples).filter(s => !s.isInstrumental && s.lyrics.trim())
    .map(s => ({ id: s.sampleId, title: s.tagTitle || s.filename }));
}

export const isEndedOnItsOwn = (musicEnd: string | undefined): boolean | null =>
  musicEnd === undefined || musicEnd === '' ? null : musicEnd !== 'length' && musicEnd !== 'context';

// ── one render ───────────────────────────────────────────────────────────

interface FlashSynthStatus extends AceJobStatus {
  abc?: string;
  flash_plan?: FlashPlanFields & { music_end?: string; cases?: Array<FlashWrittenScore & { error?: string }> };
  error?: string;
}

interface FlashPlanFields { duration?: number; bpm?: number | string; keyscale?: string; timesignature?: string; language?: string }
type FlashWrittenScore = FlashPlanFields & { abc?: string };
type FlashScorePrompt = Pick<FlashPreviewPrompt, 'caption' | 'lyrics'>;

/** `abc` is the score the take was asked to play. It stays on this server: the ladder sends takes without it. */
export type FlashTakeRecord = Omit<FlashLadderPreview, 'audioUrl' | 'hasScore' | 'noVocalNotes' | 'differentTestSong'> & { abc?: string };

export interface FlashTake {
  wav: Buffer;
  record: FlashTakeRecord;
}

export interface FlashRenderInput {
  prompt: FlashPreviewPrompt;
  /** Run's recorded LM filename. Older runs may have no recorded base. */
  lm?: string;
  /** Rung adapter file; absent renders the base model. */
  adapter?: string;
  planAdapter?: string;
  /** DiT rung used together with the fixed LM adapter. */
  ditAdapter?: string;
  /** That DiT finished alone at this step: kept beside the take the rung had during training. */
  ditStep?: number;
  step: number;
  seed: number;
  scale: number;
  depth: number;
  extra: boolean;
  loss?: number;
  /** Write a score before the music, or not; absent leaves it to the engine (on). */
  abc?: boolean;
  /** Play this score instead of writing one. The plan is still written, so it must come from the same writer and seed. */
  score?: string;
  /** Without a Plan adapter: the base LM writes the plan, not `adapter`. */
  basePlan?: boolean;
  signal?: AbortSignal;
}

/** Render one take with the run's LM and the user's selected DiT and decoder. */
export async function renderFlashTake(input: FlashRenderInput): Promise<FlashTake> {
  if (isEngineSuspended() || !engineReady) throw new Error('The engine is not running; previews need it up');
  const models = await flashBackend.models!();
  const available = models.buckets.lm ?? [];
  if (input.lm && !available.includes(input.lm)) throw new Error(`Install ${input.lm} on this PC to render a preview for the run`);
  const { lm, abc } = flashLmScore({ flashAbc: input.abc }, input.lm || String(models.defaults?.lm ?? ''), available);
  const [dit, decoder] = (['dit', 'decoder'] as const).map(k => String(models.defaults?.[k] ?? ''));
  const t0 = Date.now();
  const res = await fetch(config.aceServer.url + '/flash/synth', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      caption: input.prompt.caption, lyrics: input.prompt.lyrics, seed: input.seed, depth: input.depth, stream: false,
      lm, dit, decoder, abc, score: input.score,
      ...(input.adapter ? { lora: input.adapter, lora_scale: input.scale, ...(input.basePlan ? { lora_plan_scale: 0 } : {}) } : {}),
      ...(input.planAdapter ? { plan_lora: input.planAdapter, plan_lora_scale: input.scale } : {}),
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
    const score = input.score || detail.abc;
    return {
      wav,
      record: {
        id: `${input.step}-${input.seed}-${t0}`, step: input.step, base: !input.adapter && !input.ditAdapter, file: '', seconds: wavSeconds(wav),
        seed: input.seed, caption: input.prompt.caption, renderBase: lm, loss: input.loss,
        ms: Date.now() - t0, ts: Date.now(), extra: input.extra, endedOnItsOwn: isEndedOnItsOwn(musicEnd),
        ...(score ? { abc: score } : {}), ...(input.ditStep ? { ditStep: input.ditStep } : {}),
      },
    };
  } finally {
    input.signal?.removeEventListener('abort', abort);
  }
}

/** Write a plan and score only: no music. Undefined when the engine could not write one. */
export function writeFlashScore(lm: string, depth: number, prompt: FlashScorePrompt, seed: number,
  adapter: string | undefined, signal: AbortSignal, scale = 1): Promise<FlashSynthStatus | undefined> {
  return runScoreJob({ caption: prompt.caption, lyrics: prompt.lyrics, seed }, 1, lm, depth, adapter, signal, scale);
}

/** The same for several songs, in one engine job that writes them at once. Each reads as it would alone. */
export async function writeFlashScores(lm: string, depth: number, songs: Array<{ prompt: FlashScorePrompt; seed: number }>,
  adapter: string | undefined, signal: AbortSignal, scale = 1): Promise<Array<FlashWrittenScore | undefined>> {
  const cases = songs.map(({ prompt, seed }) => ({ caption: prompt.caption, lyrics: prompt.lyrics, seed }));
  const written = (await runScoreJob({ cases }, cases.length, lm, depth, adapter, signal, scale))?.flash_plan?.cases;
  return songs.map((_, i) => written?.[i]?.error ? undefined : written?.[i]);
}

async function runScoreJob(what: Record<string, unknown>, songs: number, lm: string, depth: number,
  adapter: string | undefined, signal: AbortSignal, scale: number): Promise<FlashSynthStatus | undefined> {
  signal.throwIfAborted();
  const response = await fetch(config.aceServer.url + '/flash/synth', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(10_000),
    body: JSON.stringify({ lm, depth, ...what, abc: true, score_only: true,
      stream: false, ...(adapter ? { plan_lora: adapter, plan_lora_scale: scale } : {}) }),
  });
  if (!response.ok) throw new Error('Flash plan evaluation engine returned HTTP ' + response.status);
  const { job_id: id } = await response.json() as { job_id?: string };
  if (!id) throw new Error('Flash plan evaluation returned no engine job ID');
  const deadline = Date.now() + 180_000 * songs;
  let settled = false;
  try {
    while (Date.now() < deadline) {
      signal.throwIfAborted();
      const status = await aceClient.pollJob(id) as FlashSynthStatus;
      if (status.status === 'done' || status.status === 'failed') {
        settled = true;
        return status.status === 'done' ? status : undefined;
      }
      if (status.status === 'cancelled') { settled = true; throw new Error('Flash plan evaluation was cancelled'); }
      await wait(400, undefined, { signal });
    }
    throw new Error('Flash plan evaluation timed out');
  } finally {
    if (!settled) await aceClient.cancelJob(id).catch(() => undefined);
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

export function flashPreviewFile(step: number, base: boolean, seed: number, extra: boolean, ditStep?: number): string {
  const stem = base ? 'base' : `step${String(step).padStart(6, '0')}${ditStep ? `-dit${String(ditStep).padStart(6, '0')}` : ''}`;
  return extra ? `${stem}-s${seed}.wav` : `${stem}.wav`;
}

/** Write a take; the WAV lands before its record, so a listed take always plays. */
export function saveFlashTake(runDir: string, take: FlashTake): FlashLadderPreview & { abc?: string } {
  const dir = flashPreviewDir(runDir);
  // The run folder is the trainer's to create and the user's to delete: never bring it back for a late take.
  if (!fs.existsSync(runDir)) throw new Error('The run folder is gone; the take was not saved');
  fs.mkdirSync(dir, { recursive: true });
  const file = flashPreviewFile(take.record.step, take.record.base, take.record.seed, take.record.extra, take.record.ditStep);
  fs.writeFileSync(path.join(dir, file), take.wav);
  const record = { ...take.record, file };
  fs.writeFileSync(path.join(dir, `${file}.json`), JSON.stringify(record, null, 2), 'utf8');
  return { ...record, audioUrl: '' };
}

/** Records with audio, then the ones cleanup pruned (`pruned: true`, no audio). */
export function listFlashPreviews(runDir: string): Array<FlashLadderPreview & { abc?: string }> {
  const dir = flashPreviewDir(runDir);
  let names: Set<string>;
  try {
    // Worker copies use ordinary files and folders. Do not follow links out of the run.
    if (!fs.lstatSync(runDir).isDirectory() || !fs.lstatSync(dir).isDirectory()) return [];
    names = new Set(fs.readdirSync(dir, { withFileTypes: true }).filter(entry => entry.isFile()).map(entry => entry.name));
  } catch { return []; }
  return [...names].filter(n => n.endsWith('.wav.json')).flatMap(n => {
    try {
      const rec = JSON.parse(fs.readFileSync(path.join(dir, n), 'utf8')) as FlashTakeRecord;
      const file = n.slice(0, -5);
      return [{ ...rec, file, audioUrl: '', ...(names.has(file) ? {} : { pruned: true }) }];
    } catch { return []; }
  }).sort((a, b) => a.step - b.step || Number(a.extra) - Number(b.extra) || a.ts - b.ts);
}

export type FlashPreviewSong = Pick<FlashRenderInput, 'seed' | 'score' | 'basePlan'>;

/** Even a pruned rung can tell us the song an older run used. Ignore the base and random takes. */
export function savedFlashSong(dir: string, ditDir?: string): FlashPreviewSong | undefined {
  for (const folder of ditDir ? [ditDir, dir] : [dir]) {
    const take = listFlashPreviews(folder).find(p => p.step > 0 && !p.base && !p.extra);
    if (take) return { seed: take.seed, score: take.abc };
  }
  return undefined;
}

/** If the base LM wrote the score it must also write the plan, even with a Music adapter loaded. */
export function flashSongInput(song: { seed: number; abc: string }, planAdapter?: string): FlashPreviewSong {
  return { seed: song.seed, score: song.abc, basePlan: !planAdapter };
}

/** Older ladders can have a fixed song distinct from both test songs. Never switch mid-run. */
export function fixedFlashSong(previous: FlashPreviewSong | undefined, first: { seed: number; abc: string } | undefined, planAdapter?: string) {
  if (!first || (previous && (previous.seed !== first.seed || previous.score !== first.abc))) return previous;
  return flashSongInput(first, planAdapter);
}

/** Has the run the fixed-seed take for this rung (or the base), with the DiT that finished alone at `ditStep` if one did? */
export const flashTakeDone = (runDir: string, step: number, base: boolean, seed: number, ditStep?: number): boolean =>
  fs.existsSync(path.join(flashPreviewDir(runDir), flashPreviewFile(step, base, seed, false, ditStep)));

/** A random seed for an extra take: never the run's fixed one. */
export const extraSeed = (fixed: number): number => { for (;;) { const s = randomInt(1, 2 ** 31); if (s !== fixed) return s; } };
