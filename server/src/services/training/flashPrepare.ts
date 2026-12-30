// training/flashPrepare.ts — what a dataset hands `ace-train flash-prepare`, and what the
// server reads back from the corpus it wrote (song and token counts, soft-target files,
// whether the dataset moved on since).
//
// The corpus is `<dataset folder>/flash-corpus`. The runner builds a replacement beside it,
// then installs it on success. `source.json` beside the manifest holds the fingerprint
// of the samples the corpus was made from.

import fs from 'node:fs';
import path from 'node:path';
import type { FlashPreparedCorpus, FlashRecipe } from '../../contracts/flashTraining.js';
import crypto from 'node:crypto';
import { abcTempo, readAbcSidecar, withAbcTempo } from './abcSidecar.js';
import { missingYue2SheetModels, saveAbcManifestSidecars } from './yue2Sheet.js';
import { normalizeKeyscale, normalizeTimeSignature } from './metadataVocab.js';
import { datasetDir } from './paths.js';
import { flashCorpusDir } from './flashTrain.js';
import { FLASH_TRAINING_SCORES, type FlashTrainingScores } from '../backends/flash/copyGuard.js';
import type { TrainingSample } from './types.js';

/** Samples flash-prepare will use: not excluded, audio on disk, and some caption. */
export const flashUsableSamples = (samples: TrainingSample[]): TrainingSample[] =>
  samples.filter(s => !s.excluded && !s.fileMissing && flashCaption(s));

/** What to install before the songs without a score can get one; nothing when every song has one. */
export const missingFlashSheetModels = (samples: TrainingSample[]): string[] =>
  flashUsableSamples(samples).some(s => !flashScore(s)) ? missingYue2SheetModels() : [];

/** A private SheetSage manifest for only the songs without a score. Unique latent
 * keys let the YuE2 runner distinguish files with the same basename. */
export function writeFlashSheetManifest(dir: string, samples: TrainingSample[]): { file: string; count: number } {
  const missing = flashUsableSamples(samples).filter(s => !readAbcSidecar(s.audioPath));
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, 'sheet.json');
  const sources = missing.map((s, i) => ({ name: path.basename(s.audioPath), source: path.resolve(s.audioPath), latents: `flash-${i}` }));
  fs.writeFileSync(file, JSON.stringify({ sources }), 'utf8');
  return { file, count: sources.length };
}

/** Do not replace a sidecar created while transcription was running. */
export function saveFlashSheetSidecars(file: string): number {
  const manifest = JSON.parse(fs.readFileSync(file, 'utf8')) as { sources: Array<{ source: string }> };
  manifest.sources = manifest.sources.filter(row => !readAbcSidecar(row.source));
  fs.writeFileSync(file, JSON.stringify(manifest), 'utf8');
  return saveAbcManifestSidecars(file);
}

/** The text a song trains and previews under: the dataset caption, else its genre tags. */
export const flashCaption = (s: Pick<TrainingSample, 'caption' | 'genre'>): string => (s.caption.trim() || s.genre.trim());

/** Lyrics as the built dataset writes them: an instrumental trains on `[Instrumental]`. */
export const flashLyrics = (s: Pick<TrainingSample, 'lyrics' | 'isInstrumental'>): string =>
  !s.isInstrumental && s.lyrics.trim() ? s.lyrics : '[Instrumental]';

const FLASH_ENHARMONICS: Readonly<Record<string, string>> = {
  'B#': 'C', 'D♭': 'C#', 'D#': 'E♭', 'F♭': 'E', 'E#': 'F',
  'G♭': 'F#', 'A#': 'B♭', 'C♭': 'B',
};

function flashKeyscale(raw: string): string {
  const normalized = normalizeKeyscale(raw);
  if (!normalized) return '';
  const [note, mode] = normalized.replace('♯', '#').replace('b', '♭').split(' ');
  // The base Flash LM spells this pitch class differently in major and minor.
  if (note === 'G#' || note === 'A♭') return mode === 'major' ? 'A♭ major' : 'G# minor';
  return `${FLASH_ENHARMONICS[note] ?? note} ${mode}`;
}

/** The song's ABC sidecar as Flash training puts it between `<abc>` and `</abc>`, '' without one:
 *  its tempo set to the plan's bpm, and ending in a blank line as every score the base model closes does. */
export function flashScore(s: Pick<TrainingSample, 'audioPath' | 'bpm'>): string {
  const abc = readAbcSidecar(s.audioPath);
  if (!abc) return '';
  return `${s.bpm === null ? abc : withAbcTempo(abc, Math.round(s.bpm))}\n\n`;
}

/** The dataset.json flash-prepare reads, in the built dataset's field names, plus each song's score. */
/** `source`: the fingerprint of what Prepare was handed (audio size and mtime, caption, lyrics, the score as written),
 *  taken now; writeFlashSource stores it, so audio or a score changed while Prepare runs reads as stale. */
export function writeFlashDatasetJson(slug: string, samples: TrainingSample[], trigger = ''): { file: string; count: number; source: SourceRow[] } {
  const dir = path.join(datasetDir(slug), 'flash-input');
  fs.mkdirSync(dir, { recursive: true });
  const scores = new Map<string, string>();
  const rows = flashUsableSamples(samples).map(s => {
    const abc = flashScore(s);
    scores.set(s.sampleId, abc);
    const caption = flashCaption(s);
    return {
      id: s.sampleId, audio_path: s.audioPath, lyrics: flashLyrics(s),
      caption: trigger && caption !== trigger && !caption.startsWith(`${trigger}, `) ? `${trigger}, ${caption}` : caption,
      // The plan carries the score's beat level (withAbcTempo set it from the measured bpm), so a song measured
      // at 162 whose score counts 81 plans 81: the plan and the score agree on the tempo they train.
      bpm: abcTempo(abc) ?? (s.bpm === null ? null : Math.round(s.bpm)),
      keyscale: flashKeyscale(s.key), timesignature: normalizeTimeSignature(s.signature),
      duration: Math.round(s.duration), language: s.language, excluded: false, ...(abc ? { abc } : {}),
    };
  });
  const file = path.join(dir, 'dataset.json');
  fs.writeFileSync(`${file}.part`, JSON.stringify({ samples: rows, ...(trigger ? { trigger } : {}) }), 'utf8');
  fs.renameSync(`${file}.part`, file);
  return { file, count: rows.length, source: sourceRows(samples, s => scores.get(s.sampleId) ?? '') };
}

// ── what the corpus was made from ────────────────────────────────────────

/** `abc`: a hash of the song's score, absent without one, so a score added or changed later marks the corpus stale. */
export interface SourceRow { id: string; bytes: number; mtimeS: number; caption: string; lyrics: string; abc?: string }
interface Source { version: 1; preparedAt: string; samples: SourceRow[]; trigger?: string; scoresPending?: boolean }

function sourceRows(samples: TrainingSample[], scoreOf: (s: TrainingSample) => string): SourceRow[] {
  return flashUsableSamples(samples).flatMap(s => {
    try {
      const st = fs.statSync(s.audioPath);
      const abc = scoreOf(s);
      return [{
        id: s.sampleId, bytes: st.size, mtimeS: Math.floor(st.mtimeMs / 1000), caption: flashCaption(s), lyrics: flashLyrics(s),
        ...(abc ? { abc: crypto.createHash('sha1').update(abc).digest('hex') } : {}),
      }];
    } catch { return []; }
  });
}

/** `rows`: writeFlashDatasetJson's `source`, the fingerprint from before the run.
 *  `unfinished`: no transcriber pass ran to its end, so a song without a score still has it to come. */
export function writeFlashSource(slug: string, rows: SourceRow[], trigger = '', unfinished = false, dir = flashCorpusDir(slug)): void {
  const source: Source = { version: 1, preparedAt: new Date().toISOString(), samples: rows, ...(trigger ? { trigger } : {}),
    ...(unfinished && rows.some(row => !row.abc) ? { scoresPending: true } : {}) };
  const file = path.join(dir, 'source.json');
  fs.writeFileSync(`${file}.part`, JSON.stringify(source), 'utf8');
  fs.renameSync(`${file}.part`, file);
}

/** A plan the model wrote (`plan_text`) with its tempo line set to `bpm`. */
const withPlanTempo = (plan: string, bpm: number): string => /^bpm:/m.test(plan)
  ? plan.replace(/^bpm:.*$/m, `bpm: ${bpm}`) : plan.replace('<think>', `<think>\nbpm: ${bpm}`);

/** Lead sheets transcribed beside flash-prepare land after it read dataset.json. Copy each new score
 *  into its manifest row, as flash-prepare would have, and its hash into `rows` (the fingerprint
 *  writeFlashSource stores), so the corpus carries the scores and does not read as stale. The plan
 *  takes the score's tempo, as writeFlashDatasetJson gives a song that already has its score.
 *  A row that already has a score keeps it. Returns how many rows gained one. */
export function mergeFlashCorpusScores(slug: string, samples: TrainingSample[], rows: SourceRow[], dir = flashCorpusDir(slug)): number {
  const key = (file: string) => path.resolve(file).toLowerCase();
  const byAudio = new Map(flashUsableSamples(samples).map(s => [key(s.audioPath), s]));
  const file = path.join(dir, 'manifest.jsonl');
  let merged = 0;
  const lines = fs.readFileSync(file, 'utf8').split('\n').map(line => {
    if (!line.trim()) return line;
    const row = JSON.parse(line) as { audio?: string; abc?: string; plan_text?: string };
    const s = row.audio && !row.abc ? byAudio.get(key(row.audio)) : undefined;
    const abc = s ? flashScore(s) : '';
    if (!s || !abc) return line;
    merged++;
    const source = rows.find(r => r.id === s.sampleId);
    if (source) source.abc = crypto.createHash('sha1').update(abc).digest('hex');
    const bpm = abcTempo(abc);
    return JSON.stringify({ ...row, abc, ...(bpm === null ? {} : { plan_bpm: String(bpm) }),
      ...(bpm === null || !row.plan_text ? {} : { plan_text: withPlanTempo(row.plan_text, bpm) }) });
  });
  if (merged) {
    fs.writeFileSync(`${file}.part`, lines.join('\n'), 'utf8');
    fs.renameSync(`${file}.part`, file);
  }
  return merged;
}

/** Add new scores against the original fingerprint, including when Stop or a crash cut the pass short. */
export function updateFlashCorpusScores(slug: string, samples: TrainingSample[], unfinished: boolean): number {
  const source = readSource(flashCorpusDir(slug));
  if (!source) throw new Error('The prepared Flash corpus has no source record');
  const added = mergeFlashCorpusScores(slug, samples, source.samples);
  writeFlashSource(slug, source.samples, source.trigger, unfinished);
  return added;
}

/** The trigger the corpus was prepared with, including legacy corpora without one. */
export function readFlashCorpusTrigger(slug: string): string {
  const trigger = readSource(flashCorpusDir(slug))?.trigger;
  return typeof trigger === 'string' ? trigger : '';
}

function readSource(dir: string): Source | null {
  try {
    const s = JSON.parse(fs.readFileSync(path.join(dir, 'source.json'), 'utf8')) as Source;
    return Array.isArray(s.samples) ? s : null;
  } catch { return null; }
}

/** Songs and tokens in a finished corpus, from its manifest; null when there is none. */
export function readFlashCorpus(slug: string, dir = flashCorpusDir(slug)): Omit<FlashPreparedCorpus, 'stale'> | null {
  let manifest: string;
  try { manifest = fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8'); } catch { return null; }
  let songs = 0, tokens = 0, topk = 0, latentEncoderId: string | undefined;
  let allLatents = true, scoredSongs = 0, rerank = Infinity;
  for (const line of manifest.split('\n')) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line) as { n_tokens?: number; topk_ids?: string; latents?: string; latent_encoder?: string; abc?: unknown; rerank?: number };
      songs++; tokens += Number(row.n_tokens) || 0;
      if (typeof row.abc === 'string' && row.abc.trim()) scoredSongs++;
      rerank = Math.min(rerank, Number(row.rerank) || 0);
      if (row.topk_ids && fs.existsSync(path.join(dir, row.topk_ids))) topk++;
      if (!row.latent_encoder || !row.latents || !fs.existsSync(path.join(dir, row.latents))) allLatents = false;
      else if (latentEncoderId && latentEncoderId !== row.latent_encoder) allLatents = false;
      else latentEncoderId = row.latent_encoder;
    } catch { /* a torn line is not a song */ }
  }
  if (!songs) return null;
  const source = readSource(dir);
  const preparedAt = source?.preparedAt ?? fs.statSync(path.join(dir, 'manifest.jsonl')).mtime.toISOString();
  return { songs, tokens, hasTopK: topk === songs, hasAbc: scoredSongs > 0, scoredSongs, preparedAt,
    ...(source?.scoresPending ? { scoresPending: true } : {}), ...(allLatents && latentEncoderId ? { latentEncoderId } : {}), ...(rerank ? { rerank } : {}) };
}

/** Match the trainer's id-ordered hold-out before counting whole-score passes. */
export function flashScoredTrainingSongs(dir: string, { holdout, window }: Pick<FlashRecipe, 'holdout' | 'window'>): number {
  const songs = fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8').split('\n').flatMap(line => {
    try {
      const { id, abc, n_tokens } = JSON.parse(line) as { id?: string; abc?: string; n_tokens?: number };
      return typeof id === 'string' && typeof n_tokens === 'number' && n_tokens + 1 >= window ? [{ id, abc }] : [];
    } catch { return []; }
  });
  songs.sort((a, b) => Buffer.compare(Buffer.from(a.id), Buffer.from(b.id)));
  return songs.slice(0, Math.max(0, songs.length - holdout))
    .filter(song => typeof song.abc === 'string' && song.abc.trim()).length;
}

/** Keep the ABC scores a finished plan phase trained on beside its adapters, for the render's copy
 *  guard: Prepare rebuilds the corpus whenever the dataset changes, and the guard must check what the
 *  adapter learned. Uses the trainer's own split (songs.json). Never overwrites; false when it cannot write. */
export function saveFlashTrainingScores(corpus: string, planDir: string): boolean {
  const file = path.join(planDir, FLASH_TRAINING_SCORES);
  if (fs.existsSync(file)) return true;
  let train: Set<string>;
  try { train = new Set((JSON.parse(fs.readFileSync(path.join(planDir, 'songs.json'), 'utf8')) as { train?: string[] }).train ?? []); } catch { return false; }
  const songs: FlashTrainingScores['songs'] = fs.readFileSync(path.join(corpus, 'manifest.jsonl'), 'utf8').split('\n').flatMap(line => {
    try {
      const { id, abc } = JSON.parse(line) as { id?: string; abc?: string };
      return typeof id === 'string' && train.has(id) && typeof abc === 'string' && abc.trim() ? [{ id, abc }] : [];
    } catch { return []; }
  });
  fs.writeFileSync(file, JSON.stringify({ songs } satisfies FlashTrainingScores));
  return true;
}

/** The corpus plus whether its source tracks or dataset trigger changed. */
export function flashPrepared(slug: string, samples: TrainingSample[], customTag = '', dir = flashCorpusDir(slug)): FlashPreparedCorpus | null {
  const corpus = readFlashCorpus(slug, dir);
  if (!corpus) return null;
  const source = readSource(dir);
  const was = source?.samples;
  const now = sourceRows(samples, flashScore);
  const stale = !was || (source.trigger ?? '') !== customTag.trim() || was.length !== now.length
    || now.some((n, i) => { const w = was[i]; return !w || w.id !== n.id || w.bytes !== n.bytes || w.mtimeS !== n.mtimeS || w.caption !== n.caption || w.lyrics !== n.lyrics || w.abc !== n.abc; });
  return { ...corpus, stale };
}

/** flash-prepare writes a01, a02, ... in input order. Only the arrays named by
 *  the manifest travel (re-ranking leaves the originals behind). The trainers
 *  open those arrays, but score merging needs the local absolute audio path. */
export function flashTransferManifest(text: string, samples: TrainingSample[], direction: 'send' | 'receive') {
  const usable = flashUsableSamples(samples);
  const lines = text.split('\n').filter(line => line.trim());
  if (!usable.length || lines.length !== usable.length) return null;
  const files: string[] = [];
  const manifest: string[] = [];
  for (const [i, line] of lines.entries()) {
    let row;
    try { row = JSON.parse(line); } catch { return null; }
    const s = usable[i];
    const id = 'a' + String(i + 1).padStart(Math.max(2, String(lines.length).length), '0');
    if (row?.id !== id || !Number.isSafeInteger(row.n_tokens) || row.n_tokens <= 0) return null;
    if (row.audio !== (direction === 'send' ? s.audioPath : s.sampleId)) return null;
    const tokens = row.rerank ? 'rerank' : 'tokens';
    const topk = row.rerank ? 'rerank' : 'topk';
    if (row.tokens !== `${tokens}/${id}.npy` || row.topk_ids !== `${topk}/${id}.ids.npy` ||
        row.topk_probs !== `${topk}/${id}.probs.npy`) return null;
    files.push(row.tokens, row.topk_ids, row.topk_probs);
    if (row.latents !== undefined || row.latent_encoder !== undefined) {
      if (row.latents !== `latents/${id}.npy` || !row.latent_encoder) return null;
      files.push(row.latents);
    }
    manifest.push(JSON.stringify({ ...row, audio: direction === 'send' ? s.sampleId : s.audioPath }));
  }
  return { files, manifest: manifest.join('\n') + '\n' };
}
