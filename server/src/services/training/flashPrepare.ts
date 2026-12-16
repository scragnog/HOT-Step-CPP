// training/flashPrepare.ts — what a dataset hands `ace-train flash-prepare`, and what the
// server reads back from the corpus it wrote (song and token counts, soft-target files,
// whether the dataset moved on since).
//
// The corpus is `<dataset folder>/flash-corpus`: flash-prepare claims that folder with one
// directory create, so a re-run removes the old one first (runner). `source.json` beside the
// manifest is ours: the fingerprint of the samples the corpus was made from.

import fs from 'node:fs';
import path from 'node:path';
import type { FlashPreparedCorpus } from '../../contracts/flashTraining.js';
import crypto from 'node:crypto';
import { readAbcSidecar, withAbcTempo } from './abcSidecar.js';
import { saveAbcManifestSidecars } from './yue2Sheet.js';
import { normalizeKeyscale, normalizeTimeSignature } from './metadataVocab.js';
import { datasetDir } from './paths.js';
import { flashCorpusDir } from './flashTrain.js';
import type { TrainingSample } from './types.js';

/** Samples flash-prepare will use: not excluded, audio on disk, and some caption. */
export const flashUsableSamples = (samples: TrainingSample[]): TrainingSample[] =>
  samples.filter(s => !s.excluded && !s.fileMissing && flashCaption(s));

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
      bpm: s.bpm === null ? null : Math.round(s.bpm),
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
interface Source { version: 1; preparedAt: string; samples: SourceRow[]; trigger?: string }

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

/** `rows`: writeFlashDatasetJson's `source`, the fingerprint from before the run. */
export function writeFlashSource(slug: string, rows: SourceRow[], trigger = ''): void {
  const source: Source = { version: 1, preparedAt: new Date().toISOString(), samples: rows, ...(trigger ? { trigger } : {}) };
  const file = path.join(flashCorpusDir(slug), 'source.json');
  fs.writeFileSync(`${file}.part`, JSON.stringify(source), 'utf8');
  fs.renameSync(`${file}.part`, file);
}

/** The trigger the corpus was prepared with, including legacy corpora without one. */
export function readFlashCorpusTrigger(slug: string): string {
  const trigger = readSource(slug)?.trigger;
  return typeof trigger === 'string' ? trigger : '';
}

function readSource(slug: string): Source | null {
  try {
    const s = JSON.parse(fs.readFileSync(path.join(flashCorpusDir(slug), 'source.json'), 'utf8')) as Source;
    return Array.isArray(s.samples) ? s : null;
  } catch { return null; }
}

/** Songs and tokens in a finished corpus, from its manifest; null when there is none. */
export function readFlashCorpus(slug: string): Omit<FlashPreparedCorpus, 'stale'> | null {
  const dir = flashCorpusDir(slug);
  let manifest: string;
  try { manifest = fs.readFileSync(path.join(dir, 'manifest.jsonl'), 'utf8'); } catch { return null; }
  let songs = 0, tokens = 0, topk = 0, latentEncoderId: string | undefined;
  let allLatents = true, scoredSongs = 0;
  for (const line of manifest.split('\n')) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line) as { n_tokens?: number; topk_ids?: string; latents?: string; latent_encoder?: string; abc?: unknown };
      songs++; tokens += Number(row.n_tokens) || 0;
      if (typeof row.abc === 'string' && row.abc.trim()) scoredSongs++;
      if (row.topk_ids && fs.existsSync(path.join(dir, row.topk_ids))) topk++;
      if (!row.latent_encoder || !row.latents || !fs.existsSync(path.join(dir, row.latents))) allLatents = false;
      else if (latentEncoderId && latentEncoderId !== row.latent_encoder) allLatents = false;
      else latentEncoderId = row.latent_encoder;
    } catch { /* a torn line is not a song */ }
  }
  if (!songs) return null;
  const preparedAt = readSource(slug)?.preparedAt ?? fs.statSync(path.join(dir, 'manifest.jsonl')).mtime.toISOString();
  return { songs, tokens, hasTopK: topk === songs, hasAbc: scoredSongs > 0, scoredSongs, preparedAt, ...(allLatents && latentEncoderId ? { latentEncoderId } : {}) };
}

/** The corpus plus whether its source tracks or dataset trigger changed. */
export function flashPrepared(slug: string, samples: TrainingSample[], customTag = ''): FlashPreparedCorpus | null {
  const corpus = readFlashCorpus(slug);
  if (!corpus) return null;
  const source = readSource(slug);
  const was = source?.samples;
  const now = sourceRows(samples, flashScore);
  const stale = !was || (source.trigger ?? '') !== customTag.trim() || was.length !== now.length
    || now.some((n, i) => { const w = was[i]; return w.id !== n.id || w.bytes !== n.bytes || w.mtimeS !== n.mtimeS || w.caption !== n.caption || w.lyrics !== n.lyrics || w.abc !== n.abc; });
  return { ...corpus, stale };
}
