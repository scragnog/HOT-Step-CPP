// labels.ts — labelling, caption/genius/normalise enhance jobs and the Lyric
// Studio export.
import { jsonBody, localRequest, request, type ReadOptions } from './client';
import type { TrainingTarget } from './client';

export type MergePolicy =
  | 'fill_missing' // default: only write fields currently empty
  | 'overwrite_caption'
  | 'overwrite_lyrics'
  | 'overwrite_all';
export interface LabelOptions {
  sampleIds?: string[];
  scope?: 'all' | 'unlabeled';
  useEssentia?: boolean; // default true  — local BPM/key (the analysis pass, whatever its sources)
  essentiaTempo?: { minTempo?: number; maxTempo?: number };
  tempoSource?: 'beat_this' | 'essentia'; // default beat_this
  keySource?: 'sheetsage' | 'essentia'; // default sheetsage (also saves the lead sheet)
  useGenius?: boolean; // default false — canonical lyrics (needs token)
  /** Transcribe lyrics locally (Music Flamingo) where none are left after Genius. */
  localLyrics?: boolean;
  useCaption?: boolean; // default false — LLM caption+genre (audio-grounded on gemini)
  useUnderstand?: boolean; // default false — LEGACY /understand path
  mergePolicy?: MergePolicy;
  caption?: { provider?: string; model?: string };
  understand?: {
    lmModel?: string;
    synthModel?: string;
    lmTemperature?: number;
    lmTopP?: number;
    lmTopK?: number;
    seed?: number;
  };
}

export interface NormaliseLyricsOptions {
  sampleIds?: string[];
  /** Untagged lyrics: recover sections from the audio (Music Flamingo transcript,
   *  aligned word by word; the existing words are kept). Needs the GPU. */
  retag?: boolean;
}

export interface GeniusOptions {
  sampleIds?: string[];
  mergePolicy?: MergePolicy;
  artist?: string;
  album?: string;
  sanitizeHeaders?: boolean;
}

export interface CaptionOptions {
  sampleIds?: string[];
  provider?: string;
  model?: string;
  mergePolicy?: MergePolicy;
  includeLyricsExcerpt?: boolean;
  temperature?: number;
}

// ─── Lyric Studio export ──────────────────────────────────────────────────
//
// A labeled dataset already holds everything a Lyric Studio artist/album entry
// needs (Genius lyrics, LLM caption+genre, Essentia bpm/key/signature), so a
// dataset can be exported straight into the lireek tables. Artist/album are
// DETECTED (embedded-tag majority vote → dataset defaults → folder name) and
// user-overridable; an existing artist+album set is updated in place, never
// duplicated. Trained adapters for the dataset are offered as the album preset.

type LyricStudioFieldSource = 'tags' | 'default' | 'filename' | 'folder' | 'dataset-name';

interface LyricStudioExportSong {
  instrumental: boolean;
  sampleId: string;
  title: string;
  album: string; // per-song album (own tag first, set album else)
  hasCaption: boolean;
}

interface LyricStudioAdapterHit {
  path: string; // absolute adapter run dir (folder-only presets)
  kind: 'dit' | 'lm';
  detail: string; // dit-<base> shorthand / LM size — display only
  trainedAt: string; // ISO or ''
}

export interface LyricStudioExportPreview {
  mm3Adapter: string | null;
  artist: string; // detected, pre-fills the override field
  album: string;
  artistSource: LyricStudioFieldSource;
  albumSource: LyricStudioFieldSource;
  songs: LyricStudioExportSong[]; // includable songs, dataset order
  skippedInstrumental: number;
  skippedNoLyrics: number;
  skippedExcluded: number;
  existingArtistId: number | null; // COLLATE NOCASE match on the DETECTED names;
  existingLyricsSetId: number | null; // the commit re-resolves after overrides
  existingSongCount: number;
  ditAdapter: LyricStudioAdapterHit | null;
  lmAdapter: LyricStudioAdapterHit | null;
  referenceTrack: string | null; // dataset track offered as the preset's
  // timbre/mastering reference; null = none usable
  geniusConfigured: boolean; // album/artist art fetch will be attempted
}

export interface LyricStudioExportInput {
  artist?: string; // override; omit/'' = detected value
  album?: string;
  linkAdapters?: boolean; // default true — write the album preset from the
  // trained adapters + a dataset reference track
}

export interface LyricStudioExportResult {
  artistId: number;
  lyricsSetId: number;
  updatedExisting: boolean;
  songCount: number;
  presetUpdated: boolean;
  imageUrl: string; // album art fetched during export, '' if none
}

// ── Batch pipeline (multi-folder import + auto-chained stages) ─────────────
//
// Verbatim copy of docs/plans/2026-07-28-training-batch-pipeline.md §2.1 /
// server/src/services/training/types.ts — keep both sides in sync by hand.
// ── Jobs ─────────────────────────────────────────────────────────────────

export async function startLabel(
  id: string,
  opts: LabelOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/label`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function startGenius(
  id: string,
  opts: GeniusOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/enhance/genius`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function startNormaliseLyrics(
  id: string,
  opts: NormaliseLyricsOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/enhance/normalise-lyrics`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

export async function startCaption(
  id: string,
  opts: CaptionOptions,
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/enhance/caption`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}

/** Write the one-sentence YuE2 planner caption (`<stem>.yue2.txt`) for each
 *  track from its existing label facts and ACE caption. Text-only: any chat
 *  provider, never MOSS. */
export async function startYue2Caption(
  id: string,
  opts: { sampleIds?: string[]; provider?: string; model?: string; temperature?: number },
  reqOpts?: TrainingTarget,
): Promise<{ jobId: string }> {
  return request<{ jobId: string }>(
    `/datasets/${encodeURIComponent(id)}/enhance/yue2-caption`,
    { method: 'POST', ...jsonBody(opts) },
    reqOpts,
  );
}
// ── Lyric Studio export ──────────────────────────────────────────────────

// Always this PC, never the "Train on" worker: the album lands in this
// machine's Lyric Studio, and a worker holds only the copy pushed for training.
export async function getLyricStudioPreview(
  id: string,
  reqOpts?: ReadOptions,
): Promise<LyricStudioExportPreview> {
  return localRequest<LyricStudioExportPreview>(
    `/datasets/${encodeURIComponent(id)}/lyric-studio`,
    undefined,
    reqOpts,
  );
}

export async function exportToLyricStudio(
  id: string,
  input: LyricStudioExportInput,
): Promise<LyricStudioExportResult> {
  // SendToLyricStudio renders failures itself (the modal's error line), so the
  // transport stays quiet — one notifier per failure.
  return localRequest<LyricStudioExportResult>(`/datasets/${encodeURIComponent(id)}/lyric-studio`, {
    method: 'POST',
    ...jsonBody(input),
    silent: true,
  });
}
