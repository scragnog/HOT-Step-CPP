import { readMedia } from '@/services/mediaTransport';
// wordLrcUtils.ts — Parse .lyrics.json and find active word/line by time

import { ApiError, HttpStatus } from '@/services/httpClient';

export interface LyricsWord {
  word: string;
  start: number;
  end: number;
  confidence: number;
  source: 'matched' | 'whisper' | 'ad-lib';
}

export interface LyricsLine {
  start: number;
  end: number;
  text: string;
  words: LyricsWord[];
  section?: string;
}

export interface LyricsJson {
  version: number;
  method: string;
  whisperModel: string;
  vocalsIsolated: boolean;
  lines: LyricsLine[];
  /** Bumped by every writer (editor save, retranscription, crop, shift, split).
   *  The editor sends the one it loaded so a stale save is refused. */
  revision?: number;
  /** True once a person has placed the words, so a retranscription must ask. */
  editedByHand?: boolean;
  editedAt?: string;
  /** What produced these timings. Written by the alignment pipeline. */
  diagnostics?: {
    method?: string;
    stages?: string[];
    model?: string;
    whisperModel?: string;
    windows?: number;
    dtw?: boolean;
    vocalsIsolated?: boolean;
    wordsMoved?: number;
    wordsFlagged?: number;
    monotonicRepairs?: number;
    fallback?: string | null;
    elapsedMs?: number;
    /** How far the CTC timings strayed from Whisper's anchors, written by a
     *  full-track run. `worst` names the places to listen; `sections` counts a
     *  returning chorus apart from its first appearance, and is absent on an
     *  audit written before it existed. */
    anchorDrift?: {
      anchors: number;
      words: number;
      medianMs: number;
      p90Ms: number;
      outliers: number;
      worst?: Array<{
        line: number;
        word: number;
        driftMs: number;
        anchorSec: number;
        ctcSec: number;
        section?: string;
      }>;
      sections?: Array<{
        section: string;
        occurrence: number;
        words: number;
        medianMs: number;
        p90Ms: number;
        outliers: number;
      }>;
    };
    range?: {
      fromLine: number;
      toLine: number;
      startSec: number;
      endSec: number;
      cropStartSec: number;
      cropEndSec: number;
    };
  };
}

/**
 * The URL of a sidecar (`.lyrics.json`, `.lrc`) for a track.
 *
 * Sidecars are written once, beside the BASE render, and the derived files
 * share its timeline: mastering and the no-adapter reference re-render the
 * same performance, they do not re-sing it. The player, though, is playing
 * whichever variant is selected — `<uuid>_mastered.wav` whenever
 * post-processing produced one — and a naive extension swap then asks for
 * `<uuid>_mastered.lyrics.json`, which nothing ever writes.
 *
 * That failure is silent rather than loud: the server answers a missing file
 * under /audio with the SPA's index.html and a 200, so `res.ok` is true and
 * the caller parses HTML as JSON. Strip the variant suffix instead, and the
 * lyrics bar works on every variant of every backend.
 *
 * The query string goes too — playbackStore cache-busts audio URLs with
 * `?_t=`, which would otherwise defeat the extension match entirely.
 */
export function sidecarUrl(audioUrl: string, suffix: string): string {
  return (audioUrl.split('?')[0] ?? audioUrl).replace(/(?:_mastered|_noadapter)?\.\w+$/, suffix);
}

/** Fetch .lyrics.json for the given audio URL: the word timings, or null when
 *  the track has none. Other failures throw, so Query never caches them as
 *  "no lyrics". Read it through the shared `lyrics-json` key
 *  (queries/shell-queue/lyrics.ts), not directly. */
export async function fetchLyricsJson(
  audioUrl: string,
  opts: { signal?: AbortSignal } = {},
): Promise<LyricsJson | null> {
  if (!audioUrl) return null;
  const res = await readMedia(sidecarUrl(audioUrl, '.lyrics.json'), opts.signal);
  if (res.status === HttpStatus.notFound) return null;
  if (!res.ok) throw new ApiError(res.status, `Lyrics fetch failed (${res.status})`, null);
  // A missing sidecar can also answer 200 with the SPA shell (see above), so
  // anything that does not parse as lyrics is "none".
  const data = await res.json().catch(() => null);
  return data?.version && data?.lines ? data : null;
}

/** Find the index of the current line at the given time. */
export function findCurrentLineIndex(lines: LyricsLine[], time: number): number {
  if (lines.length === 0) return -1;
  let result = -1;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line) break;
    if (line.start <= time) result = i;
    else break;
  }
  const current = lines[result];
  if (current && time <= current.end + 2.0) return result;
  return result;
}

/** Find the index of the active word within a line at the given time. */
export function findActiveWordIndex(words: LyricsWord[], time: number): number {
  if (words.length === 0) return -1;
  for (let i = words.length - 1; i >= 0; i--) {
    const word = words[i];
    if (word && time >= word.start) return i;
  }
  return -1;
}
