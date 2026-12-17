import { readJsonOrNull, removeKey, storageKeys, writeJson } from '@/utils/storage/storageJson';
import { isPresent } from '@/utils/guards';
import { parseSongsColumn } from '@/utils/lyrics/songsColumn';
import { pickNearestTempo } from '@/utils/lyrics/nearestBpm';
import type { LyricsSet } from '@/services/lireekApi';
/**
 * mm3CaptionSource.ts — where a MiniMax-Music3 render's caption comes from.
 *
 * The MM3 caption used for a written song is a CHOICE:
 *
 *   custom  (default) the generation's own `caption_mm3`, the one the LLM wrote
 *           with the lyrics. A song with none falls through to auto.
 *   auto    the source track whose tempo is nearest this song's, among the
 *           album's tracks that have an MM3 caption. Ties go to the first in
 *           album order.
 *   track   a specific source track the user picked, by title.
 *
 * Rendering new lyrics under one of the artist's own training captions, word
 * for word, is a strong style prompt and tends to end naturally, which is why
 * the dataset options exist. They are the opt-in: the song's own caption was
 * written for these lyrics, so it is what renders unless the user picks
 * otherwise.
 *
 * The choice lives in localStorage — there is no column for it — keyed by
 * generation id. The album's captioned tracks are cached in memory, keyed by
 * lyrics-set id, so the two non-React render paths (the Lyric Studio audio
 * queue and Send-to-Create) can resolve a caption synchronously.
 *
 * Nothing here touches ACE-Step: every entry point is gated on the MM3 backend
 * being the active one.
 */

type Mm3CaptionMode = 'auto' | 'track' | 'custom';

/** Replace source facts while preserving the target's genre and arrangement. */
export function withSourceAttributes(
  caption: string,
  bpm?: number,
  key?: string,
  scale?: string,
): string {
  const line = caption.match(/^Basic Attributes:[^\r\n]*/m)?.[0];
  const genre =
    line
      ?.replace(/^Basic Attributes:\s*/, '')
      .replace(/\bbpm is [^.]+\.\s*/i, '')
      .replace(/\bkey is [^,]+, and scale is [^.]+\.\s*/i, '')
      .trim() || '';
  const root = key?.trim().split(/\s+/)[0];
  const mode = scale || key?.trim().split(/\s+/).slice(1).join(' ');
  const replacement = `Basic Attributes: ${[
    bpm && bpm > 0 ? `bpm is ${Math.round(bpm)}.` : '',
    root && mode ? `key is ${root}, and scale is ${mode.toLowerCase()}.` : '',
    genre,
  ]
    .filter(isPresent)
    .join(' ')}`;
  if (line) return caption.replace(line, replacement);
  if (/^Global Metadata\s*$/m.test(caption))
    return caption.replace(
      /^Global Metadata[^\S\r\n]*(?=\r?$)/m,
      `Global Metadata\n${replacement}`,
    );
  return `Global Metadata\n${replacement}\n${caption}`;
}

/** One album source track that carries an MM3 Structured Caption. */
export interface Mm3SourceTrack {
  title: string;
  bpm?: number;
  caption: string;
}

/** The per-generation choice. Absent from storage means `{ mode: 'custom' }`. */
export interface Mm3CaptionSelection {
  mode: Mm3CaptionMode;
  /** Only meaningful for mode 'track'. */
  selectedTitle?: string;
}

/** What Send-to-Create hands the Create panel so it can offer the same control
 *  with no server call of its own. */
export interface Mm3CaptionSourcesHandoff extends Mm3CaptionSelection {
  /** The generation's own caption_mm3 — what "Custom" starts from. */
  customCaption: string;
  /** Album tracks that have an MM3 caption, in album order. */
  tracks: Mm3SourceTrack[];
}

/** `hs-mm3CaptionSource:<generation id>` → Mm3CaptionSelection */
const MM3_CAPTION_SOURCE_PREFIX = 'hs-mm3CaptionSource:';
/** `hs-mm3SourceTracks:<lyrics set id>` → Mm3SourceTrack[] */
const MM3_SOURCE_TRACKS_PREFIX = 'hs-mm3SourceTracks:';
/** `hs-mm3CaptionSources` → Mm3CaptionSourcesHandoff (Send-to-Create handoff) */
export const MM3_CAPTION_SOURCES_KEY = 'hs-mm3CaptionSources';

// ── Storage ──────────────────────────────────────────────────────────────────

// The policy for a missing key, an older shape and a full quota lives in
// storageJson (`readJsonOrNull` names "absent" for the callers below).
// The album's captioned tracks are a copy of server data, so they live in
// memory: every render path calls ensureMm3SourceTracks first, which refetches
// on a miss. They used to sit in localStorage, one entry per album ever opened,
// and filled the quota. Clear what earlier builds left there.
const sourceTracks = new Map<number, Mm3SourceTrack[]>();
for (const key of storageKeys()) {
  if (key.startsWith(MM3_SOURCE_TRACKS_PREFIX)) removeKey(key);
}

export function readMm3CaptionSelection(generationId: number): Mm3CaptionSelection {
  const stored = readJsonOrNull<Mm3CaptionSelection>(MM3_CAPTION_SOURCE_PREFIX + generationId);
  if (!stored || (stored.mode !== 'auto' && stored.mode !== 'track' && stored.mode !== 'custom')) {
    return { mode: 'custom' };
  }
  return stored;
}

export function writeMm3CaptionSelection(generationId: number, sel: Mm3CaptionSelection): void {
  writeJson(MM3_CAPTION_SOURCE_PREFIX + generationId, sel);
}

export function readMm3SourceTracks(lyricsSetId: number | undefined): Mm3SourceTrack[] {
  if (!lyricsSetId) return [];
  return sourceTracks.get(lyricsSetId) ?? [];
}

/** The render paths are plain modules that may run before the album's detail
 *  was ever opened in this browser (a queue resumed after a reload, a song
 *  card rendered straight from the list). Fetch and cache the album's
 *  captioned tracks then, so "Automatic" never silently degrades to the
 *  song's own caption just because the cache was cold. */
export async function ensureMm3SourceTracks(
  lyricsSetId: number | undefined,
): Promise<Mm3SourceTrack[]> {
  if (!lyricsSetId) return [];
  const cached = readMm3SourceTracks(lyricsSetId);
  if (cached.length) return cached;
  try {
    // Read through the query cache, not the transport: the album's own query is
    // live when its page is open and cold after a reload, and the factory is
    // what decides which of the two this call is.
    const { readSnapshot } = await import('@/queries/cover-lyrics/reads');
    const set = await readSnapshot<LyricsSet>(
      'lireek',
      `/lireek/lyrics-sets/${lyricsSetId}`,
      {},
      0,
    );
    const songs = parseSongsColumn(set.songs);
    const tracks = collectMm3SourceTracks(songs);
    cacheMm3SourceTracks(lyricsSetId, tracks);
    return tracks;
  } catch {
    return [];
  }
}

/** Cache the album's captioned tracks so the render paths can resolve without
 *  an API call. Called whenever an album's detail data is loaded. */
export function cacheMm3SourceTracks(lyricsSetId: number, tracks: Mm3SourceTrack[]): void {
  sourceTracks.set(lyricsSetId, tracks);
}

/** Keep only the source songs that actually carry an MM3 caption, in album
 *  order — the order is the documented tie-break for "nearest tempo". */
export function collectMm3SourceTracks(
  songs: Array<{ title?: string; bpm?: number; mm3Caption?: string }>,
): Mm3SourceTrack[] {
  const out: Mm3SourceTrack[] = [];
  for (const s of songs || []) {
    const caption = (s.mm3Caption || '').trim();
    if (!caption) continue;
    out.push({ title: s.title || 'Untitled', bpm: s.bpm, caption });
  }
  return out;
}

export function readMm3CaptionSources(): Mm3CaptionSourcesHandoff | null {
  const stored = readJsonOrNull<Mm3CaptionSourcesHandoff>(MM3_CAPTION_SOURCES_KEY);
  if (!stored || !Array.isArray(stored.tracks)) return null;
  return stored;
}

export function clearMm3CaptionSources(): void {
  removeKey(MM3_CAPTION_SOURCES_KEY);
}

// ── Resolution ───────────────────────────────────────────────────────────────

/** The source track whose tempo is nearest `bpm` (see `pickNearestTempo`). */
export function pickNearestBpmTrack(
  tracks: Mm3SourceTrack[],
  bpm: number | undefined,
): Mm3SourceTrack | null {
  return pickNearestTempo(tracks, bpm, (t) => t.bpm ?? undefined);
}

export interface Mm3ResolvedCaption {
  /** The caption to render with. May be empty when nothing is available. */
  caption: string;
  /** The mode that actually applied — an unavailable choice degrades to one
   *  that works, so this is not always the stored mode. */
  mode: Mm3CaptionMode;
  /** Source track the caption came from, for the "From dataset track:" line. */
  fromTitle?: string;
}

/**
 * Resolve the caption for one written song.
 *
 * Degradation is deliberate and always downward to something renderable: a
 * picked track that is no longer in the album, or an album with no captioned
 * tracks at all, ends up on the song's own caption rather than on nothing.
 */
export function resolveMm3Caption(
  gen: { bpm?: number; caption_mm3?: string | null },
  tracks: Mm3SourceTrack[],
  sel: Mm3CaptionSelection,
): Mm3ResolvedCaption {
  const own = (gen.caption_mm3 || '').trim();

  // Custom means the song's OWN MM3 caption. A song written before that field
  // existed has none, and the ACE caption is not a substitute on this backend
  // (measured off-genre), so an empty Custom falls through to the dataset.
  if (sel.mode === 'custom' && own) return { caption: own, mode: 'custom' };

  if (sel.mode === 'track' && sel.selectedTitle) {
    const hit = tracks.find((track) => track.title === sel.selectedTitle);
    if (hit) return { caption: hit.caption, mode: 'track', fromTitle: hit.title };
    // The album changed under the choice — fall through to auto.
  }

  const nearest = pickNearestBpmTrack(tracks, gen.bpm);
  if (nearest) return { caption: nearest.caption, mode: 'auto', fromTitle: nearest.title };
  return { caption: own, mode: 'custom' };
}

/** Resolve straight from storage — the form the non-React render paths use. */
export function resolveMm3CaptionForGeneration(
  gen: { id?: number; bpm?: number; caption_mm3?: string | null },
  lyricsSetId: number | undefined,
): Mm3ResolvedCaption {
  const sel = gen.id ? readMm3CaptionSelection(gen.id) : { mode: 'custom' as const };
  return resolveMm3Caption(gen, readMm3SourceTracks(lyricsSetId), sel);
}
