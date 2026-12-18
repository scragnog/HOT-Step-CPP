import { getDb } from '../../db/database.js';
import * as db from '../../db/lireekDb.js';
import { parseJsonArray } from '../../utils/jsonColumn.js';
import { LLMProvider } from './llm/base.js';
import { getProvider } from './llm/registry.js';
import { buildProfile, type SongLyrics } from './profilerService.js';

export const CURATED_ALBUM = 'Curated Profile';

export class CuratedSelectionError extends Error {
  constructor(message: string, readonly status = 400) {
    super(message);
  }
}

function integer(value: unknown): number {
  return typeof value === 'number' || (typeof value === 'string' && /^\d+$/.test(value.trim()))
    ? Number(value)
    : NaN;
}

export function curatedSongs(artistId: number, selections: unknown): SongLyrics[] {
  if (!Array.isArray(selections) || selections.length === 0) {
    throw new CuratedSelectionError('Select at least one song to build a profile from');
  }

  const findAlbum = getDb().prepare('SELECT artist_id, album, songs FROM lyrics_sets WHERE id = ?');
  const songs: SongLyrics[] = [];
  const seen = new Set<string>();
  for (const selection of selections) {
    const setId = integer(selection?.lyrics_set_id);
    if (!Number.isSafeInteger(setId) || setId <= 0) {
      throw new CuratedSelectionError('lyrics_set_id is required for each album');
    }
    const set = findAlbum.get(setId) as { artist_id: number; album: string | null; songs: string } | undefined;
    if (!set) throw new CuratedSelectionError('Selected album not found', 404);
    if (set.artist_id !== artistId) {
      throw new CuratedSelectionError('Selected album belongs to another artist');
    }
    if (!Array.isArray(selection.song_indices)) continue;
    const albumSongs = parseJsonArray<SongLyrics | null>(set.songs);
    for (const rawIndex of selection.song_indices) {
      const index = integer(rawIndex);
      if (!Number.isSafeInteger(index) || index < 0 || index >= albumSongs.length) continue;
      const song = albumSongs[index];
      if (song?.instrumental || typeof song?.lyrics !== 'string' || !song.lyrics.trim()) continue;
      const key = setId + ':' + index;
      if (seen.has(key)) continue;
      seen.add(key);
      songs.push({
        ...song,
        curated_from: { lyrics_set_id: setId, album: set.album ?? null, index },
        curated: true,
      });
    }
  }
  if (songs.length === 0) {
    throw new CuratedSelectionError('Select at least one song with lyrics to build a profile from');
  }
  return songs;
}

function ownedCuratedSetId(artistId: number): number | undefined {
  const candidates = getDb().prepare(
    'SELECT id, songs FROM lyrics_sets WHERE artist_id = ? AND album = ? COLLATE NOCASE ORDER BY id',
  ).all(artistId, CURATED_ALBUM) as { id: number; songs: string }[];
  return candidates.find(candidate => {
    const songs = parseJsonArray<{ curated?: boolean } | null>(candidate.songs);
    return songs.length > 0 && songs.every(song => song?.curated === true);
  })?.id;
}

export function curatedProfileRequest(body: {
  selections?: unknown;
  provider?: unknown;
  provider_name?: unknown;
  model?: unknown;
} | null | undefined) {
  const trimmed = (value: unknown) => typeof value === 'string' ? value.trim() : '';
  return {
    selections: body?.selections,
    provider: trimmed(body?.provider) || trimmed(body?.provider_name),
    model: trimmed(body?.model) || undefined,
  };
}

export async function buildCuratedProfile(
  artistId: number,
  selections: unknown,
  provider: string,
  model?: string,
  build: typeof buildProfile = buildProfile,
) {
  const artist = db.getArtist(artistId);
  if (!artist) throw new CuratedSelectionError('Artist not found', 404);
  if (!provider.trim()) throw new CuratedSelectionError('provider is required');
  try {
    if (!(getProvider(provider) instanceof LLMProvider)) throw new Error('Invalid provider');
  } catch {
    throw new CuratedSelectionError('Unknown profile provider');
  }

  const songs = curatedSongs(artistId, selections);
  const profileData = await build(artist.name, CURATED_ALBUM, songs, provider, model);

  // Look up ownership at write time so concurrent builds reuse the same album.
  return getDb().transaction(() => {
    const existingId = ownedCuratedSetId(artistId);
    const lyricsSet = existingId === undefined
      ? db.getLyricsSet(db.saveLyricsSet(artistId, CURATED_ALBUM, songs.length, songs).id)
      : db.replaceLyricsSetSongs(existingId, CURATED_ALBUM, songs);
    if (!lyricsSet) throw new Error('Curated album could not be saved');
    const profile = db.saveProfile(lyricsSet.id, provider, model || '', profileData);
    return { lyrics_set: lyricsSet, profile };
  }).immediate();
}
