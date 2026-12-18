// curatedProfile.ts — build an artist profile from hand-picked songs, across
// albums, for Lyric Studio's "Curated Profile" modal.
//
// The modal (ui/components/lyric-studio/artists/CuratedProfileModal.tsx) posts
// `selections: [{ lyrics_set_id, song_indices }]`, the profile provider and
// model, and expects `{ lyrics_set, profile }` back. The build itself is the
// same one an album's Build Profile runs (profilerService.buildProfile, three
// editable prompts + subjects + caption); only the song list is assembled here,
// because it comes from several albums.
//
// The result needs an album to hang a profile row on, so the build owns one
// called CURATED_ALBUM. A rebuild replaces that album's songs in place instead
// of stacking a new album per click. To tell our album from one the user
// happened to name the same thing, every song this builder writes carries
// `curated: true`; a set without that marker is never overwritten and gets a
// sibling instead.

import * as db from '../../db/lireekDb.js';
import * as profilerService from './profilerService.js';

/** The album a curated profile lives on. */
export const CURATED_ALBUM = 'Curated Profile';

/** One album's share of the selection: song indices are positions in that
 *  album's `songs` array, which is what the modal shows and what the row stores. */
export interface CuratedSelection {
  lyrics_set_id: number;
  song_indices: number[];
}

/** A refusal the route should report as-is: 400 for a bad selection, 404 for a
 *  missing artist. Anything else is a 500. */
export class CuratedSelectionError extends Error {
  status: number;
  constructor(message: string, status = 400) {
    super(message);
    this.name = 'CuratedSelectionError';
    this.status = status;
  }
}

/**
 * The songs the selection names, in the order given, copied out of each album
 * with the album and index they came from. Instrumental and lyric-less songs
 * are skipped (they carry nothing to profile), out-of-range indices are
 * ignored, and an album that belongs to another artist is refused rather than
 * copied.
 */
export function curatedSongs(artistId: number, selections: unknown): Record<string, any>[] {
  if (!Array.isArray(selections) || selections.length === 0) {
    throw new CuratedSelectionError('Select at least one song to build a profile from');
  }
  const songs: Record<string, any>[] = [];
  const seen = new Set<string>();
  for (const raw of selections as CuratedSelection[]) {
    const rawId: unknown = (raw as any)?.lyrics_set_id;
    const setId = typeof rawId === 'number'
      ? rawId
      : typeof rawId === 'string' && rawId.trim() !== '' ? Number(rawId) : NaN;
    if (!Number.isInteger(setId) || setId <= 0) {
      throw new CuratedSelectionError('lyrics_set_id is required for each album');
    }
    const set = db.getLyricsSet(setId);
    if (!set) throw new CuratedSelectionError(`Album ${setId} not found`, 404);
    if (set.artist_id !== artistId) {
      throw new CuratedSelectionError(`Album ${setId} belongs to another artist`);
    }
    const albumSongs: any[] = Array.isArray(set.songs) ? set.songs : [];
    const indices = Array.isArray(raw?.song_indices) ? raw.song_indices : [];
    for (const rawIndex of indices) {
      const rawIndexValue: unknown = rawIndex;
      const index = typeof rawIndexValue === 'number'
        ? rawIndexValue
        : typeof rawIndexValue === 'string' && rawIndexValue.trim() !== '' ? Number(rawIndexValue) : NaN;
      if (!Number.isInteger(index) || index < 0 || index >= albumSongs.length) continue;
      const song = albumSongs[index];
      if (!song || song.instrumental || !String(song.lyrics ?? '').trim()) continue;
      const key = `${setId}:${index}`;
      if (seen.has(key)) continue;
      seen.add(key);
      songs.push({
        ...song,
        // Where this copy came from, for anyone reading the album later.
        curated_from: { lyrics_set_id: setId, album: set.album ?? null, index },
        curated: true,
      });
    }
  }
  if (songs.length === 0) {
    throw new CuratedSelectionError(profilerService.NO_LYRICS_TO_PROFILE);
  }
  return songs;
}

/** The set this builder owns, or null when the name belongs to the user. */
function ownedCuratedSetId(artistId: number): number | null {
  const existing = db.findLyricsSetByAlbum(artistId, CURATED_ALBUM);
  if (!existing) return null;
  const full = db.getLyricsSet(existing.id);
  // An empty album cannot carry the curated marker, so `every` would accept a
  // user-created empty album with the same name and overwrite it.
  const ours = Array.isArray(full?.songs) && full.songs.length > 0 &&
    full.songs.every((song: any) => song?.curated === true);
  return ours ? existing.id : null;
}

/** The route's request body, read once so the wire keys live beside the build:
 *  the modal posts `{ selections, provider, model }`, and `provider_name` is
 *  accepted too so a hand-written or older caller does not have to know that. */
export function curatedProfileRequest(body: any): {
  selections: unknown;
  provider: string;
  model?: string;
} {
  const provider = typeof body?.provider === 'string'
    ? body.provider
    : typeof body?.provider_name === 'string' ? body.provider_name : undefined;
  return {
    selections: body?.selections,
    provider: provider as string,
    model: body?.model ?? undefined,
  };
}

/**
 * Build the profile and save it on the curated album, creating or replacing
 * that album. `build` is injectable so the selection and the persistence can be
 * tested without an LLM provider.
 */
export async function buildCuratedProfile(
  artistId: number,
  selections: unknown,
  provider: string,
  model?: string,
  build: (
    artist: string,
    album: string | null,
    songs: any[],
    provider: string,
    model?: string,
  ) => Promise<any> = profilerService.buildProfile,
): Promise<{ lyrics_set: Record<string, any>; profile: Record<string, any> }> {
  const artist = db.getArtist(artistId);
  if (!artist) throw new CuratedSelectionError('Artist not found', 404);
  if (!provider || !String(provider).trim()) throw new CuratedSelectionError('provider is required');

  const songs = curatedSongs(artistId, selections);
  const reusableId = ownedCuratedSetId(artistId);
  // Build before touching the album: a failed LLM build must leave the
  // previous curated album and its songs exactly as they were.
  const profileData = await build(artist.name, CURATED_ALBUM, songs, provider, model);
  let setId: number;
  if (reusableId !== null) {
    db.replaceLyricsSetSongs(reusableId, CURATED_ALBUM, songs);
    setId = reusableId;
  } else {
    const created = db.saveLyricsSet(artistId, CURATED_ALBUM, songs.length, songs);
    setId = Number(created.id);
  }
  const profile = db.saveProfile(setId, provider, model || '', profileData);
  const lyricsSet = db.getLyricsSet(setId);
  if (!lyricsSet) throw new Error('Curated album vanished after the build');
  return { lyrics_set: lyricsSet, profile };
}
