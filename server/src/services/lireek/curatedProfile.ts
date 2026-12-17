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
    const setId = Number(raw?.lyrics_set_id);
    if (!Number.isFinite(setId)) throw new CuratedSelectionError('lyrics_set_id is required for each album');
    const set = db.getLyricsSet(setId);
    if (!set) throw new CuratedSelectionError(`Album ${setId} not found`, 404);
    if (set.artist_id !== artistId) {
      throw new CuratedSelectionError(`Album ${setId} belongs to another artist`);
    }
    const albumSongs: any[] = Array.isArray(set.songs) ? set.songs : [];
    const indices = Array.isArray(raw?.song_indices) ? raw.song_indices : [];
    for (const rawIndex of indices) {
      const index = Number(rawIndex);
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

/** Where a rebuild should write: the set this builder owns, or a new one. */
function curatedSetId(artistId: number, songs: Record<string, any>[]): number {
  const existing = db.findLyricsSetByAlbum(artistId, CURATED_ALBUM);
  if (existing) {
    const full = db.getLyricsSet(existing.id);
    const ours = Array.isArray(full?.songs) && full.songs.every((song: any) => song?.curated === true);
    if (ours) {
      db.replaceLyricsSetSongs(existing.id, CURATED_ALBUM, songs);
      return existing.id;
    }
  }
  const created = db.saveLyricsSet(artistId, CURATED_ALBUM, songs.length, songs);
  return Number(created.id);
}

/** The route's request body, read once so the wire keys live beside the build:
 *  the modal posts `{ selections, provider, model }`, and `provider_name` is
 *  accepted too so a hand-written or older caller does not have to know that. */
export function curatedProfileRequest(body: any): {
  selections: unknown;
  provider: string;
  model?: string;
} {
  return {
    selections: body?.selections,
    provider: body?.provider ?? body?.provider_name,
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
  const setId = curatedSetId(artistId, songs);
  const profileData = await build(artist.name, CURATED_ALBUM, songs, provider, model);
  const profile = db.saveProfile(setId, provider, model || '', profileData);
  const lyricsSet = db.getLyricsSet(setId);
  if (!lyricsSet) throw new Error('Curated album vanished after the build');
  return { lyrics_set: lyricsSet, profile };
}
