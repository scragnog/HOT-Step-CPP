/**
 * songsColumn.ts — the `songs` column of a lyrics set, in both of the shapes it
 * arrives in.
 *
 * On the wire it is JSON text; once a query has parsed it, it is an array. Five
 * components each carried their own `parseSongs` (and a sixth inlined the same
 * ternary), all with the same try/catch — so the seam cases (a missing column, a
 * value an older build stored as something else) are answered here once.
 */

import type { SongLyric } from '@/services/lireekApi';
import { parseJson } from '@/utils/json';

/** The parsed array. A missing, unreadable or non-array value reads as no
 *  songs rather than crashing the caller that is about to call `.length`. */
export function parseSongsColumn(songs: SongLyric[] | string | null | undefined): SongLyric[] {
  if (Array.isArray(songs)) return songs;
  if (typeof songs !== 'string' || songs === '') return [];
  const parsed = parseJson<unknown>(songs, null);
  return Array.isArray(parsed) ? (parsed as SongLyric[]) : [];
}
