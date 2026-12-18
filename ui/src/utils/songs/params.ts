// params.ts — the one reader for a song's generation parameters.
//
// `songs.generation_params` is a JSON *string* in the DB; normalizeSong()
// (services/api.ts) parses it into `generationParams`. Both spellings reach
// components, and not every surface goes through normalizeSong (a raw row, an
// export file, a workflow payload), so readers used to spell their own fallback
// — several cast the string to an object, or spread it into a file, and read
// nothing (or garbage) without failing. This is the only place that rule lives.

import type { Song, SongParams } from '@/types';
import { parseJson } from '@/utils/json';

/** Re-exported: `Song['generationParams']` is this type, and a second
 *  declaration of it could drift from the one `Song` uses. */
export type { SongParams };

/**
 * A song's generation parameters as an object — the camelCase object when the
 * API layer produced one, otherwise the raw row parsed if it is JSON. Never a
 * string, never throws, never null.
 */
export function songParams(song: Pick<Song, 'generationParams' | 'generation_params'>): SongParams {
  const parsed = song.generationParams;
  if (parsed && typeof parsed === 'object') return parsed;
  const raw = song.generation_params;
  if (raw && typeof raw === 'object') return raw as SongParams;
  if (typeof raw === 'string') {
    const value = parseJson<unknown>(raw, null);
    if (value && typeof value === 'object') return value as SongParams;
  }
  return {};
}
