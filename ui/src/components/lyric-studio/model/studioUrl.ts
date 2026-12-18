// studioUrl.ts — the lyric studio's address, in both directions.
//
// The studio is deep-linkable: artist, album and tab all live in the path, and
// the router that reads it back (`useViewRouting`) is the same one that writes
// it. Keeping the two halves in one module means a route that is built cannot
// stop being parseable without this file saying so, and the round trip is
// tested (`studioUrl.test.ts`).
//
// The tab names are `ContentTabs`' own union, not a copy: a new tab that is
// added there and not here would build a URL nothing parses.

import type { TabId } from '@/components/lyric-studio/write/ContentTabs';

export const LS_BASE = '/lyric-studio';

/** The studio's path for a selection, or the bare base when nothing is picked. */
export function buildUrl(artistId?: number, albumId?: number, tab?: TabId): string {
  if (artistId && albumId && tab) return `${LS_BASE}/artist/${artistId}/album/${albumId}/${tab}`;
  if (artistId && albumId) return `${LS_BASE}/artist/${artistId}/album/${albumId}`;
  if (artistId) return `${LS_BASE}/artist/${artistId}`;
  return LS_BASE;
}

/** What a path names. Anything unrecognised reads as the bare studio. */
export function parseUrl(path: string): { artistId?: number; albumId?: number; tab?: TabId } {
  const m = path.match(
    /\/lyric-studio\/artist\/(\d+)(?:\/album\/(\d+)(?:\/(source-lyrics|profiles|write-lyrics|written-songs|recordings))?)?/,
  );
  if (!m) return {};
  return {
    artistId: Number(m[1]),
    albumId: m[2] ? Number(m[2]) : undefined,
    tab: (m[3] as TabId) || undefined,
  };
}
