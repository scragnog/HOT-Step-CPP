// coverArtists.ts — pure artist, album and preset tables for Cover Studio.
//
// Split out of CoverStudio.tsx: the studio keeps the state and the JSX, this
// module answers the three questions the panels ask of that state. No React,
// no I/O, callable from a test and from the shell.

import type { AlbumPreset, Artist, LyricsSet } from '../../../services/lireekApi';
import type { Yue2RenderMode } from '../build/yue2RenderMode';

/** A lyrics set as the album pickers need it: its id, its name, and its preset. */
interface AlbumRow {
  lsId: number;
  album: string;
  preset: AlbumPreset | null;
}

/** The lyrics sets of one artist, each with its preset when it has one. */
export function artistPresetsOf(
  sets: LyricsSet[],
  presets: AlbumPreset[],
  artistId: number | null,
): AlbumRow[] {
  return sets
    .filter((ls) => ls.artist_id === artistId)
    .map((ls) => ({
      lsId: ls.id,
      album: ls.album || String(ls.id),
      preset: presets.find((p) => p.lyrics_set_id === ls.id) ?? null,
    }));
}

/** The lyrics sets a preset makes renderable: both YuE2 halves present. */
function yue2EligibleSetIds(presets: AlbumPreset[]): Set<number> {
  return new Set(
    presets
      .filter((p) => p.yue2_ar_adapter_path && p.yue2_nar_adapter_path)
      .map((p) => p.lyrics_set_id),
  );
}

/** The artists with at least one lyrics set a two-half preset can cover. */
export function yue2CoverArtists(
  artists: Artist[],
  sets: LyricsSet[],
  presets: AlbumPreset[],
): Artist[] {
  const eligible = yue2EligibleSetIds(presets);
  return artists.filter((a) => sets.some((ls) => ls.artist_id === a.id && eligible.has(ls.id)));
}

/** A saved render mode, mapped to today's modes: 'pair' was the old name for custom. */
export function restoreRenderMode(saved: string): Yue2RenderMode {
  return saved === 'pair' ? 'custom' : saved === 'artist' || saved === 'custom' ? saved : 'base';
}

/**
 * The adapter whose dataset captions this render can offer, or '' when it can
 * offer none: the picked album's own in artist mode, the picked adapter
 * otherwise, and nothing in base mode.
 */
export function coverCaptionAdapter(input: {
  yue2Mode: boolean;
  renderMode: Yue2RenderMode;
  albums: AlbumRow[];
  lyricsSetId: number | null;
  ar: string;
  nar: string;
}): string {
  const { yue2Mode, renderMode, albums, lyricsSetId, ar, nar } = input;
  if (!yue2Mode || renderMode === 'base') return '';
  const album = albums.find((a) => a.lsId === lyricsSetId) || albums[0];
  return renderMode === 'artist'
    ? album?.preset?.yue2_ar_adapter_path || album?.preset?.yue2_nar_adapter_path || ''
    : ar || nar;
}
