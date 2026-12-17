// queueSelectionModel.ts — pure selection maths for the Lyric Studio bulk queue.
//
// Split out of QueuePanel.tsx: the panel keeps the state and
// the JSX, this module decides which albums and songs a bulk run would submit.
// No React, no I/O — every function here is callable from a test.

import type { AlbumPreset, Generation, LyricsSet, Profile } from '@/services/lireekApi';

/** Which end of an album's written songs to take when queueing a fixed number. */
export type AudioOrder = 'newest' | 'oldest';

/** Which already-done songs to leave out of a bulk audio run.
 *  'generated'  — anything that has ever been rendered
 *  'downloaded' — only ones you kept a copy of, so unloved renders can be re-rolled
 *  'none'       — queue everything */
export type AudioSkipMode = 'generated' | 'downloaded' | 'none';

/** One album's worth of written songs, ready to queue for audio. */
export interface AudioAlbumRow {
  lyricsSetId: number;
  artistId: number;
  artistName: string;
  album: string;
  /** Newest first. */
  gens: Generation[];
  /** Songs the skip filter removed BEFORE the newest/oldest slice. Surfaced on
   *  the row because the removal is otherwise invisible: with the default
   *  "skip generated", an already-rendered newest song silently slides the
   *  "Newest first" window down onto older lyrics. */
  skipped: number;
  /** True when a skipped song is newer than every included one — the exact
   *  case where "Newest first" will not queue the newest lyric. */
  skippedNewer: boolean;
}

export type PresetStatus = 'complete' | 'partial' | 'missing';

/** The panel's five bulk modes. */
export type QueueMode = 'profile' | 'generate' | 'audio' | 'presets' | 'fetch-lyrics';

export function getPresetStatus(preset?: AlbumPreset | null): PresetStatus {
  if (!preset) return 'missing';
  const hasAdapter = !!preset.adapter_path;
  const hasRef = !!preset.reference_track_path;
  if (hasAdapter && hasRef) return 'complete';
  if (hasAdapter || hasRef) return 'partial';
  return 'missing';
}

export const PRESET_BADGE: Record<PresetStatus, { label: string; color: string; icon: string }> = {
  complete: { label: 'PRESET', color: 'bg-green-900/30 text-green-400', icon: '✓' },
  partial: { label: 'PARTIAL', color: 'bg-amber-900/30 text-amber-400', icon: '⚠' },
  missing: { label: 'NONE', color: 'bg-red-900/30 text-red-400', icon: '✕' },
};

export interface AudioAlbumFold {
  gens: Generation[];
  profiles: Profile[];
  lyricsSets: LyricsSet[];
  skip: AudioSkipMode;
}

/**
 * Written songs folded into one row per album. `/generations/all` returns
 * artist_id and artist_name but not lyrics_set_id (the route predates it), so
 * the album is recovered through the profile — which is also what
 * captureWrittenSongIntent needs in order to look the album preset up.
 *
 * Rows are sorted by artist then album, case-insensitively.
 */
export function foldAudioAlbums({
  gens,
  profiles,
  lyricsSets,
  skip,
}: AudioAlbumFold): AudioAlbumRow[] {
  const profileToSet = new Map(profiles.map((p) => [p.id, p.lyrics_set_id]));
  const rows = new Map<number, AudioAlbumRow>();
  const skippedBySet = new Map<number, { n: number; newest: string }>();
  for (const g of gens) {
    const lsId = profileToSet.get(g.profile_id);
    if (lsId == null) continue; // orphan generation, nothing to queue against
    // Leave out lyrics that are already "done". Both markers are permanent, so
    // this holds for songs whose audio was downloaded and then deleted — which
    // is the normal end state for a track that turned out well.
    const skippedOut =
      (skip === 'generated' && (g.audio_generated_count ?? 0) > 0) ||
      (skip === 'downloaded' && (g.download_count ?? 0) > 0);
    if (skippedOut) {
      const s = skippedBySet.get(lsId) ?? { n: 0, newest: '' };
      s.n++;
      if ((g.created_at || '') > s.newest) s.newest = g.created_at || '';
      skippedBySet.set(lsId, s);
      continue;
    }
    let row = rows.get(lsId);
    if (!row) {
      const ls = lyricsSets.find((l) => l.id === lsId);
      row = {
        lyricsSetId: lsId,
        artistId: g.artist_id ?? ls?.artist_id ?? 0,
        artistName: g.artist_name || ls?.artist_name || 'Unknown',
        album: g.album || ls?.album || '',
        gens: [],
        skipped: 0,
        skippedNewer: false,
      };
      rows.set(lsId, row);
    }
    row.gens.push(g);
  }
  for (const row of rows.values()) {
    row.gens.sort((a, b) => (b.created_at || '').localeCompare(a.created_at || '') || b.id - a.id);
    const s = skippedBySet.get(row.lyricsSetId);
    if (s) {
      row.skipped = s.n;
      row.skippedNewer = s.newest > (row.gens[0]?.created_at || '');
    }
  }
  return Array.from(rows.values()).sort(
    (a, b) =>
      a.artistName.localeCompare(b.artistName, undefined, { sensitivity: 'base' }) ||
      a.album.localeCompare(b.album, undefined, { sensitivity: 'base' }),
  );
}

export interface AlbumTrackChoice {
  /** Off means "take N per album"; only then do order and count mean anything. */
  allTracks: boolean;
  order: AudioOrder;
  count: number;
}

/** The songs this album would contribute under the current count/order settings. */
export function tracksForAlbum(
  row: AudioAlbumRow,
  { allTracks, order, count }: AlbumTrackChoice,
): Generation[] {
  if (allTracks) return row.gens;
  // gens are newest-first, so reversing gives oldest-first and the slice reads the same way
  const ordered = order === 'newest' ? row.gens : [...row.gens].reverse();
  return ordered.slice(0, count);
}

export interface PresetStats {
  complete: number;
  partial: number;
  missing: number;
}

/** How many albums already have a complete / partial / missing preset. */
export function presetStatsFor(
  lyricsSets: LyricsSet[],
  presets: Map<number, AlbumPreset>,
): PresetStats {
  const stats: PresetStats = { complete: 0, partial: 0, missing: 0 };
  for (const ls of lyricsSets) stats[getPresetStatus(presets.get(ls.id))]++;
  return stats;
}

/** The "hide profiles with ≥ N generations" box, parsed. Empty or junk means
 *  "no filter". */
export function parseThreshold(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === '') return null;
  const parsed = parseInt(trimmed);
  return isNaN(parsed) ? null : parsed;
}

export interface SelectAllScope {
  mode: QueueMode;
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  /** The albums the audio filter is currently showing. */
  audioVisible: AudioAlbumRow[];
  /** Generations per profile id. */
  genCounts: Map<number, number>;
  /** `parseThreshold` of the mode's filter box. */
  threshold: number | null;
}

/** Every id "Select all" would tick in this mode. The audio mode only takes
 *  what its filter is showing; the profile mode only unprofiled albums. */
export function selectableIds({
  mode,
  lyricsSets,
  profiles,
  audioVisible,
  genCounts,
  threshold,
}: SelectAllScope): number[] {
  if (mode === 'profile') {
    const profiledSetIds = new Set(profiles.map((p) => p.lyrics_set_id));
    return lyricsSets.filter((ls) => !profiledSetIds.has(ls.id)).map((ls) => ls.id);
  }
  if (mode === 'generate') {
    return profiles
      .filter((p) => threshold == null || (genCounts.get(p.id) || 0) < threshold)
      .map((p) => p.id);
  }
  if (mode === 'audio') return audioVisible.map((r) => r.lyricsSetId);
  return lyricsSets.map((ls) => ls.id);
}

/** Album ids whose preset is in one of `statuses`. */
export function presetIdsByStatus(
  lyricsSets: LyricsSet[],
  presets: Map<number, AlbumPreset>,
  statuses: PresetStatus[],
): number[] {
  return lyricsSets
    .filter((ls) => statuses.includes(getPresetStatus(presets.get(ls.id))))
    .map((ls) => ls.id);
}

export interface BulkDraftScope {
  mode: 'profile' | 'generate';
  selected: Set<number>;
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  genCounts: Map<number, number>;
  /** Generations per profile when fill mode is off. */
  count: number;
  fillMode: boolean;
  fillTarget: number;
  noThink: boolean;
}

/** One row the streaming queue will run; the caller adds provider and model. */
export type BulkQueueDraft =
  | { type: 'profile'; targetId: number; label: string }
  | { type: 'generate'; targetId: number; label: string; count: number; noThink?: boolean };

/** The rows a "Queue N" click submits. Generate drafts at or below the fill
 *  target are dropped, so an empty result means every album is already full. */
export function buildBulkDrafts({
  mode,
  selected,
  lyricsSets,
  profiles,
  genCounts,
  count,
  fillMode,
  fillTarget,
  noThink,
}: BulkDraftScope): BulkQueueDraft[] {
  if (mode === 'profile') {
    return Array.from(selected).map((lsId) => {
      const ls = lyricsSets.find((l) => l.id === lsId);
      return {
        type: 'profile' as const,
        targetId: lsId,
        label: `Profile: ${ls?.artist_name || '?'} — ${ls?.album || 'Unknown'}`,
      };
    });
  }
  return Array.from(selected)
    .map((profileId) => {
      const profile = profiles.find((p) => p.id === profileId);
      const ls = lyricsSets.find((l) => l.id === profile?.lyrics_set_id);
      const existing = genCounts.get(profileId) || 0;
      const perProfile = fillMode ? Math.max(0, fillTarget - existing) : count;
      return {
        type: 'generate' as const,
        targetId: profileId,
        label: `Generate: ${ls?.artist_name || '?'} — ${ls?.album || 'Unknown'}${noThink ? ' · ⚡ no-think' : ''}`,
        count: perProfile,
        noThink: noThink || undefined,
      };
    })
    .filter((item) => item.count > 0);
}
