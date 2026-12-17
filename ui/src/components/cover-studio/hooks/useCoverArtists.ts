// useCoverArtists.ts — Cover Studio's artist seam: the three snapshot reads
// (artists, lyrics sets, presets), the artist and preset the controls edit, and
// the albums those reads derive, including YuE2's per-artist album list.
//
// The tables themselves are model/coverArtists.ts; this hook is the state they
// are computed from. The two seeding blocks are render-time and self-converging
// rather than effects — each records what it seeded, so it runs once per
// snapshot pair (the restored preset) or per artist (YuE2's albums) and never
// fights a choice made afterwards.
//
// A state value's key is the storage key's tail: `selectedArtistId` is
// `cover-studio-selectedArtistId`, so moving a field here cannot drop a draft.

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import { useCoverState } from './useCoverState';
import { artistPresetsOf, yue2CoverArtists } from '../model/coverArtists';
import type { AlbumPreset, Artist, LyricsSet } from '@/services/lireekApi';
import type { Yue2RenderMode } from '../build/yue2RenderMode';

interface AlbumRow {
  lsId: number;
  album: string;
  preset: AlbumPreset | null;
}

interface CoverArtistDeps {
  /** Lead-sheet backends (YuE2, Heartmula) pick their source in the score seam. */
  leadSheetMode: boolean;
  /** ACE's audio-transform mode picks an adapter, not an artist. */
  audioTransformMode: boolean;
  /** The YuE2 album list exists only while YuE2 is the active backend. */
  yue2Mode: boolean;
  /** The albums follow the mode: 'artist' seeds them from the picked artist. */
  renderMode: Yue2RenderMode;
}

export function useCoverArtists({
  leadSheetMode,
  audioTransformMode,
  yue2Mode,
  renderMode,
}: CoverArtistDeps) {
  // Bulk snapshots avoid a per-artist and per-album request fan-out.
  const artistsQuery = useQuery(snapshotOptions<Artist[]>('lireek', '/lireek/artists'));
  const setsQuery = useQuery(snapshotOptions<LyricsSet[]>('lireek', '/lireek/lyrics-sets'));
  const presetsQuery = useQuery(
    snapshotOptions<{ presets: AlbumPreset[] }>('lireek', '/lireek/presets'),
  );
  const artists = artistsQuery.data ?? [];
  const allSets = setsQuery.data ?? [];
  const allPresets = presetsQuery.data?.presets ?? [];
  const isLoadingArtists = artistsQuery.isPending;
  const isLoadingYue2Artists = setsQuery.isPending || presetsQuery.isPending;
  const [selectedArtistId, setSelectedArtistId] = useCoverState<number | null>(
    'selectedArtistId',
    null,
  );
  const [selectedPreset, setSelectedPreset] = useCoverState<AlbumPreset | null>(
    'selectedPreset',
    null,
  );
  const [artistCaption, setArtistCaption] = useCoverState<string>('artistCaption', '');
  const artistPresets = artistPresetsOf(allSets, allPresets, selectedArtistId);

  // The one-time adopt of the restored artist's preset, in the first render
  // that has both snapshots.
  const [restoredPresetLoaded, setRestoredPresetLoaded] = useState(false);
  if (!restoredPresetLoaded && setsQuery.data && presetsQuery.data) {
    setRestoredPresetLoaded(true);
    if (!leadSheetMode && !audioTransformMode && selectedArtistId && !selectedPreset) {
      const ids = new Set(
        setsQuery.data.filter((ls) => ls.artist_id === selectedArtistId).map((ls) => ls.id),
      );
      const preset = presetsQuery.data.presets.find(
        (p) => ids.has(p.lyrics_set_id) && p.adapter_path,
      );
      if (preset) setSelectedPreset(preset);
    }
  }

  const [selectedYue2ArtistId, setSelectedYue2ArtistId] = useCoverState<number | null>(
    'selectedYue2ArtistId',
    null,
  );
  const [selectedYue2LyricsSetId, setSelectedYue2LyricsSetId] = useCoverState<number | null>(
    'selectedYue2LyricsSetId',
    null,
  );
  const yue2Artists = yue2CoverArtists(artists, allSets, allPresets);
  const [yue2AlbumsForArtistId, setYue2AlbumsForArtistId] = useState<number | null>(null);
  const [yue2Albums, setYue2Albums] = useState<AlbumRow[]>([]);

  // The artist's YuE2 albums for artist mode, derived during render and keyed
  // on the snapshots and artist — deliberately not on the chosen album, which
  // picking one changes.
  const [yue2AlbumsSeeded, setYue2AlbumsSeeded] = useState<{
    artist: number | null;
    sets: unknown;
    presets: unknown;
  } | null>(null);
  if (
    yue2Mode &&
    renderMode === 'artist' &&
    selectedYue2ArtistId != null &&
    setsQuery.data &&
    presetsQuery.data &&
    (!yue2AlbumsSeeded ||
      yue2AlbumsSeeded.artist !== selectedYue2ArtistId ||
      yue2AlbumsSeeded.sets !== setsQuery.data ||
      yue2AlbumsSeeded.presets !== presetsQuery.data)
  ) {
    setYue2AlbumsSeeded({
      artist: selectedYue2ArtistId,
      sets: setsQuery.data,
      presets: presetsQuery.data,
    });
    const presets = new Map(presetsQuery.data.presets.map((p) => [p.lyrics_set_id, p]));
    const available = setsQuery.data
      .filter((ls) => ls.artist_id === selectedYue2ArtistId)
      .map((ls) => ({
        lsId: ls.id,
        album: ls.album || String(ls.id),
        preset: presets.get(ls.id) ?? null,
      }))
      .filter((a) => a.preset?.yue2_ar_adapter_path && a.preset?.yue2_nar_adapter_path);
    setYue2Albums(available);
    setYue2AlbumsForArtistId(selectedYue2ArtistId);
    const chosen = available.find((a) => a.lsId === selectedYue2LyricsSetId) || available[0];
    if (chosen && chosen.lsId !== selectedYue2LyricsSetId) setSelectedYue2LyricsSetId(chosen.lsId);
  }

  return {
    artists,
    allSets,
    allPresets,
    isLoadingArtists,
    isLoadingYue2Artists,
    selectedArtistId,
    setSelectedArtistId,
    selectedPreset,
    setSelectedPreset,
    artistCaption,
    setArtistCaption,
    artistPresets,
    yue2Artists,
    selectedYue2ArtistId,
    setSelectedYue2ArtistId,
    selectedYue2LyricsSetId,
    setSelectedYue2LyricsSetId,
    yue2AlbumsForArtistId,
    setYue2AlbumsForArtistId,
    yue2Albums,
    setYue2Albums,
  };
}
