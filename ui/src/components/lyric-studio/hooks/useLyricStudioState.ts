import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { readSnapshot, snapshotOptions } from '@/queries/cover-lyrics/reads';
import type { AlbumPreset, Artist, Generation, LyricsSet, Profile } from '@/services/lireekApi';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';
import { useGlobalEvent } from '@/hooks/useGlobalEvent';
import { useBackendStore } from '@/stores/backendStore';
import { useAudioGenQueueSelector, useResumeQueue } from '@/stores/audioGenQueueStore';
import { restoreLyricQueue } from '@/stores/lyricStreamStore';
import { usePlaybackSelector } from '@/stores/playbackStore';
import { useAuth } from '@/context/AuthContext';
import { readSessionString, writeSessionString } from '@/utils/storage/sessionStorage';
import { logError, logWarn } from '@/utils/log';
import { fillMissingArtwork } from '@/components/lyric-studio/model/albumArtwork';
import {
  ADAPTER_FILTER_KEY,
  presetAdapterFor,
} from '@/components/lyric-studio/model/albumPresetAdapter';
import { buildUrl, parseUrl } from '@/components/lyric-studio/model/studioUrl';
import type { NavState } from '@/components/lyric-studio/model/navigation';
import type { TabId } from '@/components/lyric-studio/write/ContentTabs';
import {
  loadSelections,
  saveSelections,
  type ModelSelections,
} from '@/components/lyric-studio/write/providerSelectorModel';

export function useLyricStudioState() {
  const { token } = useAuth();

  // ── Navigation ──
  const [nav, setNav] = useState<NavState>({
    level: 'artists',
    selectedArtist: null,
    selectedAlbum: null,
  });

  // ── Data ──
  const artistsQuery = useQuery(snapshotOptions<Artist[]>('lireek', '/lireek/artists'));
  const albumListPath = `/lireek/lyrics-sets?artist_id=${nav.selectedArtist?.id ?? ''}`;
  const albumsQuery = useQuery({
    ...snapshotOptions<LyricsSet[]>('lireek', albumListPath),
    enabled: !!nav.selectedArtist,
  });
  const detailPath = `/lireek/lyrics-sets/${nav.selectedAlbum?.id ?? ''}/full-detail`;
  const detailQuery = useQuery({
    ...snapshotOptions<{ lyrics_set: LyricsSet; profiles: Profile[]; generations: Generation[] }>(
      'lireek',
      detailPath,
    ),
    enabled: !!nav.selectedAlbum,
  });
  const artists = useMemo(() => artistsQuery.data ?? [], [artistsQuery.data]);
  const albums = useMemo(
    () => (nav.selectedArtist ? (albumsQuery.data ?? []) : []),
    [albumsQuery.data, nav.selectedArtist],
  );
  const profiles = useMemo(
    () => (nav.selectedAlbum ? (detailQuery.data?.profiles ?? []) : []),
    [detailQuery.data, nav.selectedAlbum],
  );
  const generations = nav.selectedAlbum ? (detailQuery.data?.generations ?? []) : [];
  const artistsLoading = artistsQuery.isPending;
  const albumsLoading = albumsQuery.isPending && !!nav.selectedArtist;
  // Keep the selected album's snapshot current once its full detail lands (the
  // list row lacks fields the album page shows). Render-time, keyed on the
  // answer, so the header never paints a half-filled album.
  const detailAlbum = detailQuery.data?.lyrics_set;
  const [albumSnapshotSeen, setAlbumSnapshotSeen] = useState<LyricsSet | null>(null);
  if (detailAlbum && detailAlbum !== albumSnapshotSeen) {
    setAlbumSnapshotSeen(detailAlbum);
    setNav((prev) =>
      prev.selectedAlbum?.id === detailAlbum.id ? { ...prev, selectedAlbum: detailAlbum } : prev,
    );
  }

  // ── Tabs ──
  const [activeTab, setActiveTab] = useState<TabId>('source-lyrics');
  const [recordingsFilter, setRecordingsFilter] = useState<number | null>(null);
  const [songCount, setSongCount] = useState(0);
  const [recordingsRefreshKey, setRecordingsRefreshKey] = useState(0);

  const isRestoringUrl = useRef(false);

  // ── Modals ──
  const [fetchModalOpen, setFetchModalOpen] = useState(false);
  const [fetchModalPrefill, setFetchModalPrefill] = useState<string | undefined>();
  const [presetModalOpen, setPresetModalOpen] = useState(false);
  const [queueOpen, setQueueOpen] = useState(false);
  // Single source of truth for the provider/model picker: AlbumHeader and
  // ArtistPageSidebar used to each keep their own copy loaded from
  // localStorage, so picking a provider there never re-rendered this
  // component — the tabs/QueuePanel below kept submitting whatever
  // loadSelections() had returned on LyricStudioV2's last unrelated render.
  const [modelSelections, setModelSelections] = useState<ModelSelections>(loadSelections);
  const handleSelectionsChange = useCallback((sel: ModelSelections) => {
    setModelSelections(sel);
    saveSelections(sel);
  }, []);
  const [promptEditorOpen, setPromptEditorOpen] = useState(false);
  const [addArtistModalOpen, setAddArtistModalOpen] = useState(false);
  const [addAlbumModalOpen, setAddAlbumModalOpen] = useState(false);
  const [addSongModalOpen, setAddSongModalOpen] = useState(false);
  const [curatedModalOpen, setCuratedModalOpen] = useState(false);

  // ── Bulk queue data ──
  const allSetsQuery = useQuery({
    ...snapshotOptions<LyricsSet[]>('lireek', '/lireek/lyrics-sets'),
    enabled: queueOpen,
  });
  const allProfilesQuery = useQuery({
    ...snapshotOptions<Profile[]>('lireek', '/lireek/profiles'),
    enabled: queueOpen,
  });
  const allLyricsSets = allSetsQuery.data ?? [];
  const allProfiles = allProfilesQuery.data ?? [];

  const presetsQuery = useQuery(
    snapshotOptions<{ presets: Array<AlbumPreset & { artist_id?: number }> }>(
      'lireek',
      '/lireek/presets',
    ),
  );
  // Per engine: the field that engine's renders read from the album preset.
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const activeBackendName = useBackendStore(
    (s) => s.backends.find((b) => b.id === s.activeBackendId)?.displayName ?? s.activeBackendId,
  );
  const adapterPresets = (presetsQuery.data?.presets ?? []).filter((p) =>
    presetAdapterFor(p, activeBackendId),
  );
  const adapterAlbumIds = new Set(adapterPresets.map((p) => p.lyrics_set_id));
  const adapterAlbumCounts = new Map<number, number>();
  for (const p of adapterPresets) {
    if (p.artist_id)
      adapterAlbumCounts.set(p.artist_id, (adapterAlbumCounts.get(p.artist_id) ?? 0) + 1);
  }

  // The "Has <engine> adapter" switch. Off by default; lasts for the session.
  // On, it narrows the artist list, the artists' album counts and the album
  // grid alike to albums whose preset assigns this engine an adapter.
  const [adapterOnly, setAdapterOnlyState] = useState(
    () => readSessionString(ADAPTER_FILTER_KEY) === '1',
  );
  const setAdapterOnly = useCallback((on: boolean) => {
    setAdapterOnlyState(on);
    writeSessionString(ADAPTER_FILTER_KEY, on ? '1' : '0');
  }, []);
  const shownAlbums = adapterOnly ? albums.filter((a) => adapterAlbumIds.has(a.id)) : albums;

  // ── Playback (for backdrop effect) ──
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const currentPlaybackTrack = usePlaybackSelector((s) => s.currentTrack);

  // ── Audio generation ──
  useResumeQueue(token || undefined);
  useEffect(() => {
    if (token)
      void restoreLyricQueue(token).catch((error) =>
        logError('LyricStudioV2', 'restore lyric queue failed', error),
      );
  }, [token]);
  const completionCounter = useAudioGenQueueSelector((s) => s.completionCounter);

  // ── Initial artwork + URL restore from the artists observer ──
  const initialLoad = useRef({
    path: window.location.pathname,
    artworkStarted: false,
    restored: false,
  });
  const restoreFromUrl = useCallback(
    async (signal: AbortSignal) => {
      const artistsList = artistsQuery.data;
      if (!artistsList || initialLoad.current.restored) return;
      if (!initialLoad.current.artworkStarted) {
        initialLoad.current.artworkStarted = true;
        void fillMissingArtwork(artistsList, 'artist');
      }
      const initialPath = initialLoad.current.path;
      if (signal.aborted || initialPath !== window.location.pathname) return;
      const parsed = parseUrl(initialPath);
      if (!parsed.artistId) {
        initialLoad.current.restored = true;
        return;
      }
      isRestoringUrl.current = true;
      try {
        const artist = artistsList.find((a) => a.id === parsed.artistId);
        if (!artist) {
          initialLoad.current.restored = true;
          return;
        }
        const lyrics_sets = await readSnapshot<LyricsSet[]>(
          'lireek',
          `/lireek/lyrics-sets?artist_id=${artist.id}`,
          { signal },
          0,
        );
        if (signal.aborted || initialPath !== window.location.pathname) return;
        initialLoad.current.restored = true;

        if (parsed.albumId) {
          const album = lyrics_sets.find((a) => a.id === parsed.albumId);
          if (!album) {
            setNav({ level: 'albums', selectedArtist: artist, selectedAlbum: null });
            return;
          }
          setNav({ level: 'album-detail', selectedArtist: artist, selectedAlbum: album });
          if (parsed.tab) setActiveTab(parsed.tab);
        } else {
          setNav({ level: 'albums', selectedArtist: artist, selectedAlbum: null });
        }
      } finally {
        isRestoringUrl.current = false;
      }
    },
    [artistsQuery.data],
  );
  useAsyncEffect(restoreFromUrl);

  // ── Load albums ──
  const loadAlbums = useCallback(async (artistId: number) => {
    const lyrics_sets = await readSnapshot<LyricsSet[]>(
      'lireek',
      `/lireek/lyrics-sets?artist_id=${artistId}`,
      {},
      0,
    );
    void fillMissingArtwork(
      lyrics_sets.filter((album) => !!album.album),
      'album',
    );
  }, []);

  // ── Load album detail data ──
  const loadAlbumData = useCallback(async (albumId: number) => {
    try {
      await readSnapshot('lireek', `/lireek/lyrics-sets/${albumId}/full-detail`, {}, 0);
    } catch (err) {
      logWarn('LyricStudioV2', 'Failed to load album:', err);
    }
  }, []);

  // ── Navigation handlers ──
  const pushUrl = useCallback((artistId?: number, albumId?: number, tab?: TabId) => {
    if (isRestoringUrl.current) return;
    const url = buildUrl(artistId, albumId, tab);
    if (window.location.pathname !== url) window.history.pushState({}, '', url);
  }, []);

  const handleSelectArtist = useCallback(
    (artist: Artist) => {
      setSongCount(0);
      setNav({ level: 'albums', selectedArtist: artist, selectedAlbum: null });
      loadAlbums(artist.id);
      pushUrl(artist.id);
    },
    [loadAlbums, pushUrl],
  );

  const handleSelectAlbum = useCallback(
    (album: LyricsSet) => {
      setNav((prev) => ({ ...prev, level: 'album-detail', selectedAlbum: album }));
      setActiveTab('source-lyrics');
      pushUrl(nav.selectedArtist?.id, album.id, 'source-lyrics');
    },
    [pushUrl, nav.selectedArtist],
  );

  // Reactive album data loading. A newly opened album starts with no songs
  // counted (render-time, keyed on the id); the fetch itself stays an effect.
  const openAlbumId = nav.selectedAlbum?.id ?? null;
  const [songCountAlbumId, setSongCountAlbumId] = useState<number | null>(openAlbumId);
  if (songCountAlbumId !== openAlbumId) {
    setSongCountAlbumId(openAlbumId);
    setSongCount(0);
  }
  const albumIdRef = useRef<number | null>(null);
  useEffect(() => {
    const albumId = nav.selectedAlbum?.id ?? null;
    if (albumId === albumIdRef.current) return;
    albumIdRef.current = albumId;
    if (albumId == null) return;

    loadAlbumData(albumId);
  }, [nav.selectedAlbum?.id, loadAlbumData]);

  const handleBackToArtists = useCallback(() => {
    setNav({ level: 'artists', selectedArtist: null, selectedAlbum: null });
    setSongCount(0);
    pushUrl();
  }, [pushUrl]);

  const handleBackToAlbums = useCallback(() => {
    setNav((prev) => ({ ...prev, level: 'albums', selectedAlbum: null }));
    setSongCount(0);
    pushUrl(nav.selectedArtist?.id);
  }, [pushUrl, nav.selectedArtist]);

  const handleTabChange = useCallback(
    (tab: TabId) => {
      setActiveTab(tab);
      pushUrl(nav.selectedArtist?.id, nav.selectedAlbum?.id, tab);
    },
    [pushUrl, nav.selectedArtist, nav.selectedAlbum],
  );

  // ── popstate ──
  const handlePopState = async () => {
    const parsed = parseUrl(window.location.pathname);
    if (!parsed.artistId) {
      setNav({ level: 'artists', selectedArtist: null, selectedAlbum: null });
      setSongCount(0);
      return;
    }
    const artist = artists.find((a) => a.id === parsed.artistId);
    if (!artist) return;
    if (!parsed.albumId) {
      setNav({ level: 'albums', selectedArtist: artist, selectedAlbum: null });
      setSongCount(0);
      loadAlbums(artist.id);
      return;
    }
    const album = albums.find((a) => a.id === parsed.albumId);
    if (album) {
      setNav({ level: 'album-detail', selectedArtist: artist, selectedAlbum: album });
      if (parsed.tab) setActiveTab(parsed.tab);
    }
  };
  useGlobalEvent('popstate', handlePopState);

  const refreshAlbumData = useCallback(() => {
    if (nav.selectedAlbum) loadAlbumData(nav.selectedAlbum.id);
  }, [nav.selectedAlbum, loadAlbumData]);

  // ── Render as / Render from ──
  const [renderAcross, setRenderAcross] = useState<{
    mode: 'as' | 'from';
    gen?: Generation;
  } | null>(null);

  // Refresh album data on audio queue completions. The refetch is the effect;
  // the recordings key is derived from the counter during render.
  useEffect(() => {
    if (completionCounter > 0) refreshAlbumData();
  }, [completionCounter, refreshAlbumData]);
  const [completionsSeen, setCompletionsSeen] = useState(completionCounter);
  if (completionCounter > 0 && completionCounter !== completionsSeen) {
    setCompletionsSeen(completionCounter);
    setRecordingsRefreshKey((k) => k + 1);
  }

  // ── Modals ──
  const openFetchForArtist = useCallback(() => {
    setFetchModalPrefill(nav.selectedArtist?.name);
    setFetchModalOpen(true);
  }, [nav.selectedArtist]);

  const openFetchNew = useCallback(() => {
    setFetchModalPrefill(undefined);
    setFetchModalOpen(true);
  }, []);

  // Queue open helper
  const openQueuePanel = useCallback(async () => {
    try {
      await Promise.all([
        readSnapshot<LyricsSet[]>('lireek', '/lireek/lyrics-sets', {}, 0),
        readSnapshot<Profile[]>('lireek', '/lireek/profiles', {}, 0),
      ]);
    } catch (err) {
      logError('LyricStudioV2', 'Failed to load queue data:', err);
    }
    setQueueOpen(true);
  }, []);

  return {
    token,
    nav,
    setNav,
    artists,
    albums,
    profiles,
    generations,
    artistsLoading,
    albumsLoading,
    activeBackendId,
    activeBackendName,
    adapterAlbumCounts,
    adapterOnly,
    setAdapterOnly,
    shownAlbums,
    isPlaying,
    currentPlaybackTrack,
    completionCounter,
    modelSelections,
    handleSelectionsChange,
    activeTab,
    setActiveTab,
    recordingsFilter,
    setRecordingsFilter,
    songCount,
    setSongCount,
    recordingsRefreshKey,
    setRecordingsRefreshKey,
    loadAlbums,
    loadAlbumData,
    pushUrl,
    handleSelectArtist,
    handleSelectAlbum,
    handleBackToArtists,
    handleBackToAlbums,
    handleTabChange,
    refreshAlbumData,
    renderAcross,
    setRenderAcross,
    fetchModalOpen,
    setFetchModalOpen,
    fetchModalPrefill,
    presetModalOpen,
    setPresetModalOpen,
    queueOpen,
    setQueueOpen,
    promptEditorOpen,
    setPromptEditorOpen,
    addArtistModalOpen,
    setAddArtistModalOpen,
    addAlbumModalOpen,
    setAddAlbumModalOpen,
    addSongModalOpen,
    setAddSongModalOpen,
    curatedModalOpen,
    setCuratedModalOpen,
    allLyricsSets,
    allProfiles,
    openFetchForArtist,
    openFetchNew,
    openQueuePanel,
  };
}
