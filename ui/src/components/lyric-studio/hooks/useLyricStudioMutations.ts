import { useCallback } from 'react';
import { useMutation } from '@tanstack/react-query';
import { lireekApi } from '@/services/lireekApi';
import type { Artist, LyricsSet } from '@/services/lireekApi';
import { readSnapshot } from '@/queries/cover-lyrics/reads';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import type { useLyricStudioState } from './useLyricStudioState';

/** Every lyric-studio command: each is a `useMutation` so pending state and
 *  double-click guards come from `isPending`, and failures keep the transport
 *  as their one notifier (lireekApi invalidates the affected reads on write). */
export function useLyricStudioMutations(opts: {
  studio: ReturnType<typeof useLyricStudioState>;
  showToast: (message: string) => void;
}) {
  const { studio, showToast } = opts;
  const { nav, setNav, loadAlbums, handleSelectArtist, handleSelectAlbum } = studio;

  const deleteArtistMut = useMutation({
    mutationFn: (artist: Artist) => lireekApi.deleteArtist(artist.id),
    onSuccess: (_res, artist) => {
      showToast(`Deleted ${artist.name}`);
    },
  });

  const refreshArtistImageMut = useMutation({
    mutationFn: (artist: Artist) => lireekApi.refreshArtistImage(artist.id),
    onSuccess: (_res, artist) => showToast(`Updated image for ${artist.name}`),
  });

  const setArtistImageMut = useMutation({
    mutationFn: ({ artist, url }: { artist: Artist; url: string }) =>
      lireekApi.setArtistImage(artist.id, url),
    onSuccess: (_res, { artist }) => showToast(`Image updated for ${artist.name}`),
  });

  const deleteAlbumMut = useMutation({
    mutationFn: (album: LyricsSet) => lireekApi.deleteLyricsSet(album.id),
    onSuccess: () => {
      showToast('Album deleted');
      if (nav.selectedArtist) void loadAlbums(nav.selectedArtist.id);
    },
  });

  const refreshAlbumImageMut = useMutation({
    mutationFn: (album: LyricsSet) => lireekApi.refreshAlbumImage(album.id),
    onSuccess: () => showToast('Album image updated'),
  });

  const setAlbumImageMut = useMutation({
    mutationFn: ({ album, url }: { album: LyricsSet; url: string }) =>
      lireekApi.setAlbumImage(album.id, url),
    onSuccess: () => showToast('Album image set'),
  });

  const deleteSongMut = useMutation({
    mutationFn: ({ albumId, index }: { albumId: number; index: number }) =>
      lireekApi.removeSong(albumId, index),
    onSuccess: async (_res, { albumId }) => {
      showToast('Song removed');
      // Read through the album's query so the page's own observer sees the
      // write: a transport call updates this component only.
      const updated = await readSnapshot<LyricsSet>(
        'lireek',
        `/lireek/lyrics-sets/${albumId}`,
        {},
        0,
      );
      setNav((prev) => ({ ...prev, selectedAlbum: updated }));
    },
  });

  const editSongMut = useMutation({
    mutationFn: ({ albumId, index, lyrics }: { albumId: number; index: number; lyrics: string }) =>
      lireekApi.editSong(albumId, index, lyrics),
    onSuccess: (updated) => {
      setNav((prev) => ({ ...prev, selectedAlbum: updated }));
      showToast('Lyrics updated');
    },
  });

  const fetchLyricsMut = useMutation({
    mutationFn: ({
      artist,
      album,
      maxSongs,
    }: {
      artist: string;
      album: string;
      maxSongs: number;
    }) => lireekApi.fetchLyrics({ artist, album: album || undefined, max_songs: maxSongs }),
    onSuccess: async (res) => {
      showToast(`Fetched ${res.songs_fetched} songs`);
      if (nav.selectedArtist && res.artist.id === nav.selectedArtist.id) {
        await loadAlbums(nav.selectedArtist.id);
      }
      if (nav.level === 'artists') handleSelectArtist(res.artist);
    },
  });

  const fetchingLyrics = fetchLyricsMut.isPending;
  const fetchingLabel = fetchLyricsMut.variables
    ? `${fetchLyricsMut.variables.artist}${fetchLyricsMut.variables.album ? ` — ${fetchLyricsMut.variables.album}` : ''}`
    : '';

  const handleDeleteArtist = useCallback(
    (artist: Artist) => {
      const request = confirmDeleteEntity({
        entity: 'artist',
        name: artist.name,
        consequences: ['their albums, profiles and generations'],
      });
      void confirmAction(request).then((ok) => {
        if (ok) deleteArtistMut.mutate(artist);
      });
    },
    [deleteArtistMut],
  );

  const handleRefreshImage = useCallback(
    (artist: Artist) => {
      showToast(`Refreshing image for ${artist.name}...`);
      refreshArtistImageMut.mutate(artist);
    },
    [refreshArtistImageMut, showToast],
  );

  const handleSetImage = useCallback(
    (artist: Artist, url: string) => {
      setArtistImageMut.mutate({ artist, url });
    },
    [setArtistImageMut],
  );

  const handleDeleteAlbum = useCallback(
    (album: LyricsSet) => {
      const request = confirmDeleteEntity({
        entity: 'album',
        name: album.album || 'Top Songs',
        consequences: ['its songs and generations'],
      });
      void confirmAction(request).then((ok) => {
        if (ok) deleteAlbumMut.mutate(album);
      });
    },
    [deleteAlbumMut],
  );

  const handleRefreshAlbumImage = useCallback(
    (album: LyricsSet) => {
      refreshAlbumImageMut.mutate(album);
    },
    [refreshAlbumImageMut],
  );

  const handleSetAlbumImage = useCallback(
    (album: LyricsSet, url: string) => {
      setAlbumImageMut.mutate({ album, url });
    },
    [setAlbumImageMut],
  );

  const handleDeleteSong = useCallback(
    (index: number) => {
      if (!nav.selectedAlbum) return;
      deleteSongMut.mutate({ albumId: nav.selectedAlbum.id, index });
    },
    [nav.selectedAlbum, deleteSongMut],
  );

  const handleEditSong = useCallback(
    (index: number, lyrics: string) => {
      if (!nav.selectedAlbum) return;
      editSongMut.mutate({ albumId: nav.selectedAlbum.id, index, lyrics });
    },
    [nav.selectedAlbum, editSongMut],
  );

  const handleFetchLyrics = useCallback(
    async (artist: string, album: string, maxSongs: number) => {
      showToast(`Fetching lyrics for ${artist}${album ? ` — ${album}` : ''}…`);
      try {
        await fetchLyricsMut.mutateAsync({ artist, album, maxSongs });
      } catch {
        /* interceptor notified */
      }
    },
    [fetchLyricsMut, showToast],
  );

  // ── Manual add handlers ──
  // The modals await these, so each handler returns a Promise; `mutateAsync`
  // keeps that contract while the mutation owns pending/error state.
  const addArtistMut = useMutation({
    mutationFn: ({ name, imageUrl }: { name: string; imageUrl?: string }) =>
      lireekApi.createArtist({ name, image_url: imageUrl }),
    onSuccess: (res) => {
      showToast(`Added ${res.artist.name}`);
      handleSelectArtist(res.artist);
    },
  });

  const addAlbumMut = useMutation({
    mutationFn: ({ albumName, imageUrl }: { albumName?: string; imageUrl?: string }) =>
      lireekApi.createLyricsSet({
        artist_id: nav.selectedArtist!.id,
        album: albumName,
        image_url: imageUrl,
      }),
    onSuccess: async (res, { albumName }) => {
      showToast(`Created ${albumName || 'lyrics collection'}`);
      if (nav.selectedArtist) await loadAlbums(nav.selectedArtist.id);
      handleSelectAlbum(res.lyrics_set);
    },
  });

  const addSongMut = useMutation({
    mutationFn: ({ albumId, title, lyrics }: { albumId: number; title: string; lyrics: string }) =>
      lireekApi.addSongToSet(albumId, { title, lyrics }),
    onSuccess: (updated, { title }) => {
      showToast(`Added "${title}"`);
      setNav((prev) => ({ ...prev, selectedAlbum: updated }));
    },
  });

  const handleAddArtistManual = useCallback(
    async (name: string, imageUrl?: string) => {
      try {
        await addArtistMut.mutateAsync({ name, imageUrl });
      } catch {
        /* interceptor notified */
      }
    },
    [addArtistMut],
  );

  const handleAddAlbumManual = useCallback(
    async (albumName: string | undefined, imageUrl?: string) => {
      if (!nav.selectedArtist) return;
      try {
        await addAlbumMut.mutateAsync({ albumName, imageUrl });
      } catch {
        /* interceptor notified */
      }
    },
    [nav.selectedArtist, addAlbumMut],
  );

  const handleAddSong = useCallback(
    async (title: string, lyrics: string) => {
      if (!nav.selectedAlbum) return;
      try {
        await addSongMut.mutateAsync({ albumId: nav.selectedAlbum.id, title, lyrics });
      } catch {
        /* interceptor notified */
      }
    },
    [nav.selectedAlbum, addSongMut],
  );

  const handleCuratedComplete = useCallback(
    async (lyricsSet: LyricsSet) => {
      if (nav.selectedArtist) await loadAlbums(nav.selectedArtist.id);
      handleSelectAlbum(lyricsSet);
    },
    [nav.selectedArtist, loadAlbums, handleSelectAlbum],
  );

  return {
    fetchingLyrics,
    fetchingLabel,
    handleDeleteArtist,
    handleRefreshImage,
    handleSetImage,
    handleDeleteAlbum,
    handleRefreshAlbumImage,
    handleSetAlbumImage,
    handleDeleteSong,
    handleEditSong,
    handleFetchLyrics,
    handleAddArtistManual,
    handleAddAlbumManual,
    handleAddSong,
    handleCuratedComplete,
  };
}
