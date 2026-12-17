// App.tsx — Root application component
//
// Ported from hot-step-9000: 3-panel resizable layout with
// Sidebar | CreatePanel | SongList | RightSidebar | Player.
//
// Playback is managed by playbackStore — App.tsx just renders WaveSurfer
// DOM hosts and wires their callbacks to the store.

import React, { useState, useCallback, useRef } from 'react';
import { useAppEvent } from '@/hooks/useAppEvent';
import { type ConfirmRequest } from './app/GlobalDialogs';
import { AppChrome } from './app/AppChrome';
import { AppViewContent } from './app/AppViewContent';
import { useMobilePlaylist } from './app/useMobilePlaylist';
import { useDownloadSavedToast } from './app/useDownloadSavedToast';
import { useViewRouting } from './app/useViewRouting';
import { RestartingOverlay, ServerOfflineOverlay } from './app/ServerOverlays';
import { useAppRuntime } from './app/useAppRuntime';
import { useTranslation } from 'react-i18next';
import { useAuth } from './context/AuthContext';
import { useGlobalParamsStore } from './stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useTheme } from './hooks/useTheme';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { songApi } from './services/api';
import { requestNotifyPermissionFromGesture } from './hooks/useJobProgress';
import {
  invalidateSongs,
  patchLibrary,
  removeSongs,
  songsOptions,
} from './queries/shell-queue/songs';
import { enqueueSimpleGen } from './stores/audioGenQueueStore';
import { plural } from '@/utils/format/plural';
import { notify, type ToastType } from './components/shared/feedback/Toast';
import { useGlobalHotkeys } from '@/hooks/useGlobalHotkeys';
import { ConfirmHost } from '@/components/shared/overlays/ConfirmHost';
import { PromptHost } from '@/components/shared/overlays/PromptHost';
import { downloadTrack } from '@/utils/audio/downloadTrack';
import { UpdateReconnectOverlay } from '@/components/settings/UpdateReconnectOverlay';
import {
  usePlaybackSelector,
  togglePlay as pbTogglePlay,
  songToTrack,
  playFromList,
  play as pbPlay,
} from './stores/playbackStore';
import type { Song, GenerationParams } from './types';
import type { CreateIntent } from '../../server/src/contracts/resolution';
import { usePlaylist } from './stores/playlistStore';
import { DisguiseModeProvider } from './hooks/DisguiseModeProvider';
import { useDiscoMode, toggleDiscoMode } from './stores/discoStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { Z } from '@/constants/zLayers';
import { NO_SONGS } from './app/appChrome';


const AppContent: React.FC = () => {
  const { t } = useTranslation();
  // sessionEpoch re-renders this component when the auth-scoped keys move.
  const { token, sessionEpoch, isLoading } = useAuth();
  void sessionEpoch;
  const queryClient = useQueryClient();
  const { activeView, navigateTo } = useViewRouting();
  const songsQuery = useQuery({ ...songsOptions(), enabled: !!token });
  const songs = songsQuery.data?.songs ?? NO_SONGS;
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [mobilePlaylistOpen, setMobilePlaylistOpen] = useState(false);
  const [selectedSong, setSelectedSong] = useState<Song | null>(null);
  const { remove: removeFromPlaylist } = usePlaylist();

  // Resizable panel widths (persisted)
  const [createPanelWidth, setCreatePanelWidth] = usePersistedState('ace-createPanelWidth', 490);
  const [rightSidebarWidth, setRightSidebarWidth] = usePersistedState('ace-rightSidebarWidth', 360);
  const [activitySidebarWidth, setActivitySidebarWidth] = usePersistedState('hs-activitySidebarWidth', 420);
  // Song Details opens only from a track's i button (or a notification);
  // once open it follows whichever track is clicked or played.
  const [showRightSidebar, setShowRightSidebar] = useState(false);
  const showDetails = useCallback((song: Song) => {
    setSelectedSong(song);
    setShowRightSidebar(true);
  }, []);

  // Assistant panel state (persisted)
  const [showAssistant, setShowAssistant] = usePersistedState('hs-showAssistant', false);
  const [assistantWidth, setAssistantWidth] = usePersistedState('hs-assistantWidth', 420);

  // Runtime: queue, live MM3 takes, song-cache events, offline detection, settings.
  const {
    settings,
    setSettings,
    isOffline,
    isRestarting,
    setIsRestarting,
    updateAttempt,
    setUpdateAttempt,
    activeJobCount,
    streamingSongs,
    handleSongCreated,
    enrichCreateParams,
  } = useAppRuntime({
    onSongPatch: (id, patch) =>
      setSelectedSong((prev) => (prev?.id === id ? ({ ...prev, ...patch } as Song) : prev)),
  });

  // Theme state
  const { theme, toggleTheme } = useTheme();

  // ── Playback ──
  // The dock (app/PlayerDock) owns the player selectors and the
  // disco sync; the shell only needs the current track for its lists and details.
  const currentTrack = usePlaybackSelector((s) => s.currentTrack);
  const currentSong = currentTrack as Song | null; // PlaybackTrack is Song-compatible for rendering
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const discoMode = useDiscoMode();

  // Confirm dialog state
  const [confirmDialog, setConfirmDialog] = useState<ConfirmRequest | null>(null);

  const [isShutdown, setIsShutdown] = useState(false);

  // ── URL-based routing ──────────────────────────────────────
  // `activeView` and `navigateTo` come from app/useViewRouting.

  // Direct download helper (reads settings from localStorage)
  const handleDownload = useCallback((song: Song) => downloadTrack(song), []);

  // App toasts share the react-toastify stack (top right, auto-dismiss) with the rest of the app.
  const showToast = useCallback(
    (message: string, type: ToastType = 'success') => notify(message, type),
    [],
  );
  const {
    pendingDeleteItem,
    deleteConfirmDismissed,
    setDeleteConfirmDismissed,
    handleSwipeLeft,
    handleSwipeRight,
    handleDeleteConfirm,
    handleDeleteCancel,
  } = useMobilePlaylist({
    token,
    currentTrackId: currentTrack?.id,
    isPlaying,
    queryClient,
    removeFromPlaylist,
    showToast,
  });

  // downloadTrack.ts saves into the DOWNLOAD_DIR folder when one is set; say where it went.
  useDownloadSavedToast();

  // Disco mode toggle — prompt to enable stem extraction if needed
  const handleToggleDisco = useCallback(() => {
    if (discoMode) {
      // Turning off — always allowed
      toggleDiscoMode();
      return;
    }
    // Turning on — check if stem extraction is enabled
    if (!settings.discoKickExtract) {
      setConfirmDialog({
        title: t('app.confirm.discoTitle', '🪩 Enable Disco Mode?'),
        message: t(
          'app.confirm.discoMessage',
          'Disco mode uses separated drum stems (kick, snare, hi-hat) for beat-reactive visuals. This requires extracting drum stems after each generation (~60-90s extra per song). Enable stem extraction and activate disco mode?',
        ),
        confirmLabel: t('app.confirm.discoEnable', 'Enable & Activate'),
        onConfirm: () => {
          setSettings((prev) => ({ ...prev, discoKickExtract: true }));
          toggleDiscoMode();
          showToast(
            t(
              'app.confirm.discoEnabled',
              '🪩 Disco mode enabled! Drum stems will be extracted for new songs.',
            ),
            'success',
          );
        },
      });
    } else {
      toggleDiscoMode();
    }
  }, [discoMode, settings.discoKickExtract, setSettings, t, showToast]);

  // Play a song from the library (used by SongList, RightSidebar)
  const playSong = useCallback(
    (song: Song) => {
      if (currentTrack?.id === song.id) {
        pbTogglePlay();
        return;
      }
      // A live render is played on its own, not inside a list: it is not in
      // `songs` (it has no row yet), so playFromList would place it at index 0 of
      // somebody else's list and skip/next would jump into the library the moment
      // its tail ended. There is also nothing to show in the details sidebar.
      if (song.streamJobId) {
        pbPlay(songToTrack(song));
        return;
      }
      setSelectedSong(song);
      playFromList(songToTrack(song), songs.map(songToTrack), 'library');
    },
    [currentTrack?.id, songs],
  );

  // Notification click: open the finished song in the details panel.
  useAppEvent('hotstep:open-song', ({ songId }) => {
    if (!songId) return;
    void (async () => {
      try {
        const { song } = await songApi.get(songId);
        if (song) {
          setSelectedSong(song);
          setShowRightSidebar(true);
        }
      } catch {
        /* song gone */
      }
    })();
  });

  // The Create panel hands its current content params up through this ref; the
  // Build by section tab starts its session from them.
  const createParamsRef = useRef<(() => Partial<GenerationParams>) | null>(null);
  const [createTab, setCreateTab] = usePersistedState<'oneshot' | 'build'>('hs-createTab', 'oneshot');

  // Handle generation — merges content params (from CreatePanel) with global engine params (from context)
  const handleGenerate = useCallback(
    (contentParams: Partial<GenerationParams>, contentIntent?: CreateIntent) => {
      if (!token) return;
      // First Generate click is a user gesture: ask once for done notifications.
      void requestNotifyPermissionFromGesture();
      // Merge: global engine params + content-specific params + settings
      const engineParams = useGlobalParamsStore.getState().getGlobalParams();
      const enrichedParams = enrichCreateParams(contentParams);

      enqueueSimpleGen(
        enrichedParams,
        token,
        handleSongCreated,
        contentIntent
          ? {
              ...contentIntent,
              params: {
                ...engineParams,
                ...contentIntent.params,
                source: 'create',
                coResident: settings.coResident,
                cacheLmCodes: settings.cacheLmCodes,
                parallelWhisper: settings.parallelWhisper,
                parallelQualityEval: settings.parallelQualityEval,
                parallelCoverArt: settings.parallelCoverArt,
              },
            }
          : undefined,
      );
    },
    [token, settings, enrichCreateParams, handleSongCreated],
  );

  // Handle delete
  const handleDelete = useCallback(
    async (song: Song) => {
      if (!token) return;
      await songApi.delete(song.id);
      void removeSongs(queryClient, [song.id]);
      if (selectedSong?.id === song.id) setSelectedSong(null);
      showToast(`Deleted "${song.title}"`, 'success');
    },
    [token, selectedSong, queryClient, showToast],
  );


  // Global desktop hotkeys (see utils/hotkeys.ts); "?" opens the cheat sheet.
  const [showHotkeyHelp, setShowHotkeyHelp] = useState(false);
  const openHotkeyHelp = useCallback(() => setShowHotkeyHelp(true), []);
  const closeHotkeyHelp = useCallback(() => setShowHotkeyHelp(false), []);
  const [showPalette, setShowPalette] = useState(false);
  const openPalette = useCallback(() => setShowPalette(true), []);
  const closePalette = useCallback(() => setShowPalette(false), []);
  useGlobalHotkeys(openHotkeyHelp, openPalette);

  // Handle bulk delete
  const handleBulkDelete = useCallback(
    (ids: string[]) => {
      if (!token || ids.length === 0) return;
      setConfirmDialog({
        title: t('app.confirm.bulkDeleteTitle', 'Delete {{count}} {{song}}?', {
          count: ids.length,
          song: plural(ids.length, 'song'),
        }),
        message: t(
          'app.confirm.bulkDeleteMessage',
          'This will permanently delete {{count}} {{track}} and their audio files from disk.',
          { count: ids.length, track: plural(ids.length, 'track') },
        ),
        confirmLabel: t('app.confirm.bulkDeleteConfirm', 'Delete {{count}}', { count: ids.length }),
        danger: true,
        onConfirm: async () => {
          setConfirmDialog(null);
          try {
            await songApi.bulkDelete(ids);
            const idSet = new Set(ids);
            void removeSongs(queryClient, ids);
            if (selectedSong && idSet.has(selectedSong.id)) setSelectedSong(null);
            showToast(
              t('app.confirm.bulkDeleted', 'Deleted {{count}} {{track}}', {
                count: ids.length,
                track: plural(ids.length, 'track'),
              }),
              'success',
            );
          } catch (err) {
            showToast(`Delete failed: ${errorMessage(err)}`, 'error');
          }
        },
      });
    },
    [token, selectedSong, queryClient, t, showToast],
  );

  // Reuse handler
  const [reuseData, setReuseData] = useState<{
    song: Song;
    timestamp: number;
    scoreOnly?: boolean;
  } | null>(null);
  const handleReuse = useCallback(
    (song: Song, scoreOnly?: boolean) => {
      setReuseData({ song, timestamp: Date.now(), scoreOnly });
      navigateTo('create');
    },
    [navigateTo],
  );
  // "Reuse score" from the shared song menu (SongActionsMenu).
  useAppEvent('song-reuse-score', ({ song }) => handleReuse(song, true));

  // Send-to-Cover handler — loads a library track into Cover Studio (#61)
  const [coverSource, setCoverSource] = useState<{ song: Song; timestamp: number } | null>(null);
  const handleSendToCover = useCallback(
    (song: Song) => {
      setCoverSource({ song, timestamp: Date.now() });
      navigateTo('cover-studio');
    },
    [navigateTo],
  );

  // Metadata editor (#60)
  const [metadataEditSong, setMetadataEditSong] = useState<Song | null>(null);
  const handleEditMetadata = useCallback(
    (song: Song) => setMetadataEditSong(song),
    [setMetadataEditSong],
  );

  // Song update handler
  const handleSongUpdate = useCallback(
    (updatedSong: Song) => {
      patchLibrary(queryClient, (prev) =>
        prev.map((s) => (s.id === updatedSong.id ? updatedSong : s)),
      );
      void invalidateSongs(queryClient);
      if (selectedSong?.id === updatedSong.id) setSelectedSong(updatedSong);
    },
    [selectedSong, queryClient],
  );

  // Rename handler — PATCH title to server + update local state
  const handleRename = useCallback(
    async (song: Song, newTitle: string) => {
      try {
        const { song: updated } = await songApi.update(song.id, { title: newTitle });
        const normalized = { ...song, ...updated, title: newTitle };
        handleSongUpdate(normalized);
      } catch (err) {
        showToast(`Rename failed: ${errorMessage(err)}`, 'error');
      }
    },
    [handleSongUpdate, showToast],
  );

  // ── Player Logic ──
  // All playback state and logic lives in playbackStore.
  // App.tsx just wires WaveSurfer DOM callbacks to the store.
  // (No inline playSong/playNext/playPrevious/toggleMastered etc.)

  // ── Render ────────────────────────────────────────────────

  if (isLoading) {
    return (
      <div className="flex h-screen items-center justify-center bg-white dark:bg-suno text-zinc-600 dark:text-zinc-400">
        <div className="text-center">
          <div className="text-4xl mb-4">⚡</div>
          <div className="text-lg font-medium">{t('app.loading')}</div>
        </div>
      </div>
    );
  }

  if (isShutdown) {
    return (
      <div
        className={`fixed inset-0 ${Z.gate} flex flex-col items-center justify-center bg-white dark:bg-black text-zinc-900 dark:text-white`}
      >
        <div className="text-6xl mb-6">👋</div>
        <h1 className="text-2xl font-bold mb-2">{t('app.shutdown.title')}</h1>
        <p className="text-zinc-600 dark:text-zinc-400">{t('app.shutdown.message')}</p>
      </div>
    );
  }

  // Update recovery owns its health polling and waits for a matching receipt.
  // Never mount the ordinary liveness screens, which reload on health alone.
  if (updateAttempt) {
    return (
      <div className="fixed inset-0 bg-white dark:bg-black">
        <UpdateReconnectOverlay attempt={updateAttempt} />
      </div>
    );
  }
  if (isRestarting) {
    return <RestartingOverlay />;
  }
  if (isOffline) {
    return <ServerOfflineOverlay />;
  }
  return (
    <AppChrome
      {...{
        t, activeView, navigateTo, mobileNavOpen, setMobileNavOpen, mobilePlaylistOpen,
        setMobilePlaylistOpen, setConfirmDialog, setIsShutdown, setIsRestarting, theme,
        toggleTheme, showAssistant, setShowAssistant, handleSwipeLeft, handleSwipeRight,
        settings, handleToggleDisco, handleReuse, handleDelete, handleDownload,
        handleDeleteConfirm, handleDeleteCancel, pendingDeleteItem, deleteConfirmDismissed,
        setDeleteConfirmDismissed, showHotkeyHelp, closeHotkeyHelp, showPalette, closePalette,
        token, songs, setSelectedSong, confirmDialog, metadataEditSong, setMetadataEditSong,
        handleSongUpdate, activitySidebarWidth, setActivitySidebarWidth, assistantWidth,
        setAssistantWidth, showToast,
      }}
    >
      <AppViewContent {...{
        t, activeView, navigateTo, songs, currentSong, currentTrack, token, setSelectedSong,
        selectedSong, setShowRightSidebar, showRightSidebar, rightSidebarWidth, setRightSidebarWidth,
        createTab, setCreateTab, createParamsRef, enrichCreateParams, handleSongCreated,
        handleGenerate, handleDelete, handleBulkDelete, handleReuse, handleSendToCover,
        handleEditMetadata, handleDownload, handleRename, playSong, showToast, showDetails,
        isPlaying, settings, setSettings, updateAttempt, setUpdateAttempt, queryClient,
        coverSource, activeJobCount, createPanelWidth, setCreatePanelWidth, reuseData, streamingSongs,
      }} />
    </AppChrome>
  );
};

/** Root App — wraps content in DisguiseModeProvider */
const App: React.FC = () => (
  <DisguiseModeProvider>
    <AppContent />
    {/* Answers every confirmAction()/askText() request with the shared dialogs. */}
    <ConfirmHost />
    <PromptHost />
  </DisguiseModeProvider>
);

export default App;
