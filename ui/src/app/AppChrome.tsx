import React from 'react';
import { useTranslation } from 'react-i18next';
import { PlayerDock } from './PlayerDock';
import { GlobalBanners } from './GlobalBanners';
import { GlobalDialogs, type ConfirmRequest } from './GlobalDialogs';
import { JobProgressWatcher } from './JobProgressWatcher';
import { Sidebar } from '@/components/sidebar/Sidebar';
import { ActivitySidebar } from '@/components/shared/ActivitySidebar';
import { DiscoPulseWrapper } from '@/components/shared/DiscoPulseWrapper';
import { MobilePlaylistOverlay } from '@/components/playlist/MobilePlaylistOverlay';
import { AssistantPanel } from '@/components/assistant/AssistantPanel';
import { ErrorBoundary } from '@/components/shared/feedback/ErrorBoundary';
import { startDragResize } from '@/utils/dragResize';
import { shutdownApi } from '@/services/api';
import { playFromList, songToTrack } from '@/stores/playbackStore';
import { ACTIVITY_SOURCE, DISCO } from './appChrome';
import type { Song } from '@/types';
import type { ToastType } from '@/components/shared/feedback/Toast';
import type { PlaylistItem } from '@/stores/playlistStore';
import type { useViewRouting } from './useViewRouting';
import type { useTheme } from '@/hooks/useTheme';
import type { useAppRuntime } from './useAppRuntime';
import type { useAuth } from '@/context/AuthContext';

type AppRuntime = ReturnType<typeof useAppRuntime>;
type ViewRouting = ReturnType<typeof useViewRouting>;

export type AppChromeProps = {
  t: ReturnType<typeof useTranslation>['t'];
  activeView: ViewRouting['activeView'];
  navigateTo: ViewRouting['navigateTo'];
  mobileNavOpen: boolean;
  setMobileNavOpen: React.Dispatch<React.SetStateAction<boolean>>;
  mobilePlaylistOpen: boolean;
  setMobilePlaylistOpen: React.Dispatch<React.SetStateAction<boolean>>;
  setConfirmDialog: React.Dispatch<React.SetStateAction<ConfirmRequest | null>>;
  setIsShutdown: React.Dispatch<React.SetStateAction<boolean>>;
  setIsRestarting: (value: boolean) => void;
  theme: ReturnType<typeof useTheme>['theme'];
  toggleTheme: () => void;
  showAssistant: boolean;
  setShowAssistant: React.Dispatch<React.SetStateAction<boolean>>;
  handleSwipeLeft: (item: PlaylistItem) => void;
  handleSwipeRight: (item: PlaylistItem) => void;
  settings: AppRuntime['settings'];
  handleToggleDisco: () => void;
  handleReuse: (song: Song) => void;
  handleDelete: (song: Song) => void;
  handleDownload: (song: Song) => void;
  handleDeleteConfirm: () => void;
  handleDeleteCancel: () => void;
  pendingDeleteItem: PlaylistItem | null;
  deleteConfirmDismissed: boolean;
  setDeleteConfirmDismissed: React.Dispatch<React.SetStateAction<boolean>>;
  showHotkeyHelp: boolean;
  closeHotkeyHelp: () => void;
  showPalette: boolean;
  closePalette: () => void;
  token: ReturnType<typeof useAuth>['token'];
  songs: Song[];
  setSelectedSong: React.Dispatch<React.SetStateAction<Song | null>>;
  confirmDialog: ConfirmRequest | null;
  metadataEditSong: Song | null;
  setMetadataEditSong: React.Dispatch<React.SetStateAction<Song | null>>;
  handleSongUpdate: (song: Song) => void;
  activitySidebarWidth: number;
  setActivitySidebarWidth: React.Dispatch<React.SetStateAction<number>>;
  assistantWidth: number;
  setAssistantWidth: React.Dispatch<React.SetStateAction<number>>;
  showToast: (message: string, type?: ToastType) => void;
  children: React.ReactNode;
};

export function AppChrome(props: AppChromeProps): React.ReactElement {
  const {
    activeView, navigateTo, mobileNavOpen, setMobileNavOpen, mobilePlaylistOpen,
    setMobilePlaylistOpen, setConfirmDialog, setIsShutdown, setIsRestarting, theme,
    toggleTheme, showAssistant, setShowAssistant, handleSwipeLeft, handleSwipeRight,
    settings, handleToggleDisco, handleReuse, handleDelete, handleDownload,
    handleDeleteConfirm, handleDeleteCancel, pendingDeleteItem, deleteConfirmDismissed,
    setDeleteConfirmDismissed, showHotkeyHelp, closeHotkeyHelp, showPalette, closePalette,
    token, songs, setSelectedSong, confirmDialog, metadataEditSong, setMetadataEditSong,
    handleSongUpdate, activitySidebarWidth, setActivitySidebarWidth, assistantWidth,
    setAssistantWidth, showToast, children,
  } = props;
  const { t } = useTranslation();
  return (
        <div className="flex flex-col h-[100dvh] bg-white dark:bg-suno text-zinc-900 dark:text-white font-sans antialiased selection:bg-pink-500/30 transition-all duration-300">
      {/* Global Parameter Bar — full width, above everything.
          The mobile compact row (hamburger + Settings) lives inside
          GlobalParamBar so both desktop and mobile bars share the same
          backdrop and z-level. */}
      <JobProgressWatcher />
      {/* Banner row: app/GlobalBanners owns the bar and the
          three one-shot banners, which render nothing when they have nothing
          to say. */}
      <GlobalBanners
        onOpenMobileNav={() => {
          setMobileNavOpen(true);
          setMobilePlaylistOpen(false);
        }}
        onOpenMobilePlaylist={() => {
          setMobilePlaylistOpen(true);
          setMobileNavOpen(false);
        }}
      />

      <div className="flex-1 min-h-0 flex overflow-clip">
        <DiscoPulseWrapper hue={DISCO.sidebar}>
          <Sidebar
            activeView={activeView}
            onViewChange={navigateTo}
            mobileOpen={mobileNavOpen}
            onMobileClose={() => setMobileNavOpen(false)}
            onQuit={() => {
              setConfirmDialog({
                title: t('app.quitDialog.title'),
                message: t('app.quitDialog.message'),
                confirmLabel: t('app.quitDialog.confirm'),
                danger: true,
                onConfirm: async () => {
                  setConfirmDialog(null);
                  try {
                    await shutdownApi.quit();
                  } catch {
                    /* shutting down */
                  }
                  setIsShutdown(true);
                },
              });
            }}
            onRestart={() => {
              setConfirmDialog({
                title: t('app.restartDialog.title'),
                message: t('app.restartDialog.message'),
                confirmLabel: t('app.restartDialog.confirm'),
                danger: false,
                onConfirm: async () => {
                  setConfirmDialog(null);
                  setIsRestarting(true);
                  try {
                    await shutdownApi.restart();
                  } catch {
                    /* restarting */
                  }
                },
              });
            }}
            theme={theme}
            onToggleTheme={toggleTheme}
            showAssistant={showAssistant}
            onToggleAssistant={() => setShowAssistant((prev) => !prev)}
          />
        </DiscoPulseWrapper>

        <MobilePlaylistOverlay
          isOpen={mobilePlaylistOpen}
          onClose={() => setMobilePlaylistOpen(false)}
          onSwipeLeft={handleSwipeLeft}
          onSwipeRight={handleSwipeRight}
        />

        {/* Left stack — everything the activity column does NOT cover. The
            player lives in here rather than spanning the window, so the
            column runs the full height and the transport stops at its edge. */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-clip">
          <main className="flex-1 min-w-0 min-h-0 flex min-[1024px]:overflow-clip max-[1023px]:overflow-y-auto portrait-wide:overflow-y-auto relative">
            <ErrorBoundary resetKey={activeView}>{children}</ErrorBoundary>
          </main>

          {/* ── Bottom Player Area: Markers → Waveform → Transport ── */}
          <PlayerDock
            hue={DISCO.player}
            discoKickExtract={settings.discoKickExtract}
            onToggleDisco={handleToggleDisco}
            onReuse={handleReuse}
            onDelete={handleDelete}
            onDownload={handleDownload}
          />
        </div>

        {/* Activity column — Playlist/Recent + Queue + Terminal. One instance for
            every view, so the queue and the engine log are never more than a
            glance away regardless of which studio is open. */}
        <div
          className="flex-shrink-0 w-1.5 h-full cursor-col-resize group z-20 flex items-center hover:bg-pink-500/20 active:bg-pink-500/30 transition-colors max-[1023px]:hidden portrait-wide:hidden"
          onMouseDown={(e) =>
            startDragResize(e, 'x', activitySidebarWidth, setActivitySidebarWidth, 240, 900, -1)
          }
        >
          <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-pink-400 transition-colors" />
        </div>
        <DiscoPulseWrapper
          hue={DISCO.activity}
          className="h-full flex-shrink-0 border-l border-zinc-200 dark:border-white/5 overflow-hidden max-xl:max-w-[30vw] max-[1023px]:hidden portrait-wide:hidden"
          style={{ width: activitySidebarWidth }}
        >
          <ActivitySidebar
            source={ACTIVITY_SOURCE[activeView]}
            showToast={showToast}
            compact={activitySidebarWidth < 380}
            showTerminal
            onPlaylistSwipeLeft={handleSwipeLeft}
            onPlaylistSwipeRight={handleSwipeRight}
          />
        </DiscoPulseWrapper>

        {/* Assistant Panel — right of the activity column, resizable */}
        {showAssistant && (
          <>
            <div
              className="flex-shrink-0 w-1.5 h-full cursor-col-resize group z-20 flex items-center hover:bg-violet-500/20 active:bg-violet-500/30 transition-colors"
              onMouseDown={(e) =>
                startDragResize(e, 'x', assistantWidth, setAssistantWidth, 320, 700, -1)
              }
            >
              <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-violet-400 transition-colors" />
            </div>
            <DiscoPulseWrapper
              hue={DISCO.assistant}
              className="flex-shrink-0 h-full border-l border-zinc-200 dark:border-white/5 max-xl:max-w-[26vw]"
              style={{ width: assistantWidth }}
            >
              <AssistantPanel onClose={() => setShowAssistant(false)} activeView={activeView} />
            </DiscoPulseWrapper>
          </>
        )}
      </div>

      {/* Modal stack: app/GlobalDialogs owns every dialog
          the shell drives, plus the three window-event modals. */}
      <GlobalDialogs
        token={token}
        songs={songs}
        showHotkeyHelp={showHotkeyHelp}
        onCloseHotkeyHelp={closeHotkeyHelp}
        showPalette={showPalette}
        onClosePalette={closePalette}
        onNavigate={navigateTo}
        onPlaySong={(song) => playFromList(songToTrack(song), songs.map(songToTrack), 'library')}
        onSelectSong={setSelectedSong}
        confirm={confirmDialog}
        onDismissConfirm={() => setConfirmDialog(null)}
        pendingDeleteItem={pendingDeleteItem}
        onDeleteConfirm={handleDeleteConfirm}
        onDeleteCancel={handleDeleteCancel}
        deleteConfirmDismissed={deleteConfirmDismissed}
        onDeleteDismissedChange={setDeleteConfirmDismissed}
        metadataEditSong={metadataEditSong}
        onCloseMetadata={() => setMetadataEditSong(null)}
        onSongSaved={(s) => {
          handleSongUpdate(s);
          setMetadataEditSong(null);
        }}
      />
    </div>
  );
}
