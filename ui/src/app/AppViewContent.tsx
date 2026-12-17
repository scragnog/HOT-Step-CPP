import React, { Suspense, useMemo } from 'react';
import { exportSongsZip } from '@/services/shellTransport';
import { getSongSource } from '@/utils/songs/source';
import { startDragResize } from '@/utils/dragResize';
import { DiscoPulseWrapper } from '@/components/shared/DiscoPulseWrapper';
import { UpdateRestartContext } from '@/components/settings/updateRestartContext';
import { StudioFrame } from './StudioFrame';
import { STUDIOS } from './studios';
import { CreateBuildTab, KitGallery, StudioLoading } from './views';
import { SettingsPanel } from '@/components/settings/SettingsPanel';
import { CreatePanel } from '@/components/create/CreatePanel';
import { songParams } from '@/utils/songs/params';
import { SongList } from '@/components/library/SongList';
import { CreateTabs } from '@/components/create/CreateTabs';
import { InstaGenPanel } from '@/components/insta-gen/InstaGenPanel';
import { SongDetailsSlideOver } from '@/components/details/SongDetailsSlideOver';
import { RightSidebar } from '@/components/details/RightSidebar';
import { clearFinishedFromAudioQueue, enqueueSimpleGen } from '@/stores/audioGenQueueStore';
import { invalidateSongs, patchLibrary } from '@/queries/shell-queue/songs';
import { addToPlaylist } from '@/stores/playlistStore';
import { saveBlob } from '@/utils/storage/saveFile';
import { setPendingCompareSongs } from '@/services/compareApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { DISCO } from './appChrome';
import type { Song, GenerationParams } from '@/types';
import type { CreateIntent } from '../../../server/src/contracts/resolution';
import type { useViewRouting } from './useViewRouting';
import type { useAppRuntime } from './useAppRuntime';
import type { useAuth } from '@/context/AuthContext';
import type { useQueryClient } from '@tanstack/react-query';
import type { useTranslation } from 'react-i18next';
import type { ToastType } from '@/components/shared/feedback/Toast';

type AppRuntime = ReturnType<typeof useAppRuntime>;
type RestartCtx = NonNullable<React.ContextType<typeof UpdateRestartContext>>;

export type AppViewContentProps = {
  t: ReturnType<typeof useTranslation>['t'];
  activeView: ReturnType<typeof useViewRouting>['activeView'];
  navigateTo: ReturnType<typeof useViewRouting>['navigateTo'];
  songs: Song[];
  currentSong: Song | null;
  currentTrack: { id?: string } | null;
  token: ReturnType<typeof useAuth>['token'];
  setSelectedSong: React.Dispatch<React.SetStateAction<Song | null>>;
  selectedSong: Song | null;
  setShowRightSidebar: React.Dispatch<React.SetStateAction<boolean>>;
  showRightSidebar: boolean;
  rightSidebarWidth: number;
  setRightSidebarWidth: React.Dispatch<React.SetStateAction<number>>;
  createTab: 'oneshot' | 'build';
  setCreateTab: React.Dispatch<React.SetStateAction<'oneshot' | 'build'>>;
  createParamsRef: React.MutableRefObject<(() => Partial<GenerationParams>) | null>;
  enrichCreateParams: AppRuntime['enrichCreateParams'];
  handleSongCreated: AppRuntime['handleSongCreated'];
  handleGenerate: (contentParams: Partial<GenerationParams>, contentIntent?: CreateIntent) => void;
  handleDelete: (song: Song) => void;
  handleBulkDelete: (ids: string[]) => void;
  handleReuse: (song: Song, scoreOnly?: boolean) => void;
  handleSendToCover: (song: Song) => void;
  handleEditMetadata: (song: Song) => void;
  handleDownload: (song: Song) => void;
  handleRename: (song: Song, newTitle: string) => Promise<void>;
  playSong: (song: Song) => void;
  showToast: (message: string, type?: ToastType) => void;
  showDetails: (song: Song) => void;
  isPlaying: boolean;
  settings: AppRuntime['settings'];
  setSettings: AppRuntime['setSettings'];
  updateAttempt: RestartCtx['attempt'];
  setUpdateAttempt: RestartCtx['setAttempt'];
  queryClient: ReturnType<typeof useQueryClient>;
  coverSource: { song: Song; timestamp: number } | null;
  activeJobCount: number;
  createPanelWidth: number;
  setCreatePanelWidth: React.Dispatch<React.SetStateAction<number>>;
  reuseData: { song: Song; timestamp: number; scoreOnly?: boolean } | null;
  streamingSongs: AppRuntime['streamingSongs'];
};

export function AppViewContent(props: AppViewContentProps): React.ReactElement {
  const {
    t, activeView, navigateTo, songs, currentSong, currentTrack, token, setSelectedSong,
    selectedSong, setShowRightSidebar, showRightSidebar, rightSidebarWidth, setRightSidebarWidth,
    createTab, setCreateTab, createParamsRef, enrichCreateParams, handleSongCreated,
    handleGenerate, handleDelete, handleBulkDelete, handleReuse, handleSendToCover,
    handleEditMetadata, handleDownload, handleRename, playSong, showToast, showDetails,
    isPlaying, settings, setSettings, updateAttempt, setUpdateAttempt, queryClient,
    coverSource, activeJobCount, createPanelWidth, setCreatePanelWidth, reuseData, streamingSongs,
  } = props;

  const savedBuildSessions = useMemo(
    () =>
      new Set(
        songs.flatMap((s) => {
          const build = songParams(s).yue2Build;
          const id = build && typeof build === 'object' ? build.session : undefined;
          return typeof id === 'string' ? [id] : [];
        }),
      ),
    [songs],
  );
  const renderSongDetails = (hideNarrow: boolean) => (
    <SongDetailsSlideOver
      open={showRightSidebar && !!selectedSong}
      width={rightSidebarWidth}
      onResize={setRightSidebarWidth}
      hideNarrow={hideNarrow}
    >
      {selectedSong && (
        <DiscoPulseWrapper
          hue={DISCO.rightSidebar}
          className="h-full bg-zinc-50 dark:bg-suno z-10 border-l border-zinc-200 dark:border-white/5"
        >
          <RightSidebar
            song={selectedSong}
            onClose={() => setShowRightSidebar(false)}
            onReuse={handleReuse}
            onSendToCover={handleSendToCover}
            onEditMetadata={handleEditMetadata}
            onDelete={handleDelete}
            onPlay={playSong}
            isPlaying={isPlaying && currentTrack?.id === selectedSong?.id}
            onDownload={handleDownload}
            onRename={handleRename}
          />
        </DiscoPulseWrapper>
      )}
    </SongDetailsSlideOver>
  );

  const renderContent = () => {
    if (activeView === 'kit')
      return (
        <Suspense fallback={null}>
          <KitGallery />
        </Suspense>
      );
    if (activeView === 'settings') {
      return (
        <DiscoPulseWrapper hue={DISCO.activity} className="flex-1 overflow-y-auto">
          <UpdateRestartContext.Provider
            value={{ attempt: updateAttempt, setAttempt: setUpdateAttempt }}
          >
            <SettingsPanel
              settings={settings}
              onSettingsChange={setSettings}
              onNukeComplete={() => {
                patchLibrary(queryClient, () => []);
                void invalidateSongs(queryClient);
                setSelectedSong(null);
                // The queue is a persisted singleton store outside the song
                // cache, so it survives the nuke unless explicitly cleared.
                clearFinishedFromAudioQueue();
              }}
            />
          </UpdateRestartContext.Provider>
        </DiscoPulseWrapper>
      );
    }

    const studio = STUDIOS[activeView];
    if (studio) {
      return (
        <StudioFrame hue={studio.hue} className={studio.className}>
          {studio.frame({ coverSource, onGenerate: handleGenerate, activeJobCount })}
        </StudioFrame>
      );
    }

    if (activeView === 'insta-gen') {
      return (
        <div className="flex flex-1 overflow-hidden">
          {/* Insta-Gen Panel — resizable */}
          <DiscoPulseWrapper
            hue={DISCO.createPanel}
            className="flex-shrink-0 h-full border-r border-zinc-200 dark:border-white/5"
            style={{ width: createPanelWidth }}
          >
            <InstaGenPanel
              onSongCreated={handleSongCreated}
              activeJobCount={activeJobCount}
              onNavigate={navigateTo}
            />
          </DiscoPulseWrapper>

          {/* Left resize handle */}
          <div
            className="flex-shrink-0 w-1.5 h-full cursor-col-resize group z-20 flex items-center hover:bg-pink-500/20 active:bg-pink-500/30 transition-colors"
            onMouseDown={(e) =>
              startDragResize(e, 'x', createPanelWidth, setCreatePanelWidth, 360, 700)
            }
          >
            <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-pink-400 transition-colors" />
          </div>

          {/* Song List — "Generations" (filtered to insta-gen only) */}
          <DiscoPulseWrapper hue={DISCO.songGrid} className="flex-1 min-w-0 overflow-y-auto">
            <SongList
              songs={songs.filter((s) => getSongSource(s) === 'insta-gen')}
              currentSongId={currentSong?.id}
              onPlay={playSong}
              onDelete={handleDelete}
              onBulkDelete={handleBulkDelete}
              onSelect={setSelectedSong}
              onShowDetails={showDetails}
              onReuse={handleReuse}
              onSendToCover={handleSendToCover}
              onEditMetadata={handleEditMetadata}
              onDownload={handleDownload}
              onRename={handleRename}
              showFilters={false}
              viewMode="grid"
              title={t('app.generations')}
              onAddToPlaylist={(song) => {
                addToPlaylist({
                  id: song.id,
                  title: song.title || 'Untitled',
                  audioUrl: song.audioUrl || song.audio_url || '',
                  masteredAudioUrl: song.masteredAudioUrl || song.mastered_audio_url || '',
                  noAdapterAudioUrl: song.noAdapterAudioUrl || song.noadapter_audio_url || '',
                  artistName: song.artistName || '',
                  coverUrl: song.coverUrl || song.cover_url || '',
                  duration: typeof song.duration === 'number' ? song.duration : undefined,
                  style: song.style || '',
                });
                showToast(t('app.addedToPlaylist'), 'success');
              }}
            />
          </DiscoPulseWrapper>

          {/* Right Sidebar — Song detail (same as Create) */}
          {renderSongDetails(false)}
        </div>
      );
    }

    if (activeView === 'library') {
      return (
        <div className="flex flex-1 overflow-hidden">
          <DiscoPulseWrapper hue={DISCO.songGrid} className="flex-1 min-w-0 overflow-y-auto">
            <SongList
              songs={songs}
              currentSongId={currentSong?.id}
              onPlay={playSong}
              onDelete={handleDelete}
              onBulkDelete={handleBulkDelete}
              onCompare={(ids) => {
                setPendingCompareSongs(ids);
                navigateTo('compare-studio');
              }}
              onExportZip={async (ids) => {
                try {
                  const res = await exportSongsZip(ids, token);
                  if (!res.ok)
                    throw new Error(
                      (await res.json().catch(() => null))?.error || `HTTP ${res.status}`,
                    );
                  const blob = await res.blob();
                  const name =
                    /filename="([^"]+)"/.exec(res.headers.get('Content-Disposition') || '')?.[1] ||
                    'hotstep-library.zip';
                  saveBlob(blob, name);
                } catch (e) {
                  showToast(
                    t('library.exportZipFailed', 'Zip export failed: {{error}}', {
                      error: errorMessage(e),
                    }),
                    'error',
                  );
                }
              }}
              onSelect={setSelectedSong}
              onShowDetails={showDetails}
              onReuse={handleReuse}
              onSendToCover={handleSendToCover}
              onEditMetadata={handleEditMetadata}
              onDownload={handleDownload}
              onRename={handleRename}
              showImport
              onAddToPlaylist={(song) => {
                addToPlaylist({
                  id: song.id,
                  title: song.title || 'Untitled',
                  audioUrl: song.audioUrl || song.audio_url || '',
                  masteredAudioUrl: song.masteredAudioUrl || song.mastered_audio_url || '',
                  noAdapterAudioUrl: song.noAdapterAudioUrl || song.noadapter_audio_url || '',
                  artistName: song.artistName || '',
                  coverUrl: song.coverUrl || song.cover_url || '',
                  duration: typeof song.duration === 'number' ? song.duration : undefined,
                  style: song.style || '',
                });
                showToast(t('app.addedToPlaylist'), 'success');
              }}
            />
          </DiscoPulseWrapper>

          {/* Right Sidebar — Song detail */}
          {renderSongDetails(false)}
        </div>
      );
    }

    // Default: create view, a studio with two tabs: One-shot (the page below) and Build by section.
    // The one-shot page stays mounted under the Build tab, since it holds the form the build starts from.
    // Layout: side-by-side on wide landscape, stacked vertically on narrow (<1024px)
    // and on portrait screens >= 1024px (e.g. 1080x1920 at 100%).
    return (
      <div className="flex flex-1 min-w-0 min-h-0 flex-col">
        <CreateTabs tab={createTab} onTab={setCreateTab} />
        {createTab === 'build' && (
          <Suspense fallback={<StudioLoading />}>
            <CreateBuildTab
              token={token}
              getParams={() => {
                const content = createParamsRef.current?.();
                return content ? (enrichCreateParams(content) as Record<string, unknown>) : null;
              }}
              onSave={(params) => {
                if (!token) return;
                const body = enrichCreateParams(params as Partial<GenerationParams>);
                // An intent like the one-shot's; false keeps the build session's own YuE2 dials.
                void enqueueSimpleGen(
                  body,
                  token,
                  handleSongCreated,
                  { kind: 'create', params: body },
                  false,
                );
              }}
              savedSessions={savedBuildSessions}
              onOneShot={() => setCreateTab('oneshot')}
            />
          </Suspense>
        )}
        <div
          className={`flex flex-1 min-w-0 min-h-0
        min-[1024px]:flex-row max-[1023px]:flex-col
        min-[1024px]:overflow-clip max-[1023px]:overflow-visible
        portrait-wide:flex-col
        portrait-wide:overflow-visible ${createTab === 'build' ? 'hidden' : ''}`}
        >
          {/* Create Panel — resizable on wide landscape, full-width on narrow/portrait.
            Tailwind's ! prefix generates !important which overrides inline style. */}
          <DiscoPulseWrapper
            hue={DISCO.createPanel}
            className="flex-shrink-0 min-w-0 border-zinc-200 dark:border-white/5
            min-[1024px]:h-full min-[1024px]:border-r min-[1024px]:max-xl:max-w-[32vw]
            max-[1023px]:!w-full max-[1023px]:border-b max-[1023px]:h-auto max-[1023px]:border-r-0
            portrait-wide:!w-full portrait-wide:border-b portrait-wide:border-r-0 portrait-wide:h-auto portrait-wide:max-w-none"
            style={{ width: createPanelWidth }}
          >
            <CreatePanel
              onGenerate={handleGenerate}
              activeJobCount={activeJobCount}
              reuseData={reuseData}
              paramsRef={createParamsRef}
            />
          </DiscoPulseWrapper>

          {/* Left resize handle — hidden on narrow and portrait */}
          <div
            className="flex-shrink-0 w-1.5 cursor-col-resize group z-20 flex items-center hover:bg-pink-500/20 active:bg-pink-500/30 transition-colors
            min-[1024px]:h-full max-[1023px]:hidden
            portrait-wide:hidden"
            onMouseDown={(e) =>
              startDragResize(e, 'x', createPanelWidth, setCreatePanelWidth, 360, 700)
            }
          >
            <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-pink-400 transition-colors" />
          </div>

          {/* Song List + Queue (filtered to create/custom-gen only) */}
          <DiscoPulseWrapper hue={DISCO.songGrid} className="flex-1 min-w-0 overflow-y-auto">
            <SongList
              songs={[
                // The live render first: it is the newest thing here, and it is
                // playable before its file exists. Dropped automatically once the
                // real row arrives, because the queue item stops being 'generating'.
                ...streamingSongs,
                ...songs.filter((s) => getSongSource(s) === 'create'),
              ]}
              currentSongId={currentSong?.id}
              onPlay={playSong}
              onDelete={handleDelete}
              onBulkDelete={handleBulkDelete}
              onSelect={setSelectedSong}
              onShowDetails={showDetails}
              onReuse={handleReuse}
              onSendToCover={handleSendToCover}
              onEditMetadata={handleEditMetadata}
              onDownload={handleDownload}
              onRename={handleRename}
              showFilters={false}
              viewMode="grid"
              title={t('app.generations')}
              onAddToPlaylist={(song) => {
                addToPlaylist({
                  id: song.id,
                  title: song.title || 'Untitled',
                  audioUrl: song.audioUrl || song.audio_url || '',
                  masteredAudioUrl: song.masteredAudioUrl || song.mastered_audio_url || '',
                  noAdapterAudioUrl: song.noAdapterAudioUrl || song.noadapter_audio_url || '',
                  artistName: song.artistName || '',
                  coverUrl: song.coverUrl || song.cover_url || '',
                  duration: typeof song.duration === 'number' ? song.duration : undefined,
                  style: song.style || '',
                });
                showToast(t('app.addedToPlaylist'), 'success');
              }}
            />
          </DiscoPulseWrapper>

          {/* Right Sidebar — resizable; hidden on narrow / portrait stacked layout */}
          {renderSongDetails(true)}
        </div>
      </div>
    );
  };

  return <>{renderContent()}</>;
}
