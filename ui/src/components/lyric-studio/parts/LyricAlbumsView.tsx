import { ChevronLeft } from 'lucide-react';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { ArtistSidebar } from '@/components/lyric-studio/artists/ArtistSidebar';
import { ArtistPageSidebar } from '@/components/lyric-studio/artists/ArtistPageSidebar';
import { AlbumGrid } from '@/components/lyric-studio/albums/AlbumGrid';
import type { useLyricStudioState } from '../hooks/useLyricStudioState';
import type { useLyricStudioMutations } from '../hooks/useLyricStudioMutations';

export function LyricAlbumsView({
  studio,
  mutations,
}: {
  studio: ReturnType<typeof useLyricStudioState>;
  mutations: ReturnType<typeof useLyricStudioMutations>;
}) {
  const { disguiseArtist } = useDisguiseMode();
  const artist = studio.nav.selectedArtist;
  if (!artist) return null;
  const {
    artists,
    shownAlbums,
    albumsLoading,
    adapterAlbumCounts,
    activeBackendName,
    adapterOnly,
    setAdapterOnly,
    handleSelectArtist,
    handleBackToArtists,
    handleSelectAlbum,
    openFetchForArtist,
    openQueuePanel,
    setPromptEditorOpen,
    modelSelections,
    handleSelectionsChange,
    setAddAlbumModalOpen,
    setCuratedModalOpen,
  } = studio;
  return (
    <div className="h-full flex ls2-fade-in">
      <div className="w-48 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden max-[1023px]:hidden portrait-wide:hidden">
        <ArtistSidebar
          artists={artists}
          selectedArtistId={artist.id}
          onSelectArtist={handleSelectArtist}
          onBack={handleBackToArtists}
          adapterAlbumCounts={adapterAlbumCounts}
          adapterEngineName={activeBackendName}
          adapterOnly={adapterOnly}
          onAdapterOnlyChange={setAdapterOnly}
        />
      </div>
      <div className="flex-1 flex flex-col overflow-hidden min-w-0">
        {/* Header bar — spans above ArtistPageSidebar + Grid, matches ContentTabs height */}
        <div className="flex-shrink-0 flex items-center px-5 py-3 border-b border-zinc-200 dark:border-white/5 bg-zinc-50/30 dark:bg-zinc-950/30">
          {/* Narrow/portrait: back button to artists */}
          <button
            onClick={handleBackToArtists}
            className="max-[1023px]:flex portrait-wide:flex hidden items-center gap-1 mr-3 text-xs text-zinc-500 hover:text-white transition-colors flex-shrink-0"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            All Artists
          </button>
          <span className="text-sm font-medium text-zinc-600 dark:text-zinc-400 truncate min-w-0">
            {disguiseArtist(artist.name)}
          </span>
          {shownAlbums.length > 0 && (
            <span className="ml-2 min-w-[20px] h-5 px-1.5 rounded-full text-[11px] font-bold flex items-center justify-center bg-white/10 text-zinc-600 dark:text-zinc-400 flex-shrink-0">
              {shownAlbums.length}
            </span>
          )}
        </div>
        <div className="flex-1 flex min-h-0">
          <div className="w-64 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden max-[1023px]:hidden portrait-wide:hidden">
            <ArtistPageSidebar
              artist={artist}
              albumCount={shownAlbums.length}
              onOpenQueue={openQueuePanel}
              onOpenPromptEditor={() => setPromptEditorOpen(true)}
              modelSelections={modelSelections}
              onModelSelectionsChange={handleSelectionsChange}
            />
          </div>
          <div className="flex-1 overflow-y-auto">
            <AlbumGrid
              albums={shownAlbums}
              loading={albumsLoading}
              artistName={artist.name}
              onSelectAlbum={handleSelectAlbum}
              onAddAlbum={openFetchForArtist}
              onAddManual={() => setAddAlbumModalOpen(true)}
              onDeleteAlbum={mutations.handleDeleteAlbum}
              onRefreshImage={mutations.handleRefreshAlbumImage}
              onSetImage={mutations.handleSetAlbumImage}
              onCuratedProfile={() => setCuratedModalOpen(true)}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
