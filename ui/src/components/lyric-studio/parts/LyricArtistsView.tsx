import { useTranslation } from 'react-i18next';
import { ArtistGrid } from '@/components/lyric-studio/artists/ArtistGrid';
import { ArtistSidebar } from '@/components/lyric-studio/artists/ArtistSidebar';
import { ArtistPageSidebar } from '@/components/lyric-studio/artists/ArtistPageSidebar';
import type { useLyricStudioState } from '../hooks/useLyricStudioState';
import type { useLyricStudioMutations } from '../hooks/useLyricStudioMutations';

export function LyricArtistsView({
  studio,
  mutations,
}: {
  studio: ReturnType<typeof useLyricStudioState>;
  mutations: ReturnType<typeof useLyricStudioMutations>;
}) {
  const { t } = useTranslation();
  const {
    artists,
    artistsLoading,
    adapterAlbumCounts,
    activeBackendName,
    adapterOnly,
    setAdapterOnly,
    handleSelectArtist,
    handleBackToArtists,
    openQueuePanel,
    setPromptEditorOpen,
    modelSelections,
    handleSelectionsChange,
    openFetchNew,
    setAddArtistModalOpen,
  } = studio;
  return (
    <div className="h-full flex ls2-fade-in">
      <div className="w-48 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden max-[1023px]:hidden portrait-wide:hidden">
        <ArtistSidebar
          artists={artists}
          selectedArtistId={-1}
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
          <span className="text-sm font-medium text-zinc-600 dark:text-zinc-400">
            {t('lyric.allArtists')}
          </span>
          {artists.length > 0 && (
            <span className="ml-2 min-w-[20px] h-5 px-1.5 rounded-full text-[11px] font-bold flex items-center justify-center bg-white/10 text-zinc-600 dark:text-zinc-400">
              {artists.length}
            </span>
          )}
          {/* Narrow/portrait: queue + prompt editor buttons since sidebar is hidden */}
          <div className="max-[1023px]:flex portrait-wide:flex hidden items-center gap-2 ml-auto">
            <button
              onClick={openQueuePanel}
              className="text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-zinc-400 hover:text-white transition-colors"
            >
              {t('lyric.queueButton')}
            </button>
            <button
              onClick={() => setPromptEditorOpen(true)}
              className="text-xs px-3 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 text-zinc-400 hover:text-white transition-colors"
            >
              Prompts
            </button>
          </div>
        </div>
        <div className="flex-1 flex min-h-0">
          <div className="w-64 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden max-[1023px]:hidden portrait-wide:hidden">
            <ArtistPageSidebar
              onOpenQueue={openQueuePanel}
              onOpenPromptEditor={() => setPromptEditorOpen(true)}
              modelSelections={modelSelections}
              onModelSelectionsChange={handleSelectionsChange}
            />
          </div>
          <div className="flex-1 overflow-y-auto">
            <ArtistGrid
              artists={artists}
              loading={artistsLoading}
              onSelectArtist={handleSelectArtist}
              onAddNew={openFetchNew}
              onAddManual={() => setAddArtistModalOpen(true)}
              onDelete={mutations.handleDeleteArtist}
              onRefreshImage={mutations.handleRefreshImage}
              onSetImage={mutations.handleSetImage}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
