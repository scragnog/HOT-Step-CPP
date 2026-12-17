import { ChevronLeft } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { artworkSrc } from '@/utils/artworkSrc';
import { Z } from '@/constants/zLayers';
import { parseSongsColumn } from '@/utils/lyrics/songsColumn';
import { ArtistSidebar } from '@/components/lyric-studio/artists/ArtistSidebar';
import { AlbumHeader } from '@/components/lyric-studio/albums/AlbumHeader';
import { ContentTabs } from '@/components/lyric-studio/write/ContentTabs';
import { SourceLyricsTab } from '@/components/lyric-studio/write/SourceLyricsTab';
import { ProfilesTab } from '@/components/lyric-studio/artists/ProfilesTab';
import { WriteLyricsTab } from '@/components/lyric-studio/write/WriteLyricsTab';
import { WrittenSongsTab } from '@/components/lyric-studio/albums/WrittenSongsTab';
import { RecordingsTab } from '@/components/lyric-studio/albums/RecordingsTab';
import type { collectMm3SourceTracks } from '@/utils/lyrics/mm3CaptionSource';
import type { useLyricStudioState } from '../hooks/useLyricStudioState';
import type { useLyricStudioMutations } from '../hooks/useLyricStudioMutations';
import type { useLyricStudioActions } from '../hooks/useLyricStudioActions';

export function LyricAlbumDetailView({
  studio,
  mutations,
  actions,
  showToast,
  mm3SourceTracks,
}: {
  studio: ReturnType<typeof useLyricStudioState>;
  mutations: ReturnType<typeof useLyricStudioMutations>;
  actions: ReturnType<typeof useLyricStudioActions>;
  showToast: (message: string) => void;
  mm3SourceTracks: ReturnType<typeof collectMm3SourceTracks>;
}) {
  const { t } = useTranslation();
  const artist = studio.nav.selectedArtist;
  const album = studio.nav.selectedAlbum;
  if (!artist || !album) return null;
  const {
    artists,
    profiles,
    generations,
    adapterAlbumCounts,
    activeBackendName,
    adapterOnly,
    setAdapterOnly,
    handleSelectArtist,
    handleBackToAlbums,
    handleTabChange,
    pushUrl,
    setActiveTab,
    activeTab,
    songCount,
    isPlaying,
    currentPlaybackTrack,
    modelSelections,
    handleSelectionsChange,
    setPresetModalOpen,
    refreshAlbumData,
    setRenderAcross,
    setRecordingsFilter,
    recordingsFilter,
    setRecordingsRefreshKey,
    recordingsRefreshKey,
    setSongCount,
    setAddSongModalOpen,
  } = studio;
  const sourceLyricsCount = parseSongsColumn(album.songs).length;
  const instrumentalOnly =
    parseSongsColumn(album.songs).length > 0 &&
    parseSongsColumn(album.songs).every((song) => song.instrumental || !song.lyrics?.trim());
  return (
    <div className="h-full flex flex-col ls2-fade-in">
      {/* Narrow/portrait nav bar: back to albums + album name */}
      <div className="max-[1023px]:flex portrait-wide:flex hidden flex-shrink-0 items-center gap-2 px-3 py-2 border-b border-zinc-200 dark:border-white/5 bg-zinc-50/30 dark:bg-zinc-950/30">
        <button
          onClick={handleBackToAlbums}
          className="flex items-center gap-1 text-xs text-zinc-500 hover:text-white transition-colors flex-shrink-0"
        >
          <ChevronLeft className="w-3.5 h-3.5" />
          Albums
        </button>
        <span className="text-zinc-600 dark:text-zinc-600 text-xs flex-shrink-0">/</span>
        <span className="text-xs text-zinc-600 dark:text-zinc-400 truncate min-w-0">
          {album.album || 'Top Songs'}
        </span>
      </div>
      <div className="flex-1 flex min-h-0">
        {/* Left: artist sidebar + album header */}
        <div className="w-48 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden max-[1023px]:hidden portrait-wide:hidden">
          <ArtistSidebar
            artists={artists}
            selectedArtistId={artist.id}
            onSelectArtist={handleSelectArtist}
            onBack={studio.handleBackToArtists}
            adapterAlbumCounts={adapterAlbumCounts}
            adapterEngineName={activeBackendName}
            adapterOnly={adapterOnly}
            onAdapterOnlyChange={setAdapterOnly}
          />
        </div>
        <div className="w-64 flex-shrink-0 border-r border-zinc-200 dark:border-white/5 overflow-hidden relative max-[1023px]:hidden portrait-wide:hidden">
          <div className={`relative ${Z.local} h-full`}>
            <AlbumHeader
              artist={artist}
              album={album}
              onBack={handleBackToAlbums}
              onOpenPreset={() => setPresetModalOpen(true)}
              profileCount={profiles.length}
              generationCount={generations.length}
              songCount={songCount}
              modelSelections={modelSelections}
              onModelSelectionsChange={handleSelectionsChange}
            />
          </div>
        </div>

        {/* Middle: tabbed content */}
        <div className="flex-1 overflow-hidden relative min-w-0">
          {/* Cover art backdrop when playing */}
          {isPlaying && currentPlaybackTrack?.coverUrl && (
            <>
              <style>{`
                @keyframes ls-random-zoom { 0%, 100% { scale: 1.4; } 50% { scale: 1.6; } }
                @keyframes ls-random-rotate { 0%, 100% { rotate: -5deg; } 25% { rotate: 15deg; } 50% { rotate: 2deg; } 75% { rotate: -15deg; } }
                @keyframes ls-random-pan { 0%, 100% { translate: 0% 0%; } 20% { translate: -5% 4%; } 40% { translate: 6% -5%; } 60% { translate: -4% -6%; } 80% { translate: 5% 5%; } }
                .ls-dynamic-backdrop { animation: ls-random-zoom 47s ease-in-out infinite, ls-random-rotate 61s ease-in-out infinite, ls-random-pan 53s ease-in-out infinite; }
              `}</style>
              <div
                className="absolute inset-0 z-0 pointer-events-none transition-[background-image] duration-700 ls-dynamic-backdrop"
                style={{
                  backgroundImage: `url(${artworkSrc(currentPlaybackTrack!.coverUrl)})`,
                  backgroundSize: 'cover',
                  backgroundPosition: 'center',
                  filter: 'brightness(0.15) blur(2px) saturate(1.4)',
                }}
              />
            </>
          )}
          <div className={`relative ${Z.local} h-full`}>
            <ContentTabs
              activeTab={activeTab}
              onTabChange={handleTabChange}
              sourceLyricsCount={sourceLyricsCount}
              profilesCount={profiles.length}
              writtenSongsCount={generations.length}
              recordingsCount={songCount}
            >
              {activeTab === 'source-lyrics' && (
                <SourceLyricsTab
                  album={album}
                  onDeleteSong={mutations.handleDeleteSong}
                  onEditSong={mutations.handleEditSong}
                  onAddSong={() => setAddSongModalOpen(true)}
                />
              )}
              {activeTab === 'profiles' && (
                <ProfilesTab
                  lyricsSetId={album.id}
                  profiles={profiles}
                  instrumentalOnly={instrumentalOnly}
                  onRefresh={refreshAlbumData}
                  showToast={showToast}
                  profilingModel={modelSelections.profiling}
                />
              )}
              {activeTab === 'write-lyrics' &&
                (instrumentalOnly ? (
                  <p className="p-4 text-sm text-zinc-500">
                    {t(
                      'lyric.instrumentalWriteHint',
                      'Generate instrumental tracks from the sound profile in Written Songs. Freeform lyric writing is unavailable for this album.',
                    )}
                  </p>
                ) : (
                  <WriteLyricsTab
                    key={album.id}
                    lyricsSetId={album.id}
                    onRefresh={refreshAlbumData}
                    onViewLyrics={() => handleTabChange('written-songs')}
                  />
                ))}
              {activeTab === 'written-songs' && (
                <WrittenSongsTab
                  generations={generations}
                  profiles={profiles}
                  instrumentalOnly={instrumentalOnly}
                  lyricsSetId={album.id}
                  mm3SourceTracks={mm3SourceTracks}
                  onRefresh={refreshAlbumData}
                  onGenerateAudio={actions.handleGenerateAudio}
                  onSendToCreate={actions.handleSendToCreate}
                  onRenderAs={(gen) => setRenderAcross({ mode: 'as', gen })}
                  onRenderFrom={() => setRenderAcross({ mode: 'from' })}
                  onViewRecordings={(genId) => {
                    setRecordingsFilter(genId);
                    setActiveTab('recordings');
                    pushUrl(artist.id, album.id, 'recordings');
                  }}
                  showToast={showToast}
                  generationModel={modelSelections.generation}
                  refinementModel={modelSelections.refinement}
                />
              )}
              {activeTab === 'recordings' && (
                <RecordingsTab
                  generations={generations}
                  showToast={showToast}
                  filterGenerationId={recordingsFilter}
                  onClearFilter={() => setRecordingsFilter(null)}
                  onSongCountChange={setSongCount}
                  refreshKey={recordingsRefreshKey}
                  lyricsSetId={album.id}
                  artistName={artist?.name}
                  onDeleteComplete={() => setRecordingsRefreshKey((k) => k + 1)}
                />
              )}
            </ContentTabs>
          </div>
        </div>
      </div>
    </div>
  );
}
