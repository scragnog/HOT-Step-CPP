import { readSnapshot } from '@/queries/cover-lyrics/reads';
import type { LyricsSet, Profile } from '@/services/lireekApi';
import { FetchLyricsModal } from '@/components/lyric-studio/artists/FetchLyricsModal';
import { AddArtistModal } from '@/components/lyric-studio/artists/AddArtistModal';
import { AddAlbumModal } from '@/components/lyric-studio/albums/AddAlbumModal';
import { AddSongModal } from '@/components/lyric-studio/albums/AddSongModal';
import { CuratedProfileModal } from '@/components/lyric-studio/artists/CuratedProfileModal';
import { PresetSettingsModal } from '@/components/lyric-studio/write/PresetSettingsModal';
import { RenderAcrossModal } from '@/components/lyric-studio/queue/RenderAcrossModal';
import { QueuePanel } from '@/components/lyric-studio/queue/QueuePanel';
import { PromptEditor } from '@/components/lyric-studio/write/PromptEditor';
import type { useLyricStudioState } from '../hooks/useLyricStudioState';
import type { useLyricStudioMutations } from '../hooks/useLyricStudioMutations';
import type { useLyricStudioActions } from '../hooks/useLyricStudioActions';

export function LyricStudioModals({
  studio,
  mutations,
  actions,
  showToast,
}: {
  studio: ReturnType<typeof useLyricStudioState>;
  mutations: ReturnType<typeof useLyricStudioMutations>;
  actions: ReturnType<typeof useLyricStudioActions>;
  showToast: (message: string) => void;
}) {
  const {
    nav,
    artists,
    albums,
    allLyricsSets,
    allProfiles,
    fetchModalOpen,
    setFetchModalOpen,
    fetchModalPrefill,
    presetModalOpen,
    setPresetModalOpen,
    renderAcross,
    setRenderAcross,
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
    modelSelections,
    loadAlbums,
  } = studio;
  const selectedArtist = nav.selectedArtist;
  const selectedAlbum = nav.selectedAlbum;
  return (
    <>
      {/* Fetch modal */}
      <FetchLyricsModal
        isOpen={fetchModalOpen}
        onClose={() => setFetchModalOpen(false)}
        onFetch={mutations.handleFetchLyrics}
        prefillArtist={fetchModalPrefill}
      />

      {/* Preset modal */}
      {selectedAlbum && (
        <PresetSettingsModal
          isOpen={presetModalOpen}
          lyricsSetId={selectedAlbum.id}
          albumName={selectedAlbum.album || 'Top Songs'}
          onClose={() => setPresetModalOpen(false)}
          showToast={showToast}
        />
      )}

      {/* Render as / Render from */}
      {selectedAlbum && (
        <RenderAcrossModal
          mode={renderAcross?.mode ?? null}
          gen={renderAcross?.gen}
          target={actions.currentTarget}
          currentLyricsSetId={selectedAlbum.id}
          onClose={() => setRenderAcross(null)}
          onRender={(gen, target) => {
            actions.handleGenerateAudio(gen, target);
          }}
          onSendToCreate={(gen, target) => {
            actions.handleSendToCreate(gen, target);
          }}
        />
      )}

      {/* Queue modal */}
      <QueuePanel
        open={queueOpen}
        onClose={() => setQueueOpen(false)}
        artists={artists}
        lyricsSets={allLyricsSets}
        profiles={allProfiles}
        profilingModel={modelSelections.profiling}
        generationModel={modelSelections.generation}
        refinementModel={modelSelections.refinement}
        showToast={showToast}
        onFetchComplete={async () => {
          if (selectedArtist) loadAlbums(selectedArtist.id);
          try {
            await Promise.all([
              readSnapshot<LyricsSet[]>('lireek', '/lireek/lyrics-sets', {}, 0),
              readSnapshot<Profile[]>('lireek', '/lireek/profiles', {}, 0),
            ]);
          } catch {
            /* best-effort cleanup; nothing to report */
          }
        }}
      />

      {/* Prompt Editor modal */}
      <PromptEditor open={promptEditorOpen} onClose={() => setPromptEditorOpen(false)} />

      {/* Manual add modals */}
      <AddArtistModal
        isOpen={addArtistModalOpen}
        onClose={() => setAddArtistModalOpen(false)}
        onSubmit={mutations.handleAddArtistManual}
      />
      {selectedArtist && (
        <AddAlbumModal
          isOpen={addAlbumModalOpen}
          onClose={() => setAddAlbumModalOpen(false)}
          onSubmit={mutations.handleAddAlbumManual}
          artistName={selectedArtist.name}
        />
      )}
      {selectedAlbum && (
        <AddSongModal
          isOpen={addSongModalOpen}
          onClose={() => setAddSongModalOpen(false)}
          onSubmit={mutations.handleAddSong}
          albumName={selectedAlbum.album || 'Lyrics Collection'}
        />
      )}
      {selectedArtist && (
        <CuratedProfileModal
          isOpen={curatedModalOpen}
          onClose={() => setCuratedModalOpen(false)}
          artistId={selectedArtist.id}
          artistName={selectedArtist.name}
          albums={albums}
          showToast={showToast}
          onComplete={mutations.handleCuratedComplete}
        />
      )}
    </>
  );
}
