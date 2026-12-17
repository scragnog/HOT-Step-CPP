import { useCallback, useMemo } from 'react';
import type { Generation } from '@/services/lireekApi';
import type { RenderTarget } from '@/components/lyric-studio/queue/RenderAcrossModal';
import { useAudioGeneration } from '@/components/lyric-studio/queue/useAudioGeneration';
import {
  captureWrittenSongIntent,
  ensureQueueOwnerDecided,
  getAudioQueueOwner,
  refreshFailedRenders,
} from '@/stores/audioGenQueueStore';
import { lyricWorkflowApi } from '@/services/lyricWorkflowApi';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { errorMessage } from '@/utils/format/errorMessage';
import type { useLyricStudioState } from './useLyricStudioState';

/** Lyric studio's audio-generation commands: render a written song, render as
 *  / from another album, or send the song to Create. */
export function useLyricStudioActions(opts: {
  studio: ReturnType<typeof useLyricStudioState>;
  showToast: (message: string) => void;
  disguiseArtist: (name: string) => string;
}) {
  const { studio, showToast, disguiseArtist } = opts;
  const { token, profiles, nav } = studio;
  const { sendToCreate } = useAudioGeneration({ profiles, showToast });

  /** `renderAs`: render with another album's preset and caption source, and
   *  list the recording there ("Render as" / "Render from"). */
  const handleGenerateAudio = useCallback(
    async (gen: Generation, renderAs?: RenderTarget) => {
      if (!token) {
        showToast('Not authenticated');
        return;
      }
      const profile = profiles.find((p) => p.id === gen.profile_id);
      const sourceLyricsSetId = profile?.lyrics_set_id ?? gen.lyrics_set_id;
      if (!renderAs && !profile) {
        showToast('Profile not found');
        return;
      }
      await ensureQueueOwnerDecided(token);
      if (getAudioQueueOwner() !== 'server') {
        showToast('Audio queue migration is in progress');
        return;
      }
      // Capture globalParams snapshot NOW — same as Create page's getGlobalParams().
      // This ensures every engine param (solver, guidance, DCW, latent, LM, etc.)
      // flows through identically to the Create page path.
      const paramsSnapshot = useGlobalParamsStore.getState().getGlobalParams();
      const intent = await captureWrittenSongIntent(
        gen,
        renderAs
          ? {
              ...renderAs,
              profileId: gen.profile_id,
              sourceLyricsSetId,
            }
          : {
              artistId: nav.selectedArtist?.id || 0,
              artistName: nav.selectedArtist?.name || 'Unknown',
              artistImageUrl: nav.selectedArtist?.image_url || '',
              profileId: profile!.id,
              lyricsSetId: profile!.lyrics_set_id,
            },
        paramsSnapshot,
      );
      // A batch of one on the bulk renderer's route: the server resolves and
      // queues it, and lists the recording under the song when it finishes.
      const job = await lyricWorkflowApi.submitRenders([intent]);
      void lyricWorkflowApi
        .follow(job.id, {
          onEvent: (event) => {
            if (event.type === 'item-error')
              showToast(
                `Render failed: ${(event.data as { error?: string })?.error || 'Unknown error'}`,
              );
          },
        })
        .catch((err) => showToast(`Render status unavailable: ${errorMessage(err)}`))
        // A render that failed before reaching the queue becomes a failed row with Retry.
        .finally(() => {
          void refreshFailedRenders();
        });
      showToast(
        renderAs
          ? `Queued: ${gen.title || 'Untitled'} as ${disguiseArtist(renderAs.artistName)}`
          : `Queued: ${gen.title || 'Untitled'}`,
      );
    },
    [token, profiles, nav.selectedArtist, showToast, disguiseArtist],
  );

  const currentTarget = useMemo<RenderTarget | null>(
    () =>
      nav.selectedArtist && nav.selectedAlbum
        ? {
            lyricsSetId: nav.selectedAlbum.id,
            artistId: nav.selectedArtist.id,
            artistName: nav.selectedArtist.name,
            artistImageUrl: nav.selectedArtist.image_url || '',
          }
        : null,
    [nav.selectedArtist, nav.selectedAlbum],
  );

  const handleSendToCreate = useCallback(
    async (gen: Generation, renderAs?: RenderTarget) => {
      // Inject artist name — gen from getAlbumFullDetail doesn't include it
      const enriched = { ...gen, artist_name: gen.artist_name || nav.selectedArtist?.name || '' };
      await sendToCreate(enriched, renderAs);
    },
    [sendToCreate, nav.selectedArtist],
  );

  return { handleGenerateAudio, currentTarget, handleSendToCreate };
}
