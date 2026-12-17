// useInstaTrackRender.ts — follow one submitted render to its queue row.
//
// Split out of `InstaGenPanel.tsx`. Both paths (approve-the-preview and direct
// submit) hand their job here: it stages the row as the job reports, completes
// it with the audio, and hands the created song back to the panel.

import { useCallback } from 'react';

import { instaWorkflowApi, followJob } from '@/services/inspireApi';
import { readSong } from '@/queries/shell-queue/queue';
import {
  completeManualQueueItem,
  failManualQueueItem,
  updateManualQueueItem,
} from '@/stores/audioGenQueueStore';
import { errorMessage } from '@/utils/format/errorMessage';

/** The song a render just created, as the queue hands it back. */
export type CreatedSong = Awaited<ReturnType<typeof readSong>>['song'];

export function useInstaTrackRender(onSongCreated?: (song: CreatedSong) => void) {
  return useCallback(
    async (jobId: string, queueId: string, capturedToken: string) => {
      updateManualQueueItem(queueId, {
        workflowJob: { id: jobId, token: capturedToken },
        stage: 'Preparing song...',
      });
      try {
        await followJob(jobId, {
          onSnapshot: (job) => {
            if (job.status === 'interrupted')
              updateManualQueueItem(queueId, { stage: 'Interrupted by server restart' });
          },
          onEvent: (event) => {
            if (event.type === 'stage') {
              const stage = (event.data as { stage?: string } | null)?.stage;
              if (stage) updateManualQueueItem(queueId, { stage });
            }
            if (event.type === 'request') {
              const title = (event.data as { title?: string } | null)?.title;
              if (title) updateManualQueueItem(queueId, { title, stage: 'Generating audio...' });
            }
          },
        });
        const { job } = await instaWorkflowApi.get(jobId);
        if (job.status !== 'succeeded') throw new Error(job.error || `Song ${job.status}`);
        const output = job.result as {
          audio?: {
            audioUrls?: string[];
            songIds?: string[];
            masteredAudioUrl?: string;
            noAdapterAudioUrl?: string;
            duration?: number;
          };
        };
        const audio = output.audio || {};
        const songId = audio.songIds?.[0];
        completeManualQueueItem(queueId, {
          audioUrl: audio.audioUrls?.[0] || '',
          songId,
          masteredAudioUrl: audio.masteredAudioUrl,
          noAdapterAudioUrl: audio.noAdapterAudioUrl,
          audioDuration: audio.duration,
        });
        if (songId) {
          try {
            const { song } = await readSong(songId);
            onSongCreated?.(song);
          } catch {
            /* library refresh still runs */
          }
        }
      } catch (err) {
        failManualQueueItem(queueId, errorMessage(err) || 'Generation failed');
      }
    },
    [onSongCreated],
  );
}
