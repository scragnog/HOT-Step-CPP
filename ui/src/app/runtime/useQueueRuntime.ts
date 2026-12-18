// useQueueRuntime.ts — the shared audio-generation queue's runtime half.
//
// Split out of `useAppRuntime` (item 103). Resume, the playlist sink and the
// projection are one concern: they all start from the auth token and they all
// read the same queue store. The runtime keeps only the count a shell badges,
// so a shell never subscribes to each row.

import { useAudioGenQueueSelector, useResumeQueue } from '../../stores/audioGenQueueStore';
import { useAudioQueueProjection } from '../../queries/shell-queue/projection';
import { usePlaylistSink } from '../playlistSink';

export function useQueueRuntime(token: string | undefined) {
  usePlaylistSink();
  useResumeQueue(token);
  useAudioQueueProjection(token);

  const activeJobCount = useAudioGenQueueSelector(
    (s) =>
      s.items.filter(
        (i) =>
          i.status === 'pending' || i.status === 'loading-adapter' || i.status === 'generating',
      ).length,
  );

  return activeJobCount;
}
