import { useEffect } from 'react';
import { addToPlaylist } from '@/stores/playlistStore';
import { setPlaylistSink } from '@/stores/audioGenQueueStore';

/** Wire the queue's completed-song hook to the playlist store once, from the
 *  shell. The queue no longer imports the playlist store itself: the direction
 *  is app → both stores, so either can be tested without the other. */
export function usePlaylistSink(): void {
  useEffect(() => {
    setPlaylistSink(addToPlaylist);
    return () => setPlaylistSink(null);
  }, []);
}
