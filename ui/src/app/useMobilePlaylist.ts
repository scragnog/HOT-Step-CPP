import { useCallback, useState } from 'react';
import { songApi } from '@/services/api';
import { removeSongs } from '@/queries/shell-queue/songs';
import { DELETE_CONFIRM_KEY, type PlaylistItem } from '@/stores/playlistStore';
import { readString, removeKey, writeString } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';
import { delay } from '@/utils/async/delay';
import { next as pbNext, togglePlay as pbTogglePlay } from '@/stores/playbackStore';
import type { useAuth } from '@/context/AuthContext';
import type { useQueryClient } from '@tanstack/react-query';
import type { ToastType } from '@/components/shared/feedback/Toast';

export function useMobilePlaylist(opts: {
  token: ReturnType<typeof useAuth>['token'];
  currentTrackId: string | undefined;
  isPlaying: boolean;
  queryClient: ReturnType<typeof useQueryClient>;
  removeFromPlaylist: (id: string) => void;
  showToast: (message: string, type?: ToastType) => void;
}) {
  const { token, currentTrackId, isPlaying, queryClient, removeFromPlaylist, showToast } = opts;
  const [pendingDeleteItem, setPendingDeleteItem] = useState<PlaylistItem | null>(null);
  const [deleteConfirmDismissed, setDeleteConfirmDismissed] = useState(false);

  // ── Mobile playlist swipe handlers ──────────────────────────────
  const handleDeleteFromPlaylist = useCallback(
    async (item: PlaylistItem) => {
      if (!token) return;
      try {
        // Pause first if this is the currently playing track — prevents the
        // playback engine from racing with the deletion and skipping tracks.
        if (currentTrackId === item.id && isPlaying) {
          pbTogglePlay(); // pause
          await delay(100); // let the pause settle
        }
        await songApi.delete(item.id);
        removeFromPlaylist(item.id);
        if (currentTrackId === item.id) pbNext();
        void removeSongs(queryClient, [item.id]);
        showToast(`Deleted "${item.title}"`, 'success');
      } catch (err) {
        showToast(`Delete failed: ${errorMessage(err)}`, 'error');
      }
    },
    [token, currentTrackId, isPlaying, queryClient, removeFromPlaylist, showToast],
  );

  const handleSwipeLeft = useCallback(
    (item: PlaylistItem) => {
      if (readString(DELETE_CONFIRM_KEY) === 'true') {
        void handleDeleteFromPlaylist(item);
      } else {
        setPendingDeleteItem(item);
        setDeleteConfirmDismissed(false);
      }
    },
    [handleDeleteFromPlaylist],
  );

  const handleSwipeRight = useCallback(
    (item: PlaylistItem) => {
      removeFromPlaylist(item.id);
    },
    [removeFromPlaylist],
  );

  const handleDeleteConfirm = useCallback(() => {
    if (!pendingDeleteItem) return;
    if (deleteConfirmDismissed) {
      writeString(DELETE_CONFIRM_KEY, 'true');
    } else {
      removeKey(DELETE_CONFIRM_KEY);
    }
    const item = pendingDeleteItem;
    setPendingDeleteItem(null);
    void handleDeleteFromPlaylist(item);
  }, [pendingDeleteItem, deleteConfirmDismissed, handleDeleteFromPlaylist]);

  const handleDeleteCancel = useCallback(() => {
    setPendingDeleteItem(null);
  }, []);

  return {
    pendingDeleteItem,
    deleteConfirmDismissed,
    setDeleteConfirmDismissed,
    handleSwipeLeft,
    handleSwipeRight,
    handleDeleteConfirm,
    handleDeleteCancel,
  };
}
