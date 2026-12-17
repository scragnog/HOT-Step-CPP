// handlers.ts — the callbacks a song row receives, in one object.
//
// Rows are memoized, so a callback prop must not be a fresh arrow
// per render or the memo never hits. Both row views take this object instead:
// one identity from SongList, and every handler receives the song it applies
// to, so the row closes over nothing.
//
// A handler may be absent — the row then omits that control, exactly as it did
// when the prop was optional.

import type React from 'react';
import type { Song } from '@/types';

export interface SongRowHandlers {
  onPlay: (song: Song) => void;
  onSelect?: (song: Song) => void;
  onShowDetails?: (song: Song) => void;
  onDelete: (song: Song) => void;
  onReuse?: (song: Song) => void;
  onDownload?: (song: Song) => void;
  onRename?: (song: Song, newTitle: string) => void;
  onAddToPlaylist?: (song: Song) => void;
  onSendToCover?: (song: Song) => void;
  onEditMetadata?: (song: Song) => void;
  onToggleSelect?: (song: Song, e?: React.MouseEvent) => void;
}
