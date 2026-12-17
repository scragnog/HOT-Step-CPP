// useSongViewMode.ts — the library's view mode (list, grid or table),
// persisted per list title and seeded from the prop when nothing is stored.

import { useCallback, useState } from 'react';
import { readString, writeString } from '@/utils/storage/storageJson';
import type { SongListViewMode } from './SongListHeader';

export function useSongViewMode(
  storageKey: string,
  fallback: SongListViewMode,
): { viewMode: SongListViewMode; changeViewMode: (mode: SongListViewMode) => void } {
  const [viewMode, setViewMode] = useState<SongListViewMode>(() => {
    const stored = readString(storageKey);
    return stored === 'list' || stored === 'grid' || stored === 'table' ? stored : fallback;
  });
  const changeViewMode = useCallback(
    (mode: SongListViewMode) => {
      setViewMode(mode);
      writeString(storageKey, mode);
    },
    [storageKey],
  );
  return { viewMode, changeViewMode };
}
