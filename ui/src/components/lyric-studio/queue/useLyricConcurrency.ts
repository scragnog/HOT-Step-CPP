/**
 * useLyricConcurrency.ts — how many artists a bulk profile/lyric run drives at
 * once, remembered per browser.
 *
 * Split out of `QueuePanel.tsx` so the panel no longer reads
 * or writes localStorage during render, and the clamp lives in one place.
 */

import { useState } from 'react';
import { clamp } from '@/utils/format/clamp';
import { readString, writeString } from '@/utils/storage/storageJson';

const STORAGE_KEY = 'hs-lyricConcurrency';
const clampConcurrency = (value: number) => clamp(value || 1, 1, 16);

export function useLyricConcurrency(): {
  lyricConcurrency: number;
  setLyricConcurrency: (value: number) => void;
} {
  const [lyricConcurrency, setValue] = useState(() =>
    clampConcurrency(parseInt(readString(STORAGE_KEY, '1'), 10) || 1),
  );

  const setLyricConcurrency = (value: number) => {
    const next = clampConcurrency(value);
    setValue(next);
    writeString(STORAGE_KEY, String(next));
  };

  return { lyricConcurrency, setLyricConcurrency };
}
