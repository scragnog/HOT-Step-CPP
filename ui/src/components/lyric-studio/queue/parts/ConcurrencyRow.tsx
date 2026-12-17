/**
 * ConcurrencyRow.tsx — how many artists a bulk profile/lyric run drives at once.
 *
 * Split out of `QueuePanel.tsx`; the value is owned by
 * `useLyricConcurrency`, which also persists it.
 */

import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';

export interface ConcurrencyRowProps {
  value: number;
  onChange: (value: number) => void;
}

export const ConcurrencyRow: React.FC<ConcurrencyRowProps> = ({ value, onChange }) => {
  const { t } = useTranslation();
  return (
    <div className="px-6 py-2 flex items-center gap-3">
      <ParamLabel
        label={t('lyric.concurrentArtists')}
        info={t('lyric.concurrentArtistsInfo')}
        className="text-xs text-zinc-600 dark:text-zinc-400"
      />
      <input
        type="number"
        min={1}
        max={16}
        value={value}
        onChange={(e) => onChange(parseInt(e.target.value))}
        className="w-16 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-white text-center focus:outline-none focus:border-green-500/50"
      />
    </div>
  );
};
