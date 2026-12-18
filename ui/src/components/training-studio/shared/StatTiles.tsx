// StatTiles.tsx — the bordered one-row tile grid every live training run shows.
//
// The same markup was copied into the NAR, AR and MM3 run blocks, and would
// have been copied into the next trainer's: an uppercase label, a tabular value
// and an amber tone when the number says the run is in trouble (a VRAM spill).
// Only the values differ, and they stay at the call sites, so what is shared
// here is the grid and the label lookup. `labelPrefix` is the card's own i18n
// namespace (`trainingStudio.mm3.stat`), which is what let each copy keep its
// labels while dropping its copy of the markup.

import React from 'react';
import { useTranslation } from 'react-i18next';

export type StatTile = {
  /** Under `labelPrefix`, and the React key. */
  k: string;
  /** Already formatted: the card knows its own precision and unit. */
  v: React.ReactNode;
  /** Amber: this number says the run is in trouble. */
  warn?: boolean;
};

export const StatTiles: React.FC<{
  tiles: readonly StatTile[];
  /** e.g. `trainingStudio.mm3.stat` — a tile's label is `${prefix}.${k}`. */
  labelPrefix: string;
  /** Column layout. The default fits the five tiles MM3 and NAR show. */
  className?: string;
}> = ({ tiles, labelPrefix, className = 'grid-cols-2 md:grid-cols-5' }) => {
  const { t } = useTranslation();

  return (
    <div className={`mt-3 grid ${className} gap-2`}>
      {tiles.map((tile) => (
        <div
          key={tile.k}
          className="rounded-lg border border-zinc-200 dark:border-white/5 px-2.5 py-1.5"
        >
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">
            {t(`${labelPrefix}.${tile.k}`, tile.k)}
          </div>
          <div
            className={`text-sm font-semibold tabular-nums ${
              tile.warn ? 'text-amber-500' : 'text-zinc-800 dark:text-zinc-200'
            }`}
          >
            {tile.v}
          </div>
        </div>
      ))}
    </div>
  );
};
