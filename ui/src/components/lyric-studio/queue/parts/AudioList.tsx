/**
 * AudioList.tsx — the "Generate Audio" mode's album list.
 *
 * Split out of `QueuePanel.tsx`. One row per album that has
 * written songs, with the skipped-song badge that explains why a "newest
 * first" run may not start from the newest lyric. `useAudioBulkQueue` owns the
 * rows and the track choice; this part only renders them.
 */

import React from 'react';
import { Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import type { Generation } from '@/services/lireekApi';
import type { AudioAlbumRow, AudioSkipMode } from '../queueSelectionModel';

export interface AudioListProps {
  loading: boolean;
  /** Every album with written songs, before the filter. */
  albumCount: number;
  /** The albums the filter is showing. */
  rows: AudioAlbumRow[];
  filter: string;
  skip: AudioSkipMode;
  selected: Set<number>;
  onToggle: (lyricsSetId: number) => void;
  /** The songs this album would contribute under the current count/order. */
  tracksFor: (row: AudioAlbumRow) => Generation[];
}

export const AudioList: React.FC<AudioListProps> = ({
  loading,
  albumCount,
  rows,
  filter,
  skip,
  selected,
  onToggle,
  tracksFor,
}) => {
  const { t } = useTranslation();
  const { disguiseArtist, disguiseAlbum } = useDisguiseMode();

  if (loading) {
    return (
      <div className="flex min-h-[160px] items-center justify-center">
        <Loader2 className="w-5 h-5 text-zinc-500 animate-spin" />
      </div>
    );
  }
  if (albumCount === 0) {
    return <p className="flex min-h-[160px] items-center justify-center text-center text-sm text-zinc-500">{t('lyric.noWrittenSongs')}</p>;
  }
  if (rows.length === 0) {
    return (
      <p className="flex min-h-[160px] items-center justify-center text-center text-sm text-zinc-500">
        {t('lyric.noAlbumsMatch', { filter })}
      </p>
    );
  }

  return (
    <>
      {rows.map((row) => {
        const take = tracksFor(row).length;
        return (
          <label
            key={row.lyricsSetId}
            className={`flex items-center gap-3 px-3 py-2 rounded-lg cursor-pointer transition-colors ${selected.has(row.lyricsSetId) ? 'bg-purple-500/10 border border-purple-500/20' : 'bg-white/5 border border-transparent hover:bg-white/10'}`}
          >
            <Toggle
              size="sm"
              accent="pink"
              checked={selected.has(row.lyricsSetId)}
              onChange={() => onToggle(row.lyricsSetId)}
              aria-label={t('lyric.selectAlbum')}
            />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <span className="text-sm text-white truncate">
                  {disguiseArtist(row.artistName)}
                </span>
                <span className="text-[10px] text-zinc-600">—</span>
                <span className="text-sm text-zinc-700 dark:text-zinc-300 truncate">
                  {disguiseAlbum(row.album) || 'Top Songs'}
                </span>
                <span className="text-[9px] font-bold px-1.5 py-0.5 rounded flex-shrink-0 bg-zinc-100 dark:bg-zinc-800 text-zinc-500">
                  {row.gens.length} written
                </span>
                {row.skipped > 0 && (
                  <span
                    className={`text-[9px] font-bold px-1.5 py-0.5 rounded flex-shrink-0 ${row.skippedNewer ? 'bg-amber-900/30 text-amber-400' : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600'}`}
                    data-tooltip={
                      row.skippedNewer
                        ? `${row.skipped} song(s) hidden by the skip filter — including this album's NEWEST song, so "Newest first" will start from an older one. Set skip to "none" to re-roll them.`
                        : `${row.skipped} song(s) hidden by the skip filter (already ${skip === 'downloaded' ? 'downloaded' : 'rendered'}).`
                    }
                  >
                    {row.skippedNewer ? '⚠ ' : ''}
                    {row.skipped} skipped
                  </span>
                )}
                {selected.has(row.lyricsSetId) && (
                  <span className="text-[9px] font-bold px-1.5 py-0.5 rounded flex-shrink-0 bg-purple-900/30 text-purple-300">
                    +{take}
                  </span>
                )}
              </div>
            </div>
          </label>
        );
      })}
    </>
  );
};
