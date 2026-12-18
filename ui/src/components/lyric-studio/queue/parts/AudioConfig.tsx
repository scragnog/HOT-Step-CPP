/**
 * AudioConfig.tsx — the "Generate Audio" mode's settings strip.
 *
 * Split out of `QueuePanel.tsx`. The panel keeps the mode
 * switch and the selection list; this part renders only the controls that feed
 * `useAudioBulkQueue`, with its state passed in so the hook stays the owner.
 */

import React from 'react';
import { Search, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { AudioOrder, AudioSkipMode } from '../queueSelectionModel';

export interface AudioConfigProps {
  filter: string;
  onFilter: (value: string) => void;
  allTracks: boolean;
  onAllTracks: (value: boolean) => void;
  count: number;
  onCount: (value: number) => void;
  order: AudioOrder;
  onOrder: (value: AudioOrder) => void;
  skip: AudioSkipMode;
  onSkip: (value: AudioSkipMode) => void;
  /** Changing the skip filter invalidates the selection: those songs may hide. */
  onSkipChanged: () => void;
  loading: boolean;
  selection: { albums: number; songs: number; available: number };
}

export const AudioConfig: React.FC<AudioConfigProps> = ({
  filter,
  onFilter,
  allTracks,
  onAllTracks,
  count,
  onCount,
  order,
  onOrder,
  skip,
  onSkip,
  onSkipChanged,
  loading,
  selection,
}) => {
  const { t } = useTranslation();
  return (
    <div className="px-6 pt-3 pb-2 space-y-3 border-b border-zinc-200 dark:border-white/5">
      <div className="relative">
        <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500 pointer-events-none" />
        <input
          type="text"
          value={filter}
          onChange={(e) => onFilter(e.target.value)}
          placeholder={t('lyric.filterPlaceholder')}
          className="w-full bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-purple-500/50 transition-colors"
        />
        {filter && (
          <button
            onClick={() => onFilter('')}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded hover:bg-white/10 text-zinc-500 hover:text-white transition-colors"
          >
            <X className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* How many per album */}
      <div className="flex items-center gap-3 flex-wrap">
        <span className="text-xs text-zinc-600 dark:text-zinc-400">{t('lyric.tracksPerAlbum')}</span>
        <div className="flex items-center gap-1 p-0.5 rounded-lg bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10">
          <button
            onClick={() => onAllTracks(true)}
            className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${allTracks ? 'bg-purple-500/25 text-purple-200' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'}`}
          >
            {t('lyric.allTracks')}
          </button>
          <button
            onClick={() => onAllTracks(false)}
            className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${!allTracks ? 'bg-purple-500/25 text-purple-200' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'}`}
          >
            {t('lyric.fixedNumber')}
          </button>
        </div>
        {!allTracks && (
          <input
            type="number"
            min={1}
            max={50}
            value={count}
            onChange={(e) => onCount(Math.max(1, Math.min(50, parseInt(e.target.value) || 1)))}
            className="w-16 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-white text-center focus:outline-none focus:border-purple-500/50"
          />
        )}
      </div>

      {/* Which end to take them from — only meaningful for a fixed number */}
      {!allTracks && (
        <div className="flex items-center gap-3 flex-wrap">
          <span className="text-xs text-zinc-600 dark:text-zinc-400">{t('lyric.takeFrom')}</span>
          <div className="flex items-center gap-1 p-0.5 rounded-lg bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10">
            <button
              onClick={() => onOrder('newest')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${order === 'newest' ? 'bg-purple-500/25 text-purple-200' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'}`}
            >
              {t('lyric.newestFirst')}
            </button>
            <button
              onClick={() => onOrder('oldest')}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${order === 'oldest' ? 'bg-purple-500/25 text-purple-200' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'}`}
            >
              {t('lyric.oldestFirst')}
            </button>
          </div>
        </div>
      )}

      <div className="flex items-center gap-3 flex-wrap">
        <span className="text-xs text-zinc-600 dark:text-zinc-400">{t('lyric.skipSongs')}</span>
        <div className="flex items-center gap-1 p-0.5 rounded-lg bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10">
          {(['generated', 'downloaded', 'none'] as AudioSkipMode[]).map((m) => (
            <button
              key={m}
              onClick={() => {
                onSkip(m);
                onSkipChanged();
              }}
              data-tooltip={t(`lyric.skip.${m}.hint`)}
              className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${skip === m ? 'bg-purple-500/25 text-purple-200' : 'text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'}`}
            >
              {t(`lyric.skip.${m}`)}
            </button>
          ))}
        </div>
      </div>

      <div className="text-[10px] text-zinc-500">
        {loading
          ? t('lyric.loadingWrittenSongs')
          : t('lyric.audioSelectionSummary', {
              albums: selection.albums,
              songs: selection.songs,
              available: selection.available,
            })}
      </div>
    </div>
  );
};
