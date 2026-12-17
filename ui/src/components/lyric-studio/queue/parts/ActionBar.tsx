/**
 * ActionBar.tsx — the footer of the queue panel: select-all helpers, the
 * per-mode refresh and the button that starts the run.
 *
 * Split out of `QueuePanel.tsx`. Every action is a callback
 * the panel supplies; the bar owns only the disabled rules, so a mode's "can
 * this run" question is answered in one place.
 */

import React from 'react';
import {
  Loader2,
  ListOrdered,
  Music,
  Play,
  RefreshCw,
  Settings2,
  Square,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { plural } from '@/utils/format/plural';
import type { QueueMode } from '../queueSelectionModel';

export interface ActionBarProps {
  mode: QueueMode;
  selectedCount: number;
  onSelectAll: () => void;
  onSelectMissing: () => void;
  onSelectIncomplete: () => void;
  onClearSelection: () => void;
  /** The mode's primary action (profile/generate). */
  onQueue: () => void;
  fetch: {
    hasItems: boolean;
    running: boolean;
    parsedCount: number;
    done: number;
    errors: number;
    skipped: number;
    pending: number;
    onStart: () => void;
    onStop: () => void;
    onClear: () => void;
  };
  presets: {
    loading: boolean;
    applying: boolean;
    canApply: boolean;
    onRefresh: () => void;
    onApply: () => void;
  };
  audio: {
    loading: boolean;
    enqueuing: boolean;
    progress: { current: number; total: number };
    selectedTotal: number;
    onRefresh: () => void;
    onQueue: () => void;
  };
}

const GHOST =
  'px-3 py-1.5 rounded-lg text-xs text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:text-zinc-200 hover:bg-white/5 transition-colors';
const ICON_GHOST =
  'p-2 rounded-lg text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:text-zinc-200 hover:bg-white/5 transition-colors disabled:opacity-50';

export const ActionBar: React.FC<ActionBarProps> = ({
  mode,
  selectedCount,
  onSelectAll,
  onSelectMissing,
  onSelectIncomplete,
  onClearSelection,
  onQueue,
  fetch,
  presets,
  audio,
}) => {
  const { t } = useTranslation();

  if (mode === 'fetch-lyrics') {
    return (
      <div className="px-6 py-3 border-t border-zinc-200 dark:border-white/5 flex items-center justify-between">
        <div className="flex items-center gap-2">
          {fetch.hasItems && !fetch.running && (
            <button onClick={fetch.onClear} className={GHOST}>
              Clear Results
            </button>
          )}
          {fetch.hasItems && (
            <span className="text-[10px] text-zinc-500">
              {fetch.done > 0 && <span className="text-green-400">{fetch.done} done</span>}
              {fetch.errors > 0 && <span className="text-red-400"> · {fetch.errors} failed</span>}
              {fetch.skipped > 0 && <span className="text-amber-400"> · {fetch.skipped} skipped</span>}
              {fetch.pending > 0 && <span> · {fetch.pending} pending</span>}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {fetch.running ? (
            <button
              onClick={fetch.onStop}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold bg-red-600 hover:bg-red-500 text-white transition-all"
            >
              <Square className="w-3.5 h-3.5" /> Stop
            </button>
          ) : (
            <button
              onClick={fetch.onStart}
              disabled={fetch.parsedCount === 0}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold transition-all disabled:opacity-30 bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white shadow-lg shadow-cyan-500/10"
            >
              <Play className="w-3.5 h-3.5" /> Fetch All
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="px-6 py-3 border-t border-zinc-200 dark:border-white/5 flex items-center justify-between">
      <div className="flex items-center gap-2">
        <button onClick={onSelectAll} className={GHOST}>
          {t('lyric.selectAll')}
        </button>
        {mode === 'presets' && (
          <>
            <button
              onClick={onSelectMissing}
              className="px-3 py-1.5 rounded-lg text-xs text-red-400 hover:text-red-300 hover:bg-red-500/10 transition-colors"
            >
              {t('lyric.selectMissing')}
            </button>
            <button
              onClick={onSelectIncomplete}
              className="px-3 py-1.5 rounded-lg text-xs text-amber-400 hover:text-amber-300 hover:bg-amber-500/10 transition-colors"
            >
              {t('lyric.selectIncomplete')}
            </button>
          </>
        )}
        <button onClick={onClearSelection} className={GHOST}>
          Clear
        </button>
      </div>

      {mode === 'presets' ? (
        <div className="flex items-center gap-2">
          <button
            onClick={presets.onRefresh}
            disabled={presets.loading}
            className={ICON_GHOST}
            aria-label="Refresh preset data" data-tooltip="Refresh preset data"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${presets.loading ? 'animate-spin' : ''}`} />
          </button>
          <button
            onClick={presets.onApply}
            disabled={selectedCount === 0 || presets.applying || !presets.canApply}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold transition-all disabled:opacity-30 bg-gradient-to-r from-pink-600 to-purple-600 hover:from-pink-500 hover:to-purple-500 text-white shadow-lg shadow-pink-500/10"
          >
            {presets.applying ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Settings2 className="w-4 h-4" />
            )}
            Apply to {selectedCount} {plural(selectedCount, 'Album')}
          </button>
        </div>
      ) : mode === 'audio' ? (
        <div className="flex items-center gap-2">
          <button
            onClick={audio.onRefresh}
            disabled={audio.loading || audio.enqueuing}
            className={ICON_GHOST}
            aria-label={t('lyric.refreshWrittenSongs')} data-tooltip={t('lyric.refreshWrittenSongs')}
          >
            <RefreshCw className={`w-3.5 h-3.5 ${audio.loading ? 'animate-spin' : ''}`} />
          </button>
          {audio.enqueuing && (
            <span className="text-[10px] text-zinc-500">
              {audio.progress.current}/{audio.progress.total}
            </span>
          )}
          <button
            onClick={audio.onQueue}
            disabled={selectedCount === 0 || audio.selectedTotal === 0 || audio.enqueuing}
            className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold transition-all disabled:opacity-30 bg-gradient-to-r from-purple-600 to-fuchsia-600 hover:from-purple-500 hover:to-fuchsia-500 text-white shadow-lg shadow-purple-500/10"
          >
            {audio.enqueuing ? <Loader2 className="w-4 h-4 animate-spin" /> : <Music className="w-4 h-4" />}
            {t('lyric.queueSongsForAudio', { songs: audio.selectedTotal })}
          </button>
        </div>
      ) : (
        <button
          onClick={onQueue}
          disabled={selectedCount === 0}
          className={`flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold transition-all disabled:opacity-30 ${mode === 'profile' ? 'bg-amber-500 text-black hover:bg-amber-400' : 'bg-green-500 text-black hover:bg-green-400'}`}
        >
          <ListOrdered className="w-4 h-4" />
          Queue {selectedCount} {mode === 'profile' ? 'Profile Build' : 'Generation Run'}
          {selectedCount !== 1 ? 's' : ''}
        </button>
      )}
    </div>
  );
};
