/**
 * FetchConfig.tsx — the "Fetch Lyrics" mode's input strip.
 *
 * Split out of `QueuePanel.tsx`. Paste mode and the structured
 * rows are two views of the same queue; `useFetchLyricsQueue` owns parsing and
 * the run, so this part only renders the editors.
 */

import React from 'react';
import { ClipboardPaste, LayoutList, Plus, Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export interface FetchConfigProps {
  inputMode: 'paste' | 'structured';
  onInputMode: (mode: 'paste' | 'structured') => void;
  maxSongs: number;
  onMaxSongs: (value: number) => void;
  pasteText: string;
  onPasteText: (value: string) => void;
  running: boolean;
  parsedCount: number;
  rows: {
    items: Array<{ artist: string; album: string }>;
    onAdd: () => void;
    onRemove: (index: number) => void;
    onUpdate: (index: number, field: 'artist' | 'album', value: string) => void;
  };
}

export const FetchConfig: React.FC<FetchConfigProps> = ({
  inputMode,
  onInputMode,
  maxSongs,
  onMaxSongs,
  pasteText,
  onPasteText,
  running,
  parsedCount,
  rows,
}) => {
  const { t } = useTranslation();
  return (
    <div className="px-6 pt-3 pb-2 space-y-3 border-b border-zinc-200 dark:border-white/5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <button
            onClick={() => onInputMode('paste')}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-colors ${inputMode === 'paste' ? 'bg-cyan-500/20 text-cyan-300' : 'text-zinc-500 hover:text-zinc-700 dark:text-zinc-300 hover:bg-white/5'}`}
          >
            <ClipboardPaste className="w-3 h-3" /> Paste
          </button>
          <button
            onClick={() => onInputMode('structured')}
            className={`flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] font-semibold transition-colors ${inputMode === 'structured' ? 'bg-cyan-500/20 text-cyan-300' : 'text-zinc-500 hover:text-zinc-700 dark:text-zinc-300 hover:bg-white/5'}`}
          >
            <LayoutList className="w-3 h-3" /> Rows
          </button>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-zinc-500 uppercase tracking-wider">
            {t('lyric.maxSongs')}
          </span>
          <input
            type="number"
            value={maxSongs}
            onChange={(e) => onMaxSongs(Math.max(1, Math.min(200, parseInt(e.target.value) || 50)))}
            min={1}
            max={200}
            className="w-14 px-2 py-1 rounded-lg bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 text-xs text-white text-center font-mono focus:outline-none focus:border-cyan-500/50 transition-all"
          />
        </div>
      </div>
      {inputMode === 'paste' && (
        <div className="space-y-1.5">
          <textarea
            value={pasteText}
            onChange={(e) => onPasteText(e.target.value)}
            placeholder={`Paste one entry per line:\nArtist | Album\nArtist | Album\n\nAlso supports:\nArtist - Album\nArtist (fetches top songs)`}
            rows={6}
            disabled={running}
            className="w-full bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-xl px-3 py-2.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-cyan-500/40 transition-all resize-none font-mono leading-relaxed disabled:opacity-50"
          />
          <p className="text-[10px] text-zinc-600">
            {parsedCount} entries detected · lines starting with # are ignored
          </p>
        </div>
      )}
      {inputMode === 'structured' && (
        <div className="space-y-1.5 max-h-[200px] overflow-y-auto scrollbar-hide">
          {rows.items.map((row, idx) => (
            <div key={idx} className="flex items-center gap-1.5">
              <input
                type="text"
                value={row.artist}
                onChange={(e) => rows.onUpdate(idx, 'artist', e.target.value)}
                placeholder={t('lyricStudio.queue.artistPlaceholder', 'Artist')}
                disabled={running}
                className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-2.5 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-cyan-500/40 transition-all disabled:opacity-50"
              />
              <input
                type="text"
                value={row.album}
                onChange={(e) => rows.onUpdate(idx, 'album', e.target.value)}
                placeholder="Album (optional)"
                disabled={running}
                className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-2.5 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-cyan-500/40 transition-all disabled:opacity-50"
              />
              <button
                onClick={() => rows.onRemove(idx)}
                disabled={running || rows.items.length <= 1}
                className="p-1 rounded-lg text-zinc-600 hover:text-red-400 hover:bg-red-500/10 transition-colors disabled:opacity-30 disabled:pointer-events-none"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          ))}
          <button
            onClick={rows.onAdd}
            disabled={running}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-[11px] text-cyan-400 hover:text-cyan-300 hover:bg-cyan-500/10 transition-colors disabled:opacity-50"
          >
            <Plus className="w-3 h-3" /> Add Row
          </button>
        </div>
      )}
    </div>
  );
};
