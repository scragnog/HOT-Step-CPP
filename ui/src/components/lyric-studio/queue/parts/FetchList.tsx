/**
 * FetchList.tsx — the "Fetch Lyrics" mode's result list.
 *
 * Split out of `QueuePanel.tsx`. `useFetchLyricsQueue` owns
 * the rows and their status; this part renders one line each, including the
 * skip/error reason.
 */

import React from 'react';
import { AlertCircle, CheckCircle, Loader2 } from 'lucide-react';
import type { FetchInputMode, FetchQueueItem } from '../useFetchLyricsQueue';

export interface FetchListProps {
  items: FetchQueueItem[];
  inputMode: FetchInputMode;
}

export const FetchList: React.FC<FetchListProps> = ({ items, inputMode }) => {
  if (items.length === 0) {
    return (
      <p className="text-zinc-500 text-sm text-center py-4">
        {inputMode === 'paste'
          ? 'Paste artist/album pairs above, then click Fetch All'
          : 'Add artist/album rows above, then click Fetch All'}
      </p>
    );
  }

  return (
    <>
      {items.map((item) => (
        <div
          key={item.id}
          className="flex items-center gap-2 px-3 py-2 rounded-lg bg-white/5 border border-transparent"
        >
          {item.status === 'pending' && (
            <div className="w-2 h-2 rounded-full bg-zinc-500 flex-shrink-0" />
          )}
          {item.status === 'running' && (
            <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-400 flex-shrink-0" />
          )}
          {item.status === 'done' && (
            <CheckCircle className="w-3.5 h-3.5 text-green-400 flex-shrink-0" />
          )}
          {item.status === 'error' && (
            <AlertCircle className="w-3.5 h-3.5 text-red-400 flex-shrink-0" />
          )}
          {item.status === 'skipped' && (
            <span className="text-[10px] text-amber-400 flex-shrink-0">SKIP</span>
          )}
          <div className="flex-1 min-w-0">
            <span className="text-sm text-white truncate block">{item.artist}</span>
            <span className="text-[10px] text-zinc-500">
              {item.album || 'Top songs'}
              {item.songsFetched != null && (
                <span className="text-green-400"> · {item.songsFetched} songs</span>
              )}
              {item.error && <span className="text-red-400"> · {item.error}</span>}
            </span>
          </div>
        </div>
      ))}
    </>
  );
};
