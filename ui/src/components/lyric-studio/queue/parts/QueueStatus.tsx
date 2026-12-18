/**
 * QueueStatus.tsx — the live streaming-queue strip under the action bar.
 *
 * Split out of `QueuePanel.tsx`. It renders whichever items
 * the streaming store holds, so a run started in any mode shows here; the
 * counts are derived in one place rather than in the panel's render.
 */

import React from 'react';
import { AlertCircle, CheckCircle, Loader2, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { QueueItem } from '@/stores/lyricStreamStore';

export interface QueueStatusProps {
  items: QueueItem[];
  onClearFinished: () => void;
  onRemove: (id: string) => void;
}

export const QueueStatus: React.FC<QueueStatusProps> = ({ items, onClearFinished, onRemove }) => {
  const { t } = useTranslation();
  if (items.length === 0) return null;

  const pending = items.filter((q) => q.status === 'pending').length;
  const running = items.find((q) => q.status === 'running');
  const done = items.filter((q) => q.status === 'done').length;

  return (
    <div className="px-6 py-3 border-t border-zinc-200 dark:border-white/5">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-semibold text-zinc-600 dark:text-zinc-400 uppercase tracking-wider">
          {t('lyric.queueProgress')}
        </span>
        <button
          onClick={onClearFinished}
          className="text-[10px] text-zinc-500 hover:text-red-400 transition-colors"
        >
          {t('lyric.clearFinished')}
        </button>
      </div>
      <div className="space-y-1 max-h-32 overflow-y-auto scrollbar-hide">
        {items.map((item) => (
          <div
            key={item.id}
            className="flex items-center gap-2 px-2 py-1 rounded-lg bg-white/5 text-xs"
          >
            {item.status === 'pending' && <div className="w-2 h-2 rounded-full bg-zinc-500" />}
            {item.status === 'running' && (
              <Loader2 className="w-3 h-3 animate-spin text-pink-400" />
            )}
            {item.status === 'done' && <CheckCircle className="w-3 h-3 text-green-400" />}
            {item.status === 'error' && <AlertCircle className="w-3 h-3 text-red-400" />}
            <span className="text-zinc-700 dark:text-zinc-300 flex-1 truncate" data-tooltip={item.error}>
              {item.label}
              {item.error && <span className="text-red-400"> · {item.error}</span>}
            </span>
            {item.count && item.count > 1 && (
              <span className="text-[10px] text-zinc-500">
                {item.countCompleted || 0}/{item.count}
              </span>
            )}
            {item.status === 'pending' && (
              <button
                onClick={() => onRemove(item.id)}
                className="p-0.5 rounded hover:bg-red-500/20 text-zinc-500 hover:text-red-400 transition-colors"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        ))}
      </div>
      {(pending > 0 || running) && (
        <div className="mt-2 text-[10px] text-zinc-500">
          {running ? `Running: ${running.label}` : ''}
          {pending > 0 ? ` · ${pending} pending` : ''}
          {done > 0 ? ` · ${done} done` : ''}
        </div>
      )}
    </div>
  );
};
