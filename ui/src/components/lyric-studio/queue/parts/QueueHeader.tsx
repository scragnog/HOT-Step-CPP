/**
 * QueueHeader.tsx — the queue panel's title and close button.
 *
 * Split out of `QueuePanel.tsx` so the panel's render is the
 * mode sections plus the chrome around them.
 */

import React from 'react';
import { ListOrdered, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';

export interface QueueHeaderProps {
  onClose: () => void;
}

export const QueueHeader: React.FC<QueueHeaderProps> = ({ onClose }) => {
  const { t } = useTranslation();
  return (
    <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-200 dark:border-white/5">
      <div className="flex items-center gap-2">
        <ListOrdered className="w-5 h-5 text-pink-400" />
        <h2 className="text-lg font-bold text-white">{t('lyric.bulkOperations')}</h2>
      </div>
      <button
        onClick={onClose}
        className="p-1.5 rounded-lg hover:bg-white/10 text-zinc-600 dark:text-zinc-400 hover:text-white transition-colors"
      >
        <X className="w-4 h-4" />
      </button>
    </div>
  );
};
