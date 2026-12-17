// Gate 1: no dataset selected. Both the shared Train panel (yue2/sa3/etc.) and
// the ACE plug-in render this card, so the markup lives here once.
import { Database } from 'lucide-react';
import React from 'react';
import { useTranslation } from 'react-i18next';
import type { TrainingDatasetSummary } from '@/services/trainingApi';

export interface DatasetPickerProps {
  datasets: TrainingDatasetSummary[];
  onPick: (id: string) => void;
}

export const DatasetPicker: React.FC<DatasetPickerProps> = ({ datasets, onPick }) => {
  const { t } = useTranslation();
  return (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-2">
      {datasets.map((ds) => (
        <button
          key={ds.id}
          onClick={() => onPick(ds.id)}
          className="flex items-center gap-2 px-3 py-2 rounded-lg border border-zinc-200 dark:border-white/10 hover:border-amber-500/40 text-left transition-colors"
        >
          <Database size={14} className="text-amber-500 flex-shrink-0" />
          <span className="flex-1 min-w-0">
            <span className="block text-sm font-semibold text-zinc-900 dark:text-white truncate">
              {ds.name}
            </span>
            <span className="block text-[11px] text-zinc-500 truncate">
              {ds.builtAt
                ? t('trainingStudio.list.samples', { count: ds.sampleCount })
                : t('trainingStudio.list.notBuilt')}
            </span>
          </span>
        </button>
      ))}
    </div>
  );
};
