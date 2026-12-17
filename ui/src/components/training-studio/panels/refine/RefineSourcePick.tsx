// RefineSourcePick.tsx — which finished run the refinement continues from.
import React from 'react';
import { Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import type { Yue2AitkRunRecord } from '@/services/trainingApi';

interface RefineSourceOption {
  value: string;
  label: string;
  hint: string;
}

export interface RefineSourcePickProps {
  finished: Yue2AitkRunRecord[];
  options: RefineSourceOption[];
  source: string;
  onSource: (id: string) => void;
  onDelete: (id: string) => void;
  busy: boolean;
  active: boolean;
}

export const RefineSourcePick: React.FC<RefineSourcePickProps> = ({
  finished,
  options,
  source,
  onSource,
  onDelete,
  busy,
  active,
}) => {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col gap-1">
      <ParamLabel
        label={t('trainingStudio.refine.source', 'Finished run')}
        info={t(
          'trainingStudio.refine.sourceInfo',
          'The run to continue from. Its last checkpoint is the starting point: the planner is unfrozen there and both halves train on. Refinements of refinements are fine; the run list shows what each one reached.',
        )}
      />
      <div className="flex items-center gap-2">
        <div className="flex-1 min-w-0">
          <StyledSelect
            accent="amber"
            className="w-full"
            value={source}
            onChange={(v) => onSource(String(v))}
            disabled={active || busy}
            searchable={false}
            placeholder={t('trainingStudio.refine.pick', 'Pick a run')}
            options={options}
          />
        </div>
        <button
          type="button"
          onClick={() => onDelete(source)}
          disabled={!source || active || busy || !finished.some((r) => r.jobId === source)}
          aria-label={t('trainingStudio.refine.deleteRun', 'Delete run')} data-tooltip={t('trainingStudio.refine.deleteRun', 'Delete run')}
          className="p-2 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:text-red-500 hover:border-red-500/40 disabled:opacity-40"
        >
          <Trash2 size={14} />
        </button>
      </div>
    </div>
  );
};
