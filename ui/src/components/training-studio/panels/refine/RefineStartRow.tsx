// RefineStartRow.tsx — Start refinement, Stop, the job's phase line and the
// notices that explain why nothing is happening yet.
import React from 'react';
import { Loader2, Play } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { Yue2AitkRunRecord } from '@/services/trainingApi';

interface RefineRunJob {
  id: string;
  status: string;
  phase?: string;
  done: number;
  total?: number;
}

export interface RefineStartRowProps {
  canStart: boolean;
  active: boolean;
  busy: boolean;
  onStart: () => void;
  onStop: () => void;
  job: RefineRunJob | null;
  error: string;
  trainingWorker: string | null;
  runs: Yue2AitkRunRecord[];
}

export const RefineStartRow: React.FC<RefineStartRowProps> = ({
  canStart,
  active,
  busy,
  onStart,
  onStop,
  job,
  error,
  trainingWorker,
  runs,
}) => {
  const { t } = useTranslation();
  return (
    <>
      <div className="mt-3 flex items-center gap-3">
        <button
          type="button"
          onClick={onStart}
          disabled={!canStart || active || busy}
          className="px-4 py-2 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 flex items-center gap-2"
        >
          {busy || active ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
          {active
            ? t('trainingStudio.refine.running', 'Refining…')
            : t('trainingStudio.refine.start', 'Start refinement')}
        </button>
        {active && (
          <button
            type="button"
            onClick={onStop}
            className="text-xs text-red-600 dark:text-red-400 hover:underline"
          >
            {t('trainingStudio.refine.stop', 'Stop')}
          </button>
        )}
        {job && (
          <span className="text-[11px] text-zinc-600 dark:text-zinc-400">
            {job.status} · {job.phase || 'waiting'}
            {job.total ? ` · step ${job.done} / ${job.total}` : ''}
          </span>
        )}
      </div>
      {error && <div className="mt-2 text-xs text-red-600 dark:text-red-400">{error}</div>}
      {active && trainingWorker && !runs.some((r) => r.jobId === job?.id) && (
        <div className="mt-2 text-[11px] text-sky-700 dark:text-sky-300">
          {t('trainingStudio.yue2.method.awaitingMirror', 'Waiting for the first sync from {{worker}}', {
            worker: trainingWorker,
          })}
        </div>
      )}
    </>
  );
};
