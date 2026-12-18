// AitkStartRow.tsx — the start/stop row and live status line of the joint
// training card.

import { useTranslation } from 'react-i18next';
import { Loader2, Play } from 'lucide-react';
import type {
  TrainingJobSummary,
  TrainingMetricEvent,
} from '@/services/trainingApi';
import { formatLoss } from '@/utils/format/format';

export function AitkStartRow({
  job,
  jointPipelineId,
  presetLoading,
  batchDraft,
  active,
  preparing,
  starting,
  yue2RunAllActive,
  cancelPending,
  pipelineCancelPending,
  progress,
  liveMetric,
  gateReading,
  run,
  stop,
}: {
  job: TrainingJobSummary | null;
  jointPipelineId: string;
  presetLoading: boolean;
  batchDraft: string[] | null;
  active: boolean;
  preparing: boolean;
  starting: boolean;
  yue2RunAllActive: boolean;
  cancelPending: boolean;
  pipelineCancelPending: boolean;
  progress: string;
  liveMetric: TrainingMetricEvent | null;
  gateReading: TrainingMetricEvent['plannerGate'] | undefined;
  run: () => void | Promise<unknown>;
  stop: () => void | Promise<void>;
}) {
  const { t } = useTranslation();
  return (
      <div className="mt-4 flex items-center gap-3 flex-wrap">
        <button
          type="button"
          onClick={() => void run()}
          disabled={
            presetLoading ||
            !!batchDraft?.length ||
            active ||
            preparing ||
            starting ||
            !!jointPipelineId ||
            yue2RunAllActive
          }
          className="px-4 py-2 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 flex items-center gap-2"
        >
          {starting ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
          {jointPipelineId && !job
            ? t('trainingStudio.yue2.method.admitting', 'Starting joint training…')
            : active
              ? job?.phase === 'preparing'
                ? t('trainingStudio.yue2.method.preparing', 'Preparing dataset…')
                : t('trainingStudio.yue2.method.running', 'Joint training is running')
              : t('trainingStudio.yue2.method.start', 'Start joint training')}
        </button>
        {active && (
          <button
            type="button"
            disabled={cancelPending || pipelineCancelPending}
            onClick={() => void stop()}
            className="text-xs text-red-600 dark:text-red-400 hover:underline"
          >
            {t('trainingStudio.yue2.method.cancel', 'Stop')}
          </button>
        )}
        {job && (
          <span className="text-[11px] text-zinc-600 dark:text-zinc-400">
            {job.status} · {job.phase || 'waiting'}
            {progress}
            {liveMetric?.step !== undefined &&
              ` · step ${liveMetric.step}${liveMetric.loss !== undefined ? ` · ${liveMetric.decoderOnly ? 'decoder loss' : 'loss'} ${formatLoss(liveMetric.loss)}` : ''}`}
          </span>
        )}
        {job && gateReading && (
          <span className="text-[11px] text-zinc-600 dark:text-zinc-400">
            {t(
              'trainingStudio.yue2.method.gateReading',
              'held-out CE {{ce}} · best {{best}} (step {{bestStep}}) · stale {{stale}}/{{patience}}{{armed}}',
              {
                ce: formatLoss(gateReading.ce),
                best: formatLoss(gateReading.best),
                bestStep: gateReading.bestStep,
                stale: gateReading.stale,
                patience: gateReading.patience,
                armed: gateReading.armed ? '' : ' · not armed yet',
              },
            )}
          </span>
        )}
      </div>
  );
}
