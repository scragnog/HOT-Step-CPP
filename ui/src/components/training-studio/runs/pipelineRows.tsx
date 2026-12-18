// pipelineRows.tsx — the row and status pieces the pipeline monitor shares:
// one item's stage chips and the run's status icon.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, CheckCircle2, Loader2, PauseCircle, XCircle } from 'lucide-react';
import { useTrainingStore } from '@/stores/trainingStore';
import { baseName } from '@/utils/paths/baseName';
import type { PipelineItem, PipelineStage, PipelineSummary } from '@/services/trainingApi';

const STAGE_LABEL_KEYS: Record<PipelineStage, string> = {
  label: 'trainingStudio.batch.stageLabel',
  build: 'trainingStudio.batch.stageBuild',
  preprocess: 'trainingStudio.batch.stagePreprocess',
  'train-dit': 'trainingStudio.batch.stageTrainDit',
  'train-lm': 'trainingStudio.batch.stageTrainLm',
  'lyric-studio': 'trainingStudio.batch.stageLyricStudio',
};

const CHIP_STYLE: Record<string, string> = {
  pending: 'text-zinc-500 bg-zinc-500/10 border-zinc-500/20',
  creating: 'text-sky-500 bg-sky-500/10 border-sky-500/20 animate-pulse',
  running: 'text-amber-500 bg-amber-500/10 border-amber-500/20 animate-pulse',
  done: 'text-emerald-500 bg-emerald-500/10 border-emerald-500/20',
  failed: 'text-rose-500 bg-rose-500/10 border-rose-500/20',
  cancelled: 'text-zinc-500 bg-zinc-500/10 border-zinc-500/20 line-through',
};

function folderBasename(dir: string): string {
  return baseName(dir.replace(/[\\/]+$/, '')) || dir;
}

export const PipelineItemRow: React.FC<{ item: PipelineItem; stages: PipelineStage[] }> = ({
  item,
  stages,
}) => {
  const { t } = useTranslation();
  const openDataset = useTrainingStore((s) => s.openDataset);
  const setPhase = useTrainingStore((s) => s.setPhase);
  const stageByName = new Map(item.stages.map((s) => [s.stage, s]));

  return (
    <div className="flex flex-col gap-1.5 py-2">
      <div className="flex items-center gap-2 flex-wrap">
        {item.datasetId ? (
          <button
            onClick={() => {
              void openDataset(item.datasetId);
              setPhase('dataset');
            }}
            className="text-xs font-semibold text-zinc-800 dark:text-zinc-200 hover:text-amber-500 transition-colors truncate max-w-[240px]"
            data-tooltip={item.sourceDir}
          >
            {folderBasename(item.sourceDir)} → {item.name}
          </button>
        ) : (
          <span
            className="text-xs font-semibold text-zinc-800 dark:text-zinc-200 truncate max-w-[240px]"
            data-tooltip={item.sourceDir}
          >
            {folderBasename(item.sourceDir)}
          </span>
        )}
        {item.reusedExisting && (
          <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20">
            {t('trainingStudio.monitor.reused')}
          </span>
        )}
        <div className="flex items-center gap-1 flex-wrap">
          {stages.map((stage) => {
            const result = stageByName.get(stage);
            const status = result?.status ?? 'pending';
            return (
              <span
                key={stage}
                data-tooltip={result?.error || undefined}
                className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full border ${CHIP_STYLE[status] || CHIP_STYLE.pending}`}
              >
                {t(STAGE_LABEL_KEYS[stage])}
              </span>
            );
          })}
        </div>
      </div>
      {item.error && (
        <div className="text-[11px] text-rose-500 dark:text-rose-400">{item.error}</div>
      )}
    </div>
  );
};

export const StatusIcon: React.FC<{ status: PipelineSummary['status'] }> = ({ status }) => {
  if (status === 'running')
    return <Loader2 size={15} className="animate-spin text-amber-500 flex-shrink-0" />;
  if (status === 'paused') return <PauseCircle size={15} className="text-sky-500 flex-shrink-0" />;
  if (status === 'done')
    return <CheckCircle2 size={15} className="text-emerald-500 flex-shrink-0" />;
  if (status === 'failed') return <XCircle size={15} className="text-rose-500 flex-shrink-0" />;
  return <AlertTriangle size={15} className="text-amber-500 flex-shrink-0" />;
};

/** Recent (non-active) pipeline: one collapsed title line; click to expand the
 *  per-folder rows. Anything with work left can be resumed — the server keeps
 *  done items done and re-runs the rest, so a cancelled/failed/restart-killed
 *  batch continues from where it stopped. */
