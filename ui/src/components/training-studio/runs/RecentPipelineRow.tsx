// RecentPipelineRow.tsx — one past pipeline: expand it, resume it, run it again,
// open its log, or delete its record (optionally with the datasets it made).
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  ChevronDown,
  ChevronRight,
  Clock,
  FileText,
  Loader2,
  Play,
  RotateCcw,
  Trash2,
} from 'lucide-react';
import { PIPELINE_STAGES, pipelineLogUrl, type PipelineSummary } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { formatDayTime } from '@/utils/format/dateUtils';
import { Toggle } from '@/components/shared/controls/Toggle';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { PipelineItemRow, StatusIcon } from './pipelineRows';

export const RecentPipelineRow: React.FC<{ pipeline: PipelineSummary; resumeBlocked: boolean }> = ({
  pipeline,
  resumeBlocked,
}) => {
  const { t } = useTranslation();
  const resumePipeline = useTrainingStore((s) => s.resumePipeline);
  const clonePipeline = useTrainingStore((s) => s.clonePipeline);
  const deletePipelineRecord = useTrainingStore((s) => s.deletePipelineRecord);
  const worker = useTrainingStore((s) => s.trainingWorker);
  const [open, setOpen] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [alsoDatasets, setAlsoDatasets] = useState(false);
  // Datasets this run created; a reused one predates the run and is never offered.
  const createdDatasets = pipeline.items.filter((i) => i.datasetId && !i.reusedExisting).length;

  const doneItems = pipeline.items.filter((i) => i.status === 'done').length;
  const failedItems = pipeline.items.filter((i) => i.status === 'failed').length;
  const resumable = pipeline.items.some((i) => i.status !== 'done');

  return (
    <div className={`${CARD} flex flex-col gap-2 !p-3`}>
      <div className="flex items-center gap-2 flex-wrap">
        <button
          onClick={() => setOpen((o) => !o)}
          className="flex items-center gap-2 flex-1 min-w-0 text-left"
        >
          {open ? (
            <ChevronDown size={13} className="text-zinc-500 flex-shrink-0" />
          ) : (
            <ChevronRight size={13} className="text-zinc-500 flex-shrink-0" />
          )}
          <StatusIcon status={pipeline.status} />
          <span className="text-sm font-semibold text-zinc-800 dark:text-zinc-200 truncate">
            {t('trainingStudio.monitor.progress', {
              done: doneItems,
              total: pipeline.items.length,
            })}
            {failedItems > 0 && (
              <span className="text-rose-500 ml-2">
                {t('trainingStudio.monitor.failedCount', { count: failedItems })}
              </span>
            )}
          </span>
        </button>
        <span className="text-[11px] text-zinc-500 flex items-center gap-1 flex-shrink-0">
          <Clock size={11} /> {formatDayTime(pipeline.createdAt)}
        </span>
        {resumable && (
          <button
            onClick={() => {
              setResuming(true);
              void resumePipeline(pipeline.id).finally(() => setResuming(false));
            }}
            disabled={resumeBlocked || resuming}
            data-tooltip={
              resumeBlocked
                ? t('trainingStudio.monitor.resumeBlocked')
                : t('trainingStudio.monitor.resumeHint')
            }
            className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-emerald-500/10 border border-emerald-500/20 text-emerald-500 hover:bg-emerald-500/20 transition-colors flex-shrink-0 flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {resuming ? <Loader2 size={11} className="animate-spin" /> : <Play size={11} />}{' '}
            {t('trainingStudio.monitor.resume')}
          </button>
        )}
        <button
          onClick={() => void clonePipeline(pipeline.id)}
          disabled={resumeBlocked}
          data-tooltip={
            resumeBlocked
              ? t('trainingStudio.monitor.resumeBlocked')
              : t('trainingStudio.monitor.runAgainHint')
          }
          className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors flex-shrink-0 flex items-center gap-1 disabled:opacity-40 disabled:cursor-not-allowed bg-zinc-500/10 border-zinc-500/20 text-zinc-500 hover:bg-zinc-500/20"
        >
          <RotateCcw size={11} /> {t('trainingStudio.monitor.runAgain')}
        </button>
        <a
          href={pipelineLogUrl(pipeline.id, { worker })}
          target="_blank"
          rel="noreferrer"
          data-tooltip={t('trainingStudio.monitor.logHint')}
          className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors flex-shrink-0 flex items-center gap-1 bg-zinc-500/10 border-zinc-500/20 text-zinc-500 hover:bg-zinc-500/20"
        >
          <FileText size={11} /> {t('trainingStudio.monitor.log')}
        </a>
        <button
          onClick={() => {
            setAlsoDatasets(false);
            setConfirmDelete(true);
          }}
          className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors flex-shrink-0 flex items-center gap-1 bg-red-500/10 border-red-500/20 text-red-500 hover:bg-red-500/20"
        >
          <Trash2 size={11} /> {t('trainingStudio.monitor.delete')}
        </button>
      </div>

      {confirmDelete && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/5 p-3 flex flex-col gap-2 text-xs text-zinc-700 dark:text-zinc-300">
          <div className="font-semibold">{t('trainingStudio.monitor.deleteTitle')}</div>
          <p>{t('trainingStudio.monitor.deleteRecordOnly')}</p>
          {createdDatasets > 0 && (
            <Toggle
              size="sm"
              accent="amber"
              checked={alsoDatasets}
              onChange={setAlsoDatasets}
              label={t('trainingStudio.monitor.deleteDatasets', { count: createdDatasets })}
            />
          )}
          <div className="flex gap-2">
            <button
              onClick={() => {
                setConfirmDelete(false);
                void deletePipelineRecord(pipeline.id, alsoDatasets);
              }}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors flex-shrink-0 flex items-center gap-1 bg-red-500/10 border-red-500/20 text-red-500 hover:bg-red-500/20"
            >
              {t('trainingStudio.monitor.deleteConfirm')}
            </button>
            <button
              onClick={() => setConfirmDelete(false)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-colors flex-shrink-0 flex items-center gap-1 border-zinc-500/20 text-zinc-500"
            >
              {t('common.cancel')}
            </button>
          </div>
        </div>
      )}

      {open && (
        <div className="divide-y divide-zinc-200 dark:divide-white/5">
          {pipeline.items.map((item) => (
            <PipelineItemRow
              key={item.sourceDir}
              item={item}
              stages={pipeline.stages.length > 0 ? pipeline.stages : PIPELINE_STAGES.slice()}
            />
          ))}
        </div>
      )}
    </div>
  );
};

