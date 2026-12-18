// MonitorPanel.tsx — batch pipeline queue view (PhaseStepper's "monitor" tab)
//
// The LIST is polling-only: while a pipeline is running this re-fetches every
// 2s, and on completion it also refreshes the dataset list so newly-created
// datasets appear without a manual reload.
//
// DEVIATION from plan §5.2, which kept the SSE hook per-dataset. The stage
// CHIPS say which stage an item is on and nothing about how far through it is,
// so a multi-hour train-dit inside a bulk run had no visible progress anywhere
// in the app (Rob, 2026-07-31). PipelineStageProgress now points the studio's
// single job projection at the running stage and restores the previous
// selection when it changes. The per-dataset invariant §5.2 was protecting
// still holds: there is never more than one stream opener.

import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ChevronDown, ChevronRight, Clock, Loader2, Pause, Play } from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { pollWhile } from '@/queries/contract';
import { trainingQueries } from '@/queries/training-data/queries';
import { queryManager } from '@/queries/invalidation';
import { PIPELINE_STAGES, type PipelineSummary } from '@/services/trainingApi';
import { useTrainingStore } from '@/stores/trainingStore';
import { formatDayTime } from '@/utils/format/dateUtils';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';
import { PipelineStageProgress } from '@/components/training-studio/panels/PipelineStageProgress';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';

import { PipelineItemRow, StatusIcon } from './pipelineRows';
import { RecentPipelineRow } from './RecentPipelineRow';

const PipelineCard: React.FC<{ pipeline: PipelineSummary; active: boolean }> = ({
  pipeline,
  active,
}) => {
  const { t } = useTranslation();
  const cancelPipeline = useTrainingStore((s) => s.cancelPipeline);
  const pausePipeline = useTrainingStore((s) => s.pausePipeline);
  const resumePipeline = useTrainingStore((s) => s.resumePipeline);
  const [confirmCancel, setConfirmCancel] = useState(false);

  const doneItems = pipeline.items.filter((i) => i.status === 'done').length;
  const failedItems = pipeline.items.filter((i) => i.status === 'failed').length;
  // Requested but not yet parked — the in-flight stage is still finishing.
  const pausePending = pipeline.status === 'running' && pipeline.pauseRequested === true;

  return (
    <div
      className={`${CARD} flex flex-col gap-3 ${pipeline.status === 'failed' ? 'border-rose-500/30' : ''}`}
    >
      <div className="flex items-center gap-2 flex-wrap">
        <StatusIcon status={pipeline.status} />
        <div className="text-sm font-semibold text-zinc-800 dark:text-zinc-200 flex-1 min-w-0">
          {t('trainingStudio.monitor.progress', { done: doneItems, total: pipeline.items.length })}
          {failedItems > 0 && (
            <span className="text-rose-500 ml-2">
              {t('trainingStudio.monitor.failedCount', { count: failedItems })}
            </span>
          )}
          {pausePending && (
            <span className="text-sky-500 ml-2 font-normal">
              {t('trainingStudio.monitor.pausing')}
            </span>
          )}
          {pipeline.status === 'paused' && (
            <span className="text-sky-500 ml-2 font-normal">
              {t('trainingStudio.monitor.paused')}
            </span>
          )}
        </div>
        <span className="text-[11px] text-zinc-500 flex items-center gap-1 flex-shrink-0">
          <Clock size={11} /> {formatDayTime(pipeline.createdAt)}
        </span>
        {active &&
          (pausePending || pipeline.status === 'paused' ? (
            <button
              onClick={() => void resumePipeline(pipeline.id)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-emerald-500/10 border border-emerald-500/20 text-emerald-500 hover:bg-emerald-500/20 transition-colors flex-shrink-0 flex items-center gap-1"
            >
              <Play size={11} /> {t('trainingStudio.monitor.resume')}
            </button>
          ) : (
            <button
              onClick={() => void pausePipeline(pipeline.id)}
              data-tooltip={t('trainingStudio.monitor.pauseHint')}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-sky-500/10 border border-sky-500/20 text-sky-500 hover:bg-sky-500/20 transition-colors flex-shrink-0 flex items-center gap-1"
            >
              <Pause size={11} /> {t('trainingStudio.monitor.pause')}
            </button>
          ))}
        {active && (
          <button
            onClick={() => setConfirmCancel(true)}
            className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-red-500/10 border border-red-500/20 text-red-500 hover:bg-red-500/20 transition-colors flex-shrink-0"
          >
            {t('trainingStudio.monitor.cancel')}
          </button>
        )}
      </div>

      {/* The stage actually executing. The chips below say WHICH stage each item
          is on; this is the only place that shows how far through it is. */}
      <PipelineStageProgress item={pipeline.items.find((i) => i.status === 'running') ?? null} />

      <div className="divide-y divide-zinc-200 dark:divide-white/5">
        {pipeline.items.map((item) => (
          <PipelineItemRow
            key={item.sourceDir}
            item={item}
            stages={pipeline.stages.length > 0 ? pipeline.stages : PIPELINE_STAGES.slice()}
          />
        ))}
      </div>

      <ConfirmDialog
        isOpen={confirmCancel}
        title={t('trainingStudio.monitor.cancel')}
        message={t('trainingStudio.monitor.cancelConfirm')}
        danger
        onConfirm={() => {
          setConfirmCancel(false);
          void cancelPipeline(pipeline.id);
        }}
        onCancel={() => setConfirmCancel(false)}
      />
    </div>
  );
};

export const MonitorPanel: React.FC = () => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const worker = useTrainingStore((s) => s.trainingWorker);
  const pipelineQuery = useQuery({
    ...trainingQueries.pipelines(worker),
    refetchInterval: pollWhile<PipelineSummary[]>(
      (data) => !data || data.some((p) => p.status === 'running' || p.status === 'paused'),
      2000,
    ),
  });
  const pipelines = pipelineQuery.data ?? [];
  const pipelinesLoading = pipelineQuery.isPending;
  const [recentOpen, setRecentOpen] = useState(false);
  const [hideFailed, setHideFailed] = useState(false);
  // Ids captured when the dialog opens: the poll must not change what gets deleted.
  const [clearIds, setClearIds] = useState<string[] | null>(null);
  const clearFailedPipelines = useTrainingStore((s) => s.clearFailedPipelines);

  const activePipeline =
    pipelines.find((p) => p.status === 'running' || p.status === 'paused') ?? null;
  const recent = pipelines.filter((p) => p.id !== activePipeline?.id);
  const failedCount = recent.filter((p) => p.status === 'failed').length;
  const shown = hideFailed ? recent.filter((p) => p.status !== 'failed') : recent;

  // Poll only while something is running; once it drops out, catch up the
  // dataset list once so freshly-created datasets appear without a reload.
  const wasRunningRef = useRef(false);
  useEffect(() => {
    if (!activePipeline) {
      if (wasRunningRef.current) {
        wasRunningRef.current = false;
        // The list is observed by whoever renders it, so invalidating it is
        // the refresh; the next mount of the grid reads it again.
        void queryManager.invalidate(client, trainingQueries.datasets(worker).queryKey);
      }
      return;
    }
    wasRunningRef.current = true;
  }, [activePipeline, client, worker]);

  if (pipelineQuery.error && pipelines.length === 0)
    return (
      <p role="alert" className="text-sm text-red-500">
        {pipelineQuery.error.message}
      </p>
    );

  if (pipelinesLoading && pipelines.length === 0) {
    return (
      <div className="flex min-h-[320px] w-full flex-1 items-center justify-center text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  if (pipelines.length === 0) {
    return (
      <div className={`${CARD} flex flex-col items-center text-center gap-2 py-14`}>
        <div className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          {t('trainingStudio.monitor.empty')}
        </div>
        <p className="text-xs text-zinc-500 max-w-md">{t('trainingStudio.monitor.emptyHint')}</p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      {activePipeline ? (
        <PipelineCard pipeline={activePipeline} active />
      ) : (
        <div className={`${CARD} text-xs text-zinc-500`}>
          {t('trainingStudio.monitor.noActive')}
        </div>
      )}

      {recent.length > 0 && (
        <div className="flex flex-col gap-2">
          <button
            onClick={() => setRecentOpen((o) => !o)}
            className="flex items-center gap-1.5 text-xs font-semibold text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:hover:text-zinc-200 transition-colors self-start"
          >
            {recentOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            {t('trainingStudio.monitor.recent', { count: recent.length })}
          </button>
          {recentOpen && failedCount > 0 && (
            <div className="flex items-center gap-4 text-[11px] text-zinc-500">
              <Toggle
                size="sm"
                checked={hideFailed}
                onChange={setHideFailed}
                label={t('trainingStudio.monitor.hideFailed')}
              />
              <button
                onClick={() =>
                  setClearIds(recent.filter((p) => p.status === 'failed').map((p) => p.id))
                }
                className="text-red-500 hover:underline"
              >
                {t('trainingStudio.monitor.clearFailed', { count: failedCount })}
              </button>
            </div>
          )}
          {recentOpen && (
            <div className="flex flex-col gap-2">
              {shown.map((p) => (
                <RecentPipelineRow key={p.id} pipeline={p} resumeBlocked={!!activePipeline} />
              ))}
            </div>
          )}
        </div>
      )}
      <ConfirmDialog
        isOpen={clearIds !== null}
        title={t('trainingStudio.monitor.clearFailed', { count: clearIds?.length ?? 0 })}
        message={t('trainingStudio.monitor.clearFailedConfirm', { count: clearIds?.length ?? 0 })}
        danger
        onConfirm={() => {
          const ids = clearIds ?? [];
          setClearIds(null);
          void clearFailedPipelines(ids);
        }}
        onCancel={() => setClearIds(null)}
      />
    </div>
  );
};

