// AitkRunResults.tsx — the joint run's live chart, log tail, ladder and
// checkpoint preview list shown under the AITK training form.

import type { ComponentProps } from 'react';
import { useTranslation } from 'react-i18next';
import { formatDateTime } from '@/utils/format/dateUtils';
import { formatDurationMs } from '@/utils/training/trainingEta';
import { byNumber } from '@/utils/sort';
import type {
  Yue2AitkRunRecord,
  Yue2JointPreviewRecord,
  Yue2JointTrainRequest,
} from '@/services/trainingApi';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { TrainingEtaLine } from '@/components/training-studio/charts/TrainingEtaLine';
import { LogTail } from '@/components/training-studio/shared/LogTail';
import {
  TrainingCheckpointLadder,
  TrainingRunPicker,
} from '@/components/training-studio/panels/TrainingPreviewPanel';
import { Yue2LadderReview } from '@/components/training-studio/runs/Yue2LadderReview';
import { jointCapEta, jointEta, jointLossRate } from '../yue2AitkModel';
import { LADDER_PREVIEW } from '../yue2AitkPresets';

type ChartProps = ComponentProps<typeof Yue2SplitChart>;

export function AitkRunResults({
  stepHistory,
  milestones,
  totalSteps,
  vramMb,
  liveGate,
  running,
  form,
  frozenAt,
  historyUnavailable,
  jobLogs,
  showJobLogs,
  setShowJobLogs,
  awaitingMirror,
  awaitingLadder,
  trainingWorker,
  ladderRunRec,
  viewingPreviousRun,
  chartRunId,
  activeGateHistoryData,
  gateHistoryData,
  aitkRuns,
  setPickedLadderRun,
  datasets,
  datasetId,
  jointPreviews,
  setError,
  jobId,
}: {
  stepHistory: NonNullable<ChartProps['points']>;
  milestones: NonNullable<ChartProps['milestones']>;
  totalSteps: number;
  vramMb?: number;
  liveGate: Array<{ ep: number; loss: number }>;
  running: boolean;
  form: Yue2JointTrainRequest;
  frozenAt?: number;
  historyUnavailable: boolean;
  jobLogs: string[];
  showJobLogs: boolean;
  setShowJobLogs: (open: boolean) => void;
  awaitingMirror: boolean;
  awaitingLadder: boolean;
  trainingWorker: string | null;
  ladderRunRec?: Yue2AitkRunRecord;
  viewingPreviousRun: boolean;
  chartRunId?: string;
  activeGateHistoryData?: {
    readings: Array<{ ep: number; loss: number }>;
    frozenAt?: number;
  };
  gateHistoryData?: {
    steps: NonNullable<ChartProps['points']>;
    readings: Array<{ ep: number; loss: number }>;
    frozenAt?: number;
  };
  aitkRuns: Yue2AitkRunRecord[];
  setPickedLadderRun: (jobId: string) => void;
  datasets: Array<{ id: string; name?: string }>;
  datasetId: string;
  jointPreviews: Yue2JointPreviewRecord[];
  setError: (message: string) => void;
  jobId?: string;
}) {
  const { t } = useTranslation();
  return (
    <>
      {stepHistory.length > 0 && (
        <div className="mt-3">
          <Yue2SplitChart
            points={stepHistory}
            milestones={milestones}
            totalSteps={totalSteps}
            vramMb={vramMb}
            evals={[
              ...new Map(
                [...(activeGateHistoryData?.readings ?? []), ...liveGate].map((p) => [p.ep, p]),
              ).values(),
            ].sort((a, b) => a.ep - b.ep)}
            gateFrozenAt={activeGateHistoryData?.frozenAt}
            options={aitkRuns.find((r) => r.jobId === jobId)?.options}
          />
          {frozenAt !== undefined && (
            <div className="mt-1 text-[11px] text-amber-700 dark:text-amber-300">
              {t(
                'trainingStudio.yue2.method.plannerFrozenGeneric',
                "Planner frozen at step {{step}}. The decoder is still training: the planner's CE and KL lines end here, while the step counter and pace keep moving.",
                { step: frozenAt },
              )}
            </div>
          )}
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] tabular-nums text-zinc-500">
            {jointLossRate(stepHistory) !== null && (
              <span>loss rate {jointLossRate(stepHistory)!.toFixed(5)}/step</span>
            )}
            {stepHistory.at(-1)?.elapsedMs !== undefined && (
              <span>elapsed {formatDurationMs(stepHistory.at(-1)!.elapsedMs!)}</span>
            )}
            {running &&
              (jointEta(stepHistory, form) !== null ? (
                <span>{jointEta(stepHistory, form)}</span>
              ) : (
                jointCapEta(stepHistory, form) && (
                  <TrainingEtaLine eta={jointCapEta(stepHistory, form)!} />
                )
              ))}
          </div>
        </div>
      )}
      {historyUnavailable && (
        <p className="mt-3 text-xs text-zinc-500">
          {t(
            'trainingStudio.yue2.method.historyUnavailable',
            'Training history for this run is no longer available.',
          )}
        </p>
      )}
      <LogTail lines={jobLogs} open={showJobLogs} onToggle={setShowJobLogs} />
      {awaitingMirror && (
        <div className="mt-3 rounded-lg border border-sky-500/30 bg-sky-500/5 p-3">
          <p className="text-xs text-zinc-700 dark:text-zinc-300">
            {t(
              'trainingStudio.yue2.method.awaitingMirror',
              'Waiting for the first sync from {{worker}}',
              { worker: trainingWorker },
            )}
          </p>
        </div>
      )}
      {awaitingLadder && !awaitingMirror && (
        <p className="mt-3 text-xs text-zinc-500">
          {t(
            'trainingStudio.yue2.method.awaitingLadder',
            'The new run has no checkpoint ladder yet. Its checkpoints will appear here as they are saved.',
          )}
        </p>
      )}
      {ladderRunRec && (
        <TrainingCheckpointLadder>
          {viewingPreviousRun && (
            <div className="mb-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200">
              {t(
                'trainingStudio.yue2.method.previousRun',
                'You are viewing a previous run. Render and Use this rung apply to this run.',
              )}
            </div>
          )}
          <p className="text-xs font-semibold text-zinc-700 dark:text-zinc-300 flex items-center gap-1.5">
            {t('trainingStudio.yue2.method.ladderTitle', 'Checkpoint ladder')} ·{' '}
            {formatDateTime(ladderRunRec.createdAt)}
            {ladderRunRec.live
              ? ` · ${t('trainingStudio.yue2.method.ladderLive', 'training')}`
              : ''}
            {ladderRunRec.origin && (
              <span
                className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-violet-500/15 text-violet-700 dark:text-violet-300"
                data-tooltip={
                  t(
                    'trainingStudio.review.originInfo',
                    'Trained on this worker and mirrored here; previews and scoring run here.',
                  ) as string
                }
              >
                {ladderRunRec.origin.worker}
              </span>
            )}
          </p>
          {aitkRuns.length > 1 && (
            <div className="mt-2 flex flex-col gap-1 max-w-md">
              <TrainingRunPicker
                label={t('trainingStudio.yue2.method.ladderRun', 'Run')}
                info={t(
                  'trainingStudio.yue2.method.ladderRunInfo',
                  "This dataset has more than one joint run. Pick which run's ladder to listen to and score. Each run keeps its own scores.",
                )}
                value={ladderRunRec.jobId}
                onChange={setPickedLadderRun}
                options={[...aitkRuns].sort(byNumber((x) => x.createdAt, 'desc')).map((r) => ({
                  value: r.jobId,
                  label: `${formatDateTime(r.createdAt)} · ${r.live ? t('trainingStudio.yue2.method.ladderLive', 'training') : r.status} · ${r.checkpoints.filter((c) => c.arPath && c.narPath).length} ${t('trainingStudio.yue2.method.ladderRungs', 'rungs')}${r.origin ? ` · ${r.origin.worker}` : ''}`,
                }))}
              />
            </div>
          )}
          {(ladderRunRec.jobId !== chartRunId || !stepHistory.length) &&
            !!gateHistoryData?.steps.length && (
              <Yue2SplitChart
                points={gateHistoryData?.steps}
                evals={gateHistoryData?.readings}
                gateFrozenAt={gateHistoryData?.frozenAt}
                options={ladderRunRec.options}
              />
            )}
          {!ladderRunRec.checkpoints.some((c) => c.arPath && c.narPath) && (
            <p className="mt-2 text-xs text-zinc-500">
              {t(
                'trainingStudio.yue2.method.emptyLadder',
                'No complete checkpoints yet. Rungs appear here as they are saved.',
              )}
            </p>
          )}
          <p className="mt-1 text-[11px] text-zinc-500">
            {t(
              'trainingStudio.yue2.method.ladderHint',
              'Every saved checkpoint is a rung. Previews render while the run trains: by default one 300 s draft take of the dataset\'s first sung track per rung, on the same seed every rung, so the rungs sing roughly the same song and what changes between them is the training; compare rungs on it. Takes per checkpoint adds more, each on a new random seed: a song no other rung made, which shows how the checkpoint does on a fresh draw and catches failures the fixed seed happens to miss. A rung with no previews yet says so, and Render adds takes. Score likeness and corruption 1-5, then press Use this rung on your pick: it becomes the dataset\'s adapter and you can clean up the rest. Scores also feed the Review page and "Finish scored" for batches.',
            )}
          </p>
          <Yue2LadderReview
            datasetId={datasetId}
            datasetName={datasets.find((d) => d.id === datasetId)?.name}
            run={ladderRunRec}
            previews={jointPreviews}
            renderOpts={{
              seconds: form.preview?.seconds ?? 300,
              takes: form.preview?.takes ?? 1,
              arScale: form.preview?.arScale ?? LADDER_PREVIEW.arScale,
              draft: (form.preview?.odeSteps ?? 12) > 0 && (form.preview?.odeSteps ?? 12) < 32,
            }}
            onError={setError}
            idPrefix="train-rung"
          />
        </TrainingCheckpointLadder>
      )}
    </>
  );
}
