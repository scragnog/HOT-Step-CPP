// useAitkChart.ts — the joint run's live metrics, log tail and replay cache.
//
// AITK's joint runner emits step metrics without an epoch stream. Keep the
// history here in the same step-domain shape used by the legacy YuE2 chart.
// The job SSE endpoint replays its buffer, so this also reconstructs the
// curve after a reload or EventSource reconnect.

import { useEffect, useMemo, useState } from 'react';
import { useLatest } from '@/hooks/useLatest';
import { formatTimeOfDay } from '@/utils/format/dateUtils';
import { removeKey, storageKeys } from '@/utils/storage/storageJson';
import { activeJob as isActiveJob } from '@/queries/training-runs/queries';
import { subscribeEventSource } from '@/services/sharedEventSource';
import { parseJson } from '@/utils/json';
import {
  jobStreamUrl,
  type TrainingJobSummary,
  type TrainingMetricEvent,
  type TrainingStreamEvent,
} from '@/services/trainingApi';
import { readStored, writeStored } from '@/components/training-studio/lib/trainingPresetStore';
import { reduceYue2Metric } from '@/components/training-studio/lib/yue2ChartData';
import { type JointStepPoint } from '../yue2AitkModel';
import { type ChartCache, type JointMilestone } from '../yue2AitkJobs';
import { JOB_KEY, METRIC_CAP } from '../yue2AitkFormStorage';

export function useAitkChart({
  datasetId,
  job,
  jobStartedAt,
  jobIsActive,
  trainingWorker,
}: {
  datasetId: string;
  job: TrainingJobSummary | null;
  jobStartedAt: TrainingJobSummary['startedAt'] | undefined;
  jobIsActive: boolean;
  trainingWorker: string | null;
}) {
  // Read through a ref inside the replay effect: its dependencies deliberately
  // track the job id/start only, so a status flip must not tear the stream down
  // and replay before the terminal frames have been consumed.
  const jobIsActiveRef = useLatest(jobIsActive);
  const [liveMetric, setLiveMetric] = useState<TrainingMetricEvent | null>(null);
  const [gateReading, setGateReading] = useState<TrainingMetricEvent['plannerGate']>();
  const [chartVram, setChartVram] = useState<number>();
  const [stepHistory, setStepHistory] = useState<JointStepPoint[]>([]);
  const [liveGate, setLiveGate] = useState<Array<{ ep: number; loss: number }>>([]);
  const [historyUnavailable, setHistoryUnavailable] = useState(false);
  // The KL stop reading at every step, for the chart: the same computation the
  // engine makes, so the line crosses the target where the run stops.
  // The planner freezes at its KL target: from then on steps carry no loss.
  const frozenAt = useMemo(() => {
    const first = stepHistory.findIndex((p) => p.frozen);
    return first > 0 && !stepHistory[first - 1].frozen && stepHistory[first - 1].loss !== undefined
      ? stepHistory[first - 1].step
      : undefined;
  }, [stepHistory]);
  const [milestones, setMilestones] = useState<JointMilestone[]>([]);
  const [jobLogs, setJobLogs] = useState<string[]>([]);
  const [showJobLogs, setShowJobLogs] = useState(false);

  // A new job (or a restarted one) starts from an empty chart. Render-time,
  // keyed on the job, so the first frame of the new run never shows the old
  // series; the restore and subscription below stay an effect.
  const chartScope = `${datasetId}|${job?.id ?? ''}|${jobStartedAt ?? ''}`;
  const [chartScopeSeen, setChartScopeSeen] = useState<string | null>(null);
  if (chartScopeSeen !== chartScope) {
    setChartScopeSeen(chartScope);
    setLiveMetric(null);
    setGateReading(undefined);
    setLiveGate([]);
    setChartVram(undefined);
    setStepHistory([]);
    setHistoryUnavailable(false);
    setMilestones([]);
    setJobLogs([]);
    setShowJobLogs(false);
    // The job's cached series is a pure storage read, so the first frame of the
    // run already shows it.
    if (job?.id) {
      const metricKey = `${JOB_KEY}${datasetId}:metrics:${job.id}`;
      const cached = readStored<ChartCache>(metricKey, {});
      if (cached.steps?.length) setStepHistory(cached.steps);
      const cachedMilestones = readStored<JointMilestone[]>(
        `${metricKey}:milestones`,
        cached.milestones ?? [],
      );
      if (cachedMilestones.length) setMilestones(cachedMilestones);
    }
  }
  useEffect(() => {
    if (!job?.id) return;
    const metricKey = `${JOB_KEY}${datasetId}:metrics:${job.id}`;
    // Only the job on screen keeps a cached chart.
    for (const key of storageKeys()) {
      if (key.startsWith(JOB_KEY) && key.includes(':metrics:') && !key.startsWith(metricKey))
        removeKey(key);
    }
    const saved = readStored<ChartCache>(metricKey, {});
    const savedMilestones = readStored<JointMilestone[]>(
      `${metricKey}:milestones`,
      saved.milestones ?? [],
    );
    // An uncached finished job needs one replay. Legacy series lack status,
    // so retain their history when the job itself is known terminal.
    const complete =
      !saved.historyUnavailable &&
      (saved.status
        ? !isActiveJob({ status: saved.status })
        : !!saved.steps?.length && !jobIsActiveRef.current);
    if (complete) return;
    let steps = saved.steps ?? [];
    let points = savedMilestones;
    let status: TrainingJobSummary['status'] = 'running';
    let unavailable = false;
    let dirty = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const persist = () => {
      clearTimeout(timer);
      timer = undefined;
      if (!dirty || unavailable) return;
      writeStored(metricKey, { steps, status });
      writeStored(`${metricKey}:milestones`, points);
      dirty = false;
    };
    const schedulePersist = () => {
      dirty = true;
      timer ??= setTimeout(persist, 1000);
    };
    const stop = subscribeEventSource(
      jobStreamUrl(job.id, { worker: trainingWorker }),
      {
        message: (data) => {
          try {
            const item = parseJson<TrainingStreamEvent | null>(data, null);
            if (!item) return;
            if (item.type === 'metric' && item.metric === 'vram') {
              setChartVram(
                item.usedMb ??
                  item.vramMb ??
                  (item.totalMb !== undefined && item.freeMb !== undefined
                    ? item.totalMb - item.freeMb
                    : undefined),
              );
            } else if (item.type === 'metric' && item.metric === 'step') {
              setLiveMetric(item);
              if (typeof item.step === 'number' && Number.isFinite(item.step)) {
                steps = reduceYue2Metric(
                  steps,
                  {
                    ...item,
                    // Older trainers lack cumulative time; retain the job-clock fallback.
                    trainMs:
                      item.trainMs ??
                      (typeof jobStartedAt === 'number' && typeof item.ts === 'number'
                        ? Math.max(0, item.ts - jobStartedAt)
                        : undefined),
                  },
                  METRIC_CAP,
                );
                setStepHistory(steps);
                schedulePersist();
              }
            } else if (item.type === 'metric' && item.metric === 'eval' && item.plannerGate) {
              setGateReading(item.plannerGate);
              if (
                typeof item.step === 'number' &&
                Number.isFinite(item.step) &&
                Number.isFinite(item.plannerGate.ce)
              ) {
                const ep = item.step,
                  loss = item.plannerGate.ce;
                setLiveGate((previous) =>
                  [...previous.filter((p) => p.ep !== ep), { ep, loss }].sort(
                    (a, b) => a.ep - b.ep,
                  ),
                );
              }
            } else if (
              item.type === 'metric' &&
              item.metric === 'milestone' &&
              typeof item.step === 'number' &&
              typeof item.path === 'string'
            ) {
              points = [
                ...points.filter((point) => point.path !== item.path),
                {
                  epoch: item.step,
                  loss: item.loss ?? 0,
                  path: item.path,
                  ...(item.decoderOnly ? { decoderOnly: true } : {}),
                },
              ];
              setMilestones(points);
              schedulePersist();
            } else if (item.type === 'log') {
              const stamp = formatTimeOfDay(item.ts);
              setJobLogs((previous) =>
                [...previous, `${stamp} ${item.level}: ${item.message}`].slice(-100),
              );
            } else if (item.type === 'status' && !['queued', 'running'].includes(item.status)) {
              status = item.status;
              dirty = true;
              persist();
              stop();
            }
          } catch {
            /* Ignore malformed replay frames; polling remains authoritative. */
          }
        },
        error: () => {
          // A failed terminal replay is final, and cannot complete a chart cache.
          if (!jobIsActiveRef.current) {
            stop();
            unavailable = true;
            dirty = false;
            clearTimeout(timer);
            removeKey(metricKey);
            removeKey(`${metricKey}:milestones`);
            setHistoryUnavailable(true);
          }
          persist();
        },
      },
      {
        replayOnly: !jobIsActiveRef.current,
        isTerminal: (data) => {
          const item = parseJson<TrainingStreamEvent | null>(data, null);
          return !!item && item.type === 'status' && !['queued', 'running'].includes(item.status);
        },
      },
    );
    return () => {
      stop();
      persist();
    };
  }, [datasetId, job?.id, jobStartedAt, jobIsActiveRef, trainingWorker]);

  return {
    liveMetric,
    gateReading,
    chartVram,
    stepHistory,
    liveGate,
    historyUnavailable,
    frozenAt,
    milestones,
    jobLogs,
    showJobLogs,
    setShowJobLogs,
  };
}
