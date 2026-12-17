// Mm3LiveRun.tsx — the Mm3 card's live-run block.
//
// Split out of `Mm3TrainCard.tsx`, which had grown past 2,600 lines: the
// running job's progress line, its five stat tiles, the checkpoint ladder, the
// loss chart and the log tail. Everything it shows is passed in — it reads no
// store, which is what makes the card's render tree readable as a recipe
// editor with one job block at the bottom.
//
// The shell keeps the conditions (`mine && activeJob`) and the derived numbers
// (the loss means, the pace, the ETA); `jobKind` is passed so the block's own
// "is this an MM3 LM run" checks stay where they were. The tile grid and the
// log disclosure are the shared parts the NAR/AR and Heartmula/AITK cards also
// render.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { TrainingEtaLine } from '@/components/training-studio/charts/TrainingEtaLine';
import { Mm3CheckpointLadder } from '@/components/training-studio/runs/Mm3CheckpointLadder';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { StatTiles } from '@/components/training-studio/shared/StatTiles';
import { LogTail } from '@/components/training-studio/shared/LogTail';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import { formatLoss, formatDecimal } from '@/utils/format/format';
import { formatDurationMs } from '@/utils/training/trainingEta';

type ChartProps = React.ComponentProps<typeof Yue2SplitChart>;

export type Mm3LiveRunProps = {
  jobKind: string | undefined;
  /** Steps in the whole run: the chart's axis and the target ETA read it. */
  totalSteps: number;
  startedAtMs: number | null;
  /** The shell's 30 s clock, so the elapsed line stays true between events. */
  now: number;
  targetEtaText: string | null;
  eta: React.ComponentProps<typeof TrainingEtaLine>['eta'] | null;
  /** The trailing-mean loss, already smoothed by the shell. */
  lossMean: number | undefined;
  gradNorm: number | null | undefined;
  lr: number | null | undefined;
  /** Muon normalises its update, so the tile shows lr x this. */
  lrScale: number;
  stepMs: number | null | undefined;
  vramUsedMb: number | undefined;
  vramTotalMb: number | undefined;
  /** Whether the run reports live stats at all (the store's `mm3Live`). */
  showStats: boolean;
  liveRun: React.ComponentProps<typeof Mm3CheckpointLadder>['run'];
  reloadKey: string;
  datasetId: string;
  chartPoints: ChartProps['points'];
  chartMilestones: ChartProps['milestones'];
  chartEvals: ChartProps['evals'];
  chartTarget: ChartProps['target'];
  chartVramMb: ChartProps['vramMb'];
  chartOptions: ChartProps['options'];
  /** Loss per step, only while one reading is one step. */
  lossRate: number | null;
  logLines: string[];
  showLog: boolean;
  onShowLog: (open: boolean) => void;
};

export const Mm3LiveRun: React.FC<Mm3LiveRunProps> = ({
  jobKind,
  totalSteps,
  startedAtMs,
  now,
  targetEtaText,
  eta,
  lossMean,
  gradNorm,
  lr,
  lrScale,
  stepMs,
  vramUsedMb,
  vramTotalMb,
  showStats,
  liveRun,
  reloadKey,
  datasetId,
  chartPoints,
  chartMilestones,
  chartEvals,
  chartTarget,
  chartVramMb,
  chartOptions,
  lossRate,
  logLines,
  showLog,
  onShowLog,
}) => {
  const { t } = useTranslation();
  const elapsedMs = startedAtMs != null ? Math.max(0, now - startedAtMs) : null;

  return (
    <div className={CARD}>
      <JobProgress hideEta={jobKind === 'mm3-train-lm'} />
      {targetEtaText ? (
        <div className="mt-1 text-[11px] text-zinc-500">{targetEtaText}</div>
      ) : (
        eta && (
          <div className="mt-1 text-[11px] text-zinc-500">
            <TrainingEtaLine eta={eta} />
          </div>
        )
      )}
      {jobKind === 'mm3-train-lm' && showStats && (
        // The run-stats row. MM3 has no epochs, so none of the ACE tiles
        // apply — these are the numbers that actually say what the run is
        // doing, and STEP TIME is the one that exposes a VRAM spill (about
        // 4 s when it fits, ~10x that when it pages to host memory).
        <StatTiles
          labelPrefix="trainingStudio.mm3.stat"
          tiles={[
            { k: 'lossMean', v: lossMean !== undefined ? formatLoss(lossMean) : '—' },
            { k: 'gradNorm', v: gradNorm ? gradNorm.toFixed(3) : '—' },
            // The SCHEDULE value is not what Muon applies: its update is
            // normalised, so the effective rate is lr x muon-lr-scale.
            // Showing 3.4e-5 while the optimizer used 2.2e-3 was a quietly
            // misleading tile.
            {
              k: 'lr',
              v: lr ? (lrScale > 1 ? `${(lr * lrScale).toExponential(2)}` : lr.toExponential(2)) : '—',
            },
            {
              k: 'stepTime',
              v: stepMs ? `${formatDecimal(stepMs / 1000, 1)}s` : '—',
            },
            {
              k: 'vram',
              v:
                vramTotalMb && vramUsedMb
                  ? `${Math.round(vramUsedMb / 1024)}/${Math.round(vramTotalMb / 1024)} GB`
                  : '—',
              warn: !!vramTotalMb && !!vramUsedMb && vramUsedMb > vramTotalMb - 512,
            },
          ]}
        />
      )}
      {jobKind === 'mm3-train-lm' && liveRun && (
        <Mm3CheckpointLadder datasetId={datasetId} run={liveRun} reloadKey={reloadKey} />
      )}
      {jobKind === 'mm3-train-lm' && chartPoints && chartPoints.length > 1 && (
        <div className="mt-3">
          {/* Same chart as YuE2's: loss, held-out loss, grad norm and
              learning rate on a step axis, checkpoint markers from the
              milestones. The target line is drawn only when the run is
              stopping on one. */}
          <Yue2SplitChart
            mode="mm3"
            points={chartPoints}
            milestones={chartMilestones}
            evals={chartEvals}
            target={chartTarget}
            vramMb={chartVramMb}
            totalSteps={totalSteps}
            options={chartOptions}
          />
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[10px] tabular-nums text-zinc-500">
            {lossRate !== null && (
              <span>
                {t('trainingStudio.mm3.lossRate', 'loss rate')} {lossRate.toFixed(5)}/step
              </span>
            )}
            {elapsedMs !== null && (
              <span>
                {t('trainingStudio.mm3.elapsed', 'elapsed')} {formatDurationMs(elapsedMs)}
              </span>
            )}
          </div>
        </div>
      )}
      <LogTail lines={logLines} open={showLog} onToggle={onShowLog} />
    </div>
  );
};
