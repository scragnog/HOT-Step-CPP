// mm3RunView.ts — everything the MM3 card derives from a running job: the time
// left, the loss reading its charts and tiles show, and the target-loss ETA.
//
// Split out of `Mm3TrainCard.tsx`. It is a function of its arguments, not a
// hook, because none of it is state: the card reads the series off the store
// and hands them here, which also makes the arithmetic callable from a test.

import type { Mm3Status } from '@/services/training/mm3-types';
import type { TrainStepPoint, TrainingPreviewRow } from '@/stores/training/types';
import {
  previewsFromRows,
  trainingRunEta,
  type TrainingRunEta,
} from '@/components/training-studio/lib/trainingRunEta';
import { lossDescentRate, lossTargetEta } from '@/components/training-studio/lib/trainingTargetEta';
import type { FormState } from './mm3FormState';

export interface Mm3RunViewInput {
  form: FormState | null;
  status: Mm3Status | null;
  /** The active job's kind and status; both absent when nothing is running. */
  jobKind?: string;
  jobStatus?: string;
  /** Its step cap. */
  totalSteps: number;
  stepSeries: readonly TrainStepPoint[];
  evalSeries: readonly { step: number; loss: number }[];
  previews: readonly TrainingPreviewRow[];
  /** Target loss of the running job; 0 = auto-stop disabled. */
  targetLoss: number;
  /** The rungs picked for previews, when that leaves some out. */
  rungPick: number[] | null;
  /** Whether the active job is this card's (an MM3 LM run). */
  mine: boolean;
}

export interface Mm3RunView {
  /** Time left, including the checkpoint previews still to come. */
  eta: TrainingRunEta | null;
  /** Trailing mean over the last full pass: the number the loss tile shows. */
  smoothLoss: number | undefined;
  /** Descent per reading of the stopping metric; null until it can be trusted. */
  descent: number | null;
  /** How many steps one reading of that metric covers (1 for training loss). */
  stepsPerReading: number;
  stopReading: number | undefined;
  /** True when the job has a loss target at all. */
  stopLossLive: boolean;
  targetEtaText: string | null;
}

export function mm3RunView(i: Mm3RunViewInput): Mm3RunView {
  const { form, status, stepSeries } = i;

  // Time left: steps at the run's mean step time plus the previews still to come.
  const eta =
    i.jobKind === 'mm3-train-lm' && i.jobStatus === 'running' && stepSeries.length > 0
      ? (() => {
          const ms = stepSeries.map((p) => p.stepMs).filter((v): v is number => !!v && v > 0);
          return trainingRunEta({
            step: stepSeries[stepSeries.length - 1].step,
            totalSteps: i.totalSteps,
            msPerStep: ms.length ? ms.reduce((a, b) => a + b, 0) / ms.length : null,
            everySteps: form?.previewEverySteps ?? 0,
            rungs: i.rungPick ?? undefined,
            previews: previewsFromRows([...i.previews]),
          });
        })()
      : null;

  // Loss-target readings, from the same series the chart draws. Train loss: the
  // trailing mean over `targetLossEpochs` passes of the songs (approximate: the
  // trainer's own window is the one that stops the run). Held-out loss: the
  // last evaluation.
  const stopLossLive = i.mine && i.targetLoss > 0;
  const win = Math.max(1, (form?.targetLossEpochs ?? 5) * Math.max(1, status?.codes ?? 1));
  // The loss tile reads this trailing mean, not the last step: one step is one
  // song's crop and swings more than a whole run's progress. Partial window
  // until the run has `win` steps.
  const lossTail = stepSeries.slice(-win);
  const smoothLoss = lossTail.length
    ? lossTail.reduce((a, p) => a + p.loss, 0) / lossTail.length
    : undefined;
  const lossMeans = (() => {
    const out: number[] = [];
    let sum = 0;
    stepSeries.forEach((p, idx) => {
      sum += p.loss;
      if (idx >= win) sum -= stepSeries[idx - win].loss;
      if (idx >= win - 1) out.push(sum / win);
    });
    return out;
  })();
  const evalLosses = i.evalSeries.map((e) => e.loss);
  const stopMeans = form?.targetLossMetric === 'eval' ? evalLosses : lossMeans;
  const stopReading = stopMeans.at(-1);
  const stepsPerReading = form?.targetLossMetric === 'eval' ? Math.max(1, form.evalEvery) : 1;
  const stepMsList = stepSeries
    .map((p) => p.stepMs)
    .filter((v): v is number => !!v && v > 0)
    .slice(-20);
  const paceMs = stepMsList.length ? stepMsList.reduce((a, b) => a + b, 0) / stepMsList.length : 0;
  const lastStep = stepSeries.at(-1)?.step ?? 0;
  const descent = lossDescentRate(stopMeans);
  const targetEtaText =
    stopLossLive && i.jobStatus === 'running' && paceMs > 0
      ? lossTargetEta({
          current: stopReading,
          rate: descent === null ? null : descent / stepsPerReading,
          target: i.targetLoss,
          remaining: Math.max(0, i.totalSteps - lastStep),
          paceMs,
          capMs: eta?.ms ?? 0,
        })
      : null;

  return { eta, smoothLoss, descent, stepsPerReading, stopReading, stopLossLive, targetEtaText };
}
