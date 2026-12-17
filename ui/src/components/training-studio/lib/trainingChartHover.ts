import type { TFunction } from 'i18next';
import { fmtElapsed, fmtVal, nearestIndex } from '@/components/training-studio/lib/chartPrimitives';
import type {
  ChartEpochPoint,
  ChartStepPoint,
  Metric,
} from '@/components/training-studio/lib/trainingChartMetrics';

export type Hover = {
  x: number;
  head: string;
  rows: Array<{ label: string; value: string; colour: string }>;
  foot: string[];
} | null;

interface Args {
  hoverFrac: number | null;
  visible: Metric[];
  stepPts: ChartStepPoint[];
  epochPts: ChartEpochPoint[];
  stepAxis: boolean;
  xMin: number;
  xMax: number;
  xFor: (x: number) => number;
  t: TFunction;
}

export function buildChartHover({
  hoverFrac,
  visible,
  stepPts,
  epochPts,
  stepAxis,
  xMin,
  xMax,
  xFor,
  t,
}: Args): Hover {
  // Cumulative epoch wall time, for the elapsed readout when no step carries a
  // server-clock elapsed (finished runs keep only the epoch series).
  const epochCumMs: number[] = [];
  {
    let acc = 0;
    let known = true;
    for (const e of epochPts) {
      if (typeof e.ms === 'number' && Number.isFinite(e.ms)) acc += e.ms;
      else known = false;
      epochCumMs.push(known ? acc : NaN);
    }
  }
  if (hoverFrac === null || !visible.length) return null;

  const xPos = xMin + hoverFrac * (xMax - xMin);
  const rows: Array<{ label: string; value: string; colour: string }> = [];
  let cursorX = xFor(xPos);
  const stIdx =
    stepPts.length >= 2
      ? nearestIndex(
          stepPts.map((s) => s.ep),
          xPos,
        )
      : -1;
  const epIdx =
    epochPts.length >= 2
      ? nearestIndex(
          epochPts.map((e) => e.epoch),
          xPos,
        )
      : -1;
  let head = '';
  if (stIdx >= 0) {
    const s = stepPts[stIdx];
    cursorX = xFor(s.ep);
    head = stepAxis
      ? t('trainingStudio.chart.hoverStepOnly', { step: s.step, defaultValue: 'step {{step}}' })
      : t('trainingStudio.chart.hoverStep', {
          step: s.step,
          epoch: s.ep.toFixed(2),
          defaultValue: 'step {{step}} · epoch {{epoch}}',
        });
  } else if (epIdx >= 0) {
    cursorX = xFor(epochPts[epIdx].epoch);
    head = t('trainingStudio.chart.hoverEpoch', {
      epoch: epochPts[epIdx].epoch,
      defaultValue: 'epoch #{{epoch}}',
    });
  }
  // Every visible metric is read at the cursor, from its own nearest sample —
  // the eval series has six points and the step series thousands, so one
  // shared index would be wrong for all but one of them.
  for (const m of visible) {
    const src = m.raw.length ? m.raw : m.trend;
    const i = nearestIndex(
      src.map((p) => p.x),
      xPos,
    );
    if (i < 0) continue;
    const tr = m.trend.length ? m.trend[Math.min(i, m.trend.length - 1)] : null;
    rows.push({
      label: m.label,
      value:
        m.raw.length && tr && m.raw !== m.trend
          ? `${fmtVal(src[i].v)}  (${fmtVal(tr.v)})`
          : fmtVal(src[i].v),
      colour: m.trendColour,
    });
  }
  const foot: string[] = [];
  const elapsed =
    stIdx >= 0 && typeof stepPts[stIdx].elapsedMs === 'number'
      ? (stepPts[stIdx].elapsedMs as number)
      : epIdx >= 0 && Number.isFinite(epochCumMs[epIdx])
        ? epochCumMs[epIdx]
        : NaN;
  if (Number.isFinite(elapsed)) {
    foot.push(
      t('trainingStudio.chart.hoverElapsed', {
        time: fmtElapsed(elapsed),
        defaultValue: '{{time}} from start',
      }),
    );
  }
  return head || rows.length ? { x: cursorX, head, rows, foot } : null;
}
