// TrainingChart.tsx — the live training curve
//
// Dependency-free inline SVG: the studio ships no charting library and one is
// not worth 40 kB.
//
// ONE AXIS PER METRIC (2026-09-21). Everything used to share a single y-range
// taken from the loss, which is why the learning rate could not be drawn at all
// — 1.5e-4 and 5.0 on one scale is a flat line against the floor — and why a
// second loss component squashed the first. Each metric now carries its own
// scale and its own colour-matched tick column in the gutter, the way a run
// viewer does it: the shape of every curve is readable at once, and only values
// on the SAME axis are comparable by height. The legend is the control: click a
// metric to drop it and its axis out of the layout.
//
// Every metric draws twice — the raw samples faint, and a trailing mean over
// them solid. On a rectified-flow run the per-step loss is dominated by the
// random timestep draw (measured corr(t, loss) = -0.52 on a YuE2 NAR run), so
// the raw layer is texture and the trend is the line to read.
//
// Two coordinate systems, deliberately:
//  • The lines live in a 100×100 viewBox stretched to the plot box
//    (preserveAspectRatio="none"), so strokes carry vector-effect
//    ="non-scaling-stroke" to stay hairlines regardless of the stretch.
//  • Every label and dot is an absolutely-positioned HTML element. Text inside
//    that viewBox would be squashed horizontally and circles would come out as
//    ellipses; 0–100 in viewBox units is exactly 0–100 % of the box, so the two
//    systems line up for free.
//
// Colours are explicit hex rather than Tailwind utilities: a series, its trend,
// its axis ticks and its legend swatch must be the same colour, and that is one
// value in one place. They are picked to read on both themes.
//
// HOVER: moving the mouse over the plot snaps a vertical cursor to the nearest
// sample and reads EVERY visible metric there, plus the step/epoch and the time
// from the start of the run. Elapsed comes from the server clock on live runs
// (TrainStepPoint.elapsedMs) and from the summed per-epoch `ms` on finished
// runs, whose logs keep only the epoch series.

import React, { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AXIS_W, TICKS, VB, fmtVal } from '@/components/training-studio/lib/chartPrimitives';
import { CHART_MARKS } from '@/components/training-studio/lib/chartColors';
import { clamp01 } from '@/utils/format/clamp';
import { formatDecimal } from '@/utils/format/format';
import {
  buildChartMetrics,
  type ChartConfig,
  type ChartEpochPoint,
  type ChartMilestone,
  type ChartStepPoint,
  type Metric,
} from '@/components/training-studio/lib/trainingChartMetrics';
import { buildChartHover } from '@/components/training-studio/lib/trainingChartHover';
import { buildChartScales } from '@/components/training-studio/lib/trainingChartScales';
import { TrainingChartLegend } from '@/components/training-studio/parts/TrainingChartLegend';

export type { ChartMilestone, ChartStepPoint } from '@/components/training-studio/lib/trainingChartMetrics';

interface Props {
  epochs: ChartEpochPoint[];
  /** Per-step metrics — the noise layer and everything derived from it. Omitted
   *  on the done-state cards, which only have the epoch series persisted. */
  steps?: ChartStepPoint[];
  milestones?: ChartMilestone[];
  /** Target loss; <= 0 hides the target line. Drawn against the loss axis. */
  target: number;
  /** Held-out loss, in the SAME fractional-epoch x domain as the other series.
   *  Sparse by nature (one point per eval), and the only line here that can
   *  distinguish learning from memorising — a training loss on a random crop
   *  cannot. */
  evals?: Array<{ ep: number; loss: number }>;
  /** Epoch cap, for the x-axis caption. 0 = unknown. */
  maxEpochs?: number;
  /** Start of the x domain (a resumed run's first step); 0 = from the start. */
  xMin?: number;
  /** AR KL stop target; > 0 draws it on the ar_kl axis, beside the stop
   *  reading (`klStop` on the steps) that is compared against it. */
  klTarget?: number;
  klStopLabel?: string;
  config?: ChartConfig;
}

export const TrainingChart: React.FC<Props> = ({
  epochs,
  steps = [],
  milestones = [],
  target,
  maxEpochs = 0,
  evals = [],
  klTarget = 0,
  klStopLabel,
  xMin = 0,
  config,
}) => {
  const { t } = useTranslation();
  /** Cursor position as a fraction of the plot width, null when not hovering. */
  const [hoverFrac, setHoverFrac] = useState<number | null>(null);
  /** Metrics the user has toggled away from their default visibility. */
  const [flipped, setFlipped] = useState<Record<string, boolean>>({});
  const [showMore, setShowMore] = useState(false);

  const epochPts = epochs.filter((e) => Number.isFinite(e.loss));
  // A step without a loss still carries a gradient norm and a step time (the
  // YuE2 decoder-only phase after the planner freezes): keep it, each series
  // filters its own values.
  const stepPts = steps.filter((s) =>
    config
      ? Number.isFinite(s.ep) &&
        Object.entries(s).some(
          ([key, value]) =>
            !['step', 'ep', 'elapsedMs'].includes(key) &&
            typeof value === 'number' &&
            Number.isFinite(value),
        )
      : Number.isFinite(s.loss) ||
        Number.isFinite(s.narMse) ||
        Number.isFinite(s.narRecon) ||
        Number.isFinite(s.gradNorm) ||
        Number.isFinite(s.stepMs),
  );
  const evalPts = evals.filter((e) => Number.isFinite(e.loss));

  // ── the metric table ──────────────────────────────────────────────────
  // Built from what the run actually carries: a trainer that reports no grad
  // norm gets no grad-norm axis rather than an empty one.
  const metrics = useMemo<Metric[]>(() =>
    buildChartMetrics({ epochPts, stepPts, evalPts, config, klStopLabel, t }),
  [epochPts, stepPts, evalPts, t, klStopLabel, config]);

  /** On unless the user said otherwise — `flipped` holds the exceptions, so a
   *  metric that appears mid-run (the first eval, say) arrives at its default. */
  const isOn = (m: Metric): boolean => (flipped[m.key] ? !!m.offByDefault : !m.offByDefault);
  const visible = metrics.filter(isOn);
  const hasTarget = target > 0;

  if (metrics.length === 0) return null;

  // ── x domain, shared by everything ────────────────────────────────────
  // An epoch point sits at its own epoch number, a step point at
  // step/stepsPerEpoch. The run starts at 0, so the gap before the first epoch
  // average is real, not a layout bug.
  const lastEpoch = epochPts.length ? epochPts[epochPts.length - 1].epoch : 0;
  const lastStepEp = stepPts.length ? stepPts[stepPts.length - 1].ep : 0;
  const xMax = Math.max(lastEpoch, lastStepEp, config?.xMax ?? 0, xMin + 1);
  /** No epoch series at all: the step layer is carrying its own step numbers as
   *  x (see the store's epPos fallback), so the axis is steps, not epochs. */
  const stepAxis = epochPts.length === 0 && (stepPts.length > 0 || !!config);
  const xFor = (x: number) => ((x - xMin) / (xMax - xMin)) * VB;

  // ── per-metric scales ─────────────────────────────────────────────────
  const { yIn, valueAt, yAtFrac, line } = buildChartScales({
    metrics,
    target,
    klTarget,
    hasTarget,
    xFor,
  });

  // ── axis gutters ──────────────────────────────────────────────────────
  // Alternating so a four-metric run reads two a side, like the run viewers.
  const axisMetrics = visible.filter((m) => m.key !== 'stopMean' && !m.axis);
  const leftAxes = axisMetrics.filter((_, i) => i % 2 === 0);
  const rightAxes = axisMetrics.filter((_, i) => i % 2 === 1);
  const padL = Math.max(AXIS_W, leftAxes.length * AXIS_W);
  const padR = Math.max(12, rightAxes.length * AXIS_W);

  const ticks = milestones.filter((m) => m.epoch > 0 && m.epoch <= xMax);
  const targetVisible = hasTarget && visible.some((m) => m.key === 'loss' || m.key === 'epochLoss');
  const targetKey = visible.some((m) => m.key === 'epochLoss') ? 'epochLoss' : 'loss';
  const klTargetVisible =
    klTarget > 0 && visible.some((m) => m.key === 'arKl' || m.key === 'klStop');

  // ── hover: snap to the nearest sample and read every visible metric ────
  const hover = buildChartHover({
    hoverFrac,
    visible,
    stepPts,
    epochPts,
    stepAxis,
    xMin,
    xMax,
    xFor,
    t,
  });

  const LABEL = 'absolute text-[10px] tabular-nums pointer-events-none';
  /** x-axis ticks: five evenly spaced positions in the shared domain. */
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => ({ f, v: xMin + f * (xMax - xMin) }));

  return (
    <div className="flex flex-col gap-1.5">
      <div className="relative w-full h-[200px] rounded-lg bg-zinc-100 dark:bg-black/30">
        {/* Axis gutters are padding on the frame; the plot is the box inside it,
            so every series and every tick share one coordinate origin. */}
        <div
          className="absolute inset-y-2 cursor-crosshair"
          style={{ left: padL, right: padR }}
          onMouseMove={(ev) => {
            const r = ev.currentTarget.getBoundingClientRect();
            if (r.width > 0) setHoverFrac(clamp01((ev.clientX - r.left) / r.width));
          }}
          onMouseLeave={() => setHoverFrac(null)}
        >
          <svg
            viewBox={`0 0 ${VB} ${VB}`}
            preserveAspectRatio="none"
            role="img"
            aria-label={t('trainingStudio.chart.aria')}
            className="absolute inset-0 w-full h-full overflow-visible"
          >
            {/* gridlines at the tick levels — one set, shared by every axis */}
            {TICKS.map((f) => (
              <line
                key={f}
                x1={0}
                y1={yAtFrac(f)}
                x2={VB}
                y2={yAtFrac(f)}
                className="text-zinc-400 dark:text-zinc-600"
                stroke="currentColor"
                strokeWidth={0.5}
                strokeOpacity={0.25}
                vectorEffect="non-scaling-stroke"
              />
            ))}

            {/* target loss, on the loss axis */}
            {targetVisible && (
              <line
                x1={0}
                y1={yIn(targetKey, target)}
                x2={VB}
                y2={yIn(targetKey, target)}
                stroke={CHART_MARKS.target}
                strokeWidth={1}
                strokeDasharray="4 3"
                vectorEffect="non-scaling-stroke"
              />
            )}

            {/* AR KL stop target, on the ar_kl axis */}
            {klTargetVisible && (
              <line
                x1={0}
                y1={yIn('arKl', klTarget)}
                x2={VB}
                y2={yIn('arKl', klTarget)}
                stroke={CHART_MARKS.klTarget}
                strokeWidth={1}
                strokeDasharray="2 2"
                vectorEffect="non-scaling-stroke"
              />
            )}

            {/* milestone ticks, along the bottom edge */}
            {config?.markers?.map((m) => (
              <line
                key={`${m.step}-${m.label}`}
                x1={xFor(m.step)}
                x2={xFor(m.step)}
                y1={0}
                y2={VB}
                stroke={CHART_MARKS.marker}
                strokeDasharray="3 3"
                vectorEffect="non-scaling-stroke"
              >
                <title>{m.label}</title>
              </line>
            ))}
            {ticks.map((m) => (
              <line
                key={m.path}
                x1={xFor(m.epoch)}
                y1={VB}
                x2={xFor(m.epoch)}
                y2={VB - 7}
                stroke={CHART_MARKS.milestone}
                strokeWidth={1.5}
                vectorEffect="non-scaling-stroke"
              >
                <title>{`${m.decoderOnly ? 'decoder loss ' : ''}${m.loss.toFixed(m.decoderOnly ? 4 : 2)} · #${m.epoch}`}</title>
              </line>
            ))}

            {visible.map((m) => (
              <g key={m.key}>
                {m.raw.length >= 2 && m.raw !== m.trend && (
                  <polyline
                    points={line(m.key, m.raw)}
                    fill="none"
                    stroke={m.colour}
                    strokeWidth={0.9}
                    strokeOpacity={0.5}
                    strokeLinejoin="round"
                    vectorEffect="non-scaling-stroke"
                  />
                )}
                {m.trend.length >= 2 && (
                  <polyline
                    points={line(m.key, m.trend)}
                    fill="none"
                    stroke={m.trendColour}
                    strokeWidth={1.8}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    {...(m.dashed ? { strokeDasharray: '5 3' } : {})}
                    vectorEffect="non-scaling-stroke"
                  />
                )}
              </g>
            ))}

            {/* hover cursor — a vertical hairline snapped to the nearest sample */}
            {hover && (
              <line
                x1={hover.x}
                y1={0}
                x2={hover.x}
                y2={VB}
                className="text-zinc-500 dark:text-zinc-400"
                stroke="currentColor"
                strokeWidth={1}
                strokeOpacity={0.8}
                vectorEffect="non-scaling-stroke"
              />
            )}
          </svg>

          {/* sample dots — HTML so they stay round under the stretched viewBox */}
          {visible
            .filter((m) => m.dots)
            .flatMap((m) =>
              m.raw.map((p, i) => (
                <span
                  key={`${m.key}-${i}`}
                  className="absolute w-[3px] h-[3px] -ml-[1.5px] -mt-[1.5px] rounded-full pointer-events-none"
                  style={{
                    left: `${xFor(p.x)}%`,
                    top: `${yIn(m.key, p.v)}%`,
                    background: m.trendColour,
                  }}
                />
              )),
            )}

          {/* hover tooltip. Flips to the left of the cursor past the 55 % mark
              so it never runs off the right edge. */}
          {hover && (
            <div
              className="absolute top-1 z-10 rounded-md border border-zinc-300 dark:border-white/10 bg-white/95 dark:bg-zinc-900/95 px-2 py-1.5 text-[10px] leading-4 tabular-nums text-zinc-700 dark:text-zinc-200 shadow-sm pointer-events-none whitespace-nowrap"
              style={
                hover.x > 55 ? { right: `${100 - hover.x + 1}%` } : { left: `${hover.x + 1}%` }
              }
            >
              {hover.head && (
                <div className="font-semibold text-zinc-800 dark:text-zinc-100">{hover.head}</div>
              )}
              {hover.rows.map((r) => (
                <div key={r.label} className="flex items-center gap-1.5">
                  <span
                    className="w-2 h-2 rounded-[2px] flex-shrink-0"
                    style={{ background: r.colour }}
                  />
                  <span className="flex-1">{r.label}</span>
                  <span className="font-semibold">{r.value}</span>
                </div>
              ))}
              {hover.foot.map((f) => (
                <div key={f} className="text-zinc-500">
                  {f}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Axis tick columns, colour-matched to their series. They live in a box
            with the plot's own vertical inset, so a tick's `top: y%` is the same
            y the line is drawn at — mixing frame % with plot % puts every label
            a few px off its own gridline. */}
        <div className="absolute inset-y-2 left-0 right-0 pointer-events-none">
          {leftAxes.map((m, col) =>
            TICKS.map((f) => (
              <span
                key={`${m.key}-${f}`}
                className={`${LABEL} -translate-y-1/2 text-right`}
                style={{
                  left: col * AXIS_W,
                  width: AXIS_W - 6,
                  top: `${yAtFrac(f)}%`,
                  color: m.trendColour,
                }}
              >
                {fmtVal(valueAt(m.key, f))}
              </span>
            )),
          )}
          {rightAxes.map((m, col) =>
            TICKS.map((f) => (
              <span
                key={`${m.key}-${f}`}
                className={`${LABEL} -translate-y-1/2`}
                style={{
                  right: col * AXIS_W,
                  width: AXIS_W - 6,
                  top: `${yAtFrac(f)}%`,
                  color: m.trendColour,
                }}
              >
                {fmtVal(valueAt(m.key, f))}
              </span>
            )),
          )}
        </div>

        {/* target, on the same edge as the loss axis it belongs to */}
        {targetVisible && (
          <div className="absolute inset-y-2 left-0 right-0 pointer-events-none">
            <span
              className={`${LABEL} right-1 -translate-y-1/2 font-semibold`}
              style={{
                top: `${Math.min(96, Math.max(4, yIn(targetKey, target)))}%`,
                color: CHART_MARKS.target,
              }}
            >
              {formatDecimal(target, 2)}
            </span>
          </div>
        )}
      </div>

      {/* x-axis ticks — the run's own units, under the plot */}
      <div className="relative h-3" style={{ marginLeft: padL, marginRight: padR }}>
        {xTicks.map(({ f, v }) => (
          <span
            key={f}
            className={`${LABEL} -translate-x-1/2 text-zinc-500`}
            style={{ left: `${f * 100}%` }}
          >
            {stepAxis || !maxEpochs ? Math.round(v) : v.toFixed(v < 10 ? 1 : 0)}
          </span>
        ))}
      </div>

      {/* legend — and the visibility control. A metric the run reports but the
          user does not want is one click away, which is the only way a card
          this size can offer six series honestly. */}
      <TrainingChartLegend
        metrics={metrics}
        config={config}
        showMore={showMore}
        setShowMore={setShowMore}
        setFlipped={setFlipped}
        isOn={isOn}
        targetVisible={targetVisible}
        klTargetVisible={klTargetVisible}
        klTarget={klTarget}
        ticksCount={ticks.length}
        stepAxis={stepAxis}
        lastStepEp={lastStepEp}
        lastEpoch={lastEpoch}
        maxEpochs={maxEpochs}
        t={t}
      />
    </div>
  );
};
