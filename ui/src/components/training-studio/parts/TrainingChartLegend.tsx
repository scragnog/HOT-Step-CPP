import React, { type Dispatch, type SetStateAction } from 'react';
import type { TFunction } from 'i18next';
import { CHART_MARKS } from '@/components/training-studio/lib/chartColors';
import type { ChartConfig, Metric } from '@/components/training-studio/lib/trainingChartMetrics';

interface Props {
  metrics: Metric[];
  config?: ChartConfig;
  showMore: boolean;
  setShowMore: Dispatch<SetStateAction<boolean>>;
  setFlipped: Dispatch<SetStateAction<Record<string, boolean>>>;
  isOn: (m: Metric) => boolean;
  targetVisible: boolean;
  klTargetVisible: boolean;
  klTarget: number;
  ticksCount: number;
  stepAxis: boolean;
  lastStepEp: number;
  lastEpoch: number;
  maxEpochs: number;
  t: TFunction;
}

export function TrainingChartLegend({
  metrics,
  config,
  showMore,
  setShowMore,
  setFlipped,
  isOn,
  targetVisible,
  klTargetVisible,
  klTarget,
  ticksCount,
  stepAxis,
  lastStepEp,
  lastEpoch,
  maxEpochs,
  t,
}: Props): React.ReactElement {
  return (
    <div className="flex items-center gap-x-3 gap-y-1 flex-wrap text-[10px] text-zinc-500">
      {config?.more?.length ? (
        <button type="button" aria-expanded={showMore} onClick={() => setShowMore((v) => !v)}>
          {t('trainingStudio.chart.more', 'More')}
        </button>
      ) : null}
      {metrics
        .filter((m) => showMore || !config?.more?.includes(m.key))
        .map((m) => {
          const on = isOn(m);
          return (
            <button
              key={m.key}
              type="button"
              onClick={() => setFlipped((f) => ({ ...f, [m.key]: !f[m.key] }))}
              className={`flex items-center gap-1 rounded px-1 -mx-1 hover:bg-black/5 dark:hover:bg-white/10 transition-colors ${on ? '' : 'opacity-40'}`}
              data-tooltip={
                config?.tooltips?.[m.key] ??
                t('trainingStudio.chart.toggle', 'Show or hide this series')
              }
            >
              <span
                className="w-2.5 h-2.5 rounded-[2px] border"
                style={{
                  borderColor: m.trendColour,
                  background: on ? m.trendColour : 'transparent',
                }}
              />
              {m.label}
            </button>
          );
        })}
      {targetVisible && (
        <span className="flex items-center gap-1">
          <span
            className="w-3 border-t border-dashed"
            style={{ borderColor: CHART_MARKS.target }}
          />
          {t('trainingStudio.chart.legendTarget')}
        </span>
      )}
      {klTargetVisible && (
        <span className="flex items-center gap-1">
          <span
            className="w-3 border-t border-dotted"
            style={{ borderColor: CHART_MARKS.klTarget }}
          />
          {t('trainingStudio.chart.legendKlTarget', {
            value: klTarget,
            defaultValue: 'KL target {{value}}',
          })}
        </span>
      )}
      {ticksCount > 0 && (
        <span className="flex items-center gap-1">
          <span className="w-px h-2" style={{ background: CHART_MARKS.milestone }} />
          {t('trainingStudio.chart.legendMilestone')}
        </span>
      )}
      {config?.markers?.map((m) => (
        <span key={`${m.step}-${m.label}`} className="text-amber-700 dark:text-amber-300">
          {m.label}: {m.step}
        </span>
      ))}
      <span className="ml-auto tabular-nums">
        {stepAxis
          ? t('trainingStudio.chart.stepAxis', {
              step: lastStepEp,
              defaultValue: 'step {{step}}',
            })
          : maxEpochs > 0
            ? t('trainingStudio.chart.epochAxis', { epoch: lastEpoch, total: maxEpochs })
            : t('trainingStudio.chart.epochAxisOpen', { epoch: lastEpoch })}
      </span>
    </div>
  );
}
