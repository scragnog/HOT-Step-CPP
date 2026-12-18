import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { LiveTrace, SpectrumGrid } from '@/components/shared/visual/SpectrumPlot';
import {
  HEIGHT,
  LEFT,
  hzToX,
  octaveSmoother,
  plot,
  spectrumLabels,
} from '@/components/shared/visual/spectrumPlot';
import { usePersistedState } from '@/hooks/usePersistedState';
import { averageSpectrum, type AverageSpectrum } from './averageSpectrum';
import type { AbEngine } from './useAbEngine';

type Result = {
  id: string;
  spectrum: AverageSpectrum | null;
};

function useSpectrum(id: string, loadBuffer: AbEngine['loadBuffer']) {
  const [result, setResult] = useState<Result | null>(null);
  useEffect(() => {
    const request = new AbortController();
    const { signal } = request;
    async function analyse() {
      try {
        const buffer = await loadBuffer(id);
        const measured = buffer ? await averageSpectrum(buffer, signal) : null;
        const spectrum = measured && {
          binHz: measured.binHz,
          averageDb: octaveSmoother(measured.averageDb.length)(measured.averageDb),
          peakDb: octaveSmoother(measured.peakDb.length)(measured.peakDb),
        };
        if (!signal.aborted) setResult({ id, spectrum });
      } catch {
        if (!signal.aborted) setResult({ id, spectrum: null });
      }
    }
    void analyse();
    return () => request.abort();
  }, [id, loadBuffer]);
  return result?.id === id ? result : null;
}

interface Props {
  a: { id: string; label: string };
  b: { id: string; label: string };
  loadBuffer: AbEngine['loadBuffer'];
  getAnalyser: AbEngine['getAnalyser'];
  isPlaying: boolean;
  modeStorageKey: string;
}

export function CompareSpectrum({ a, b, loadBuffer, getAnalyser, isPlaying, modeStorageKey }: Props) {
  const { t } = useTranslation();
  const [peakHold, setPeakHold] = useState(false);
  const [mode, setMode] = usePersistedState<'average' | 'live'>(modeStorageKey, 'average');
  const live = mode === 'live';
  const graphRef = useRef<SVGSVGElement>(null);
  const [width, setWidth] = useState(640);
  const resultA = useSpectrum(a.id, loadBuffer);
  const resultB = useSpectrum(b.id, loadBuffer);
  useEffect(() => {
    const graph = graphRef.current;
    if (!graph) return;
    const observer = new ResizeObserver(() => setWidth(Math.max(graph.clientWidth, 260)));
    observer.observe(graph);
    return () => observer.disconnect();
  }, []);
  const right = width - 22;
  const xAt = useCallback((hz: number) => hzToX(hz, LEFT, right), [right]);
  const labels = spectrumLabels(width);
  const traces = [
    { slot: 'A', id: a.id, label: a.label, result: resultA, color: 'text-pink-600 dark:text-pink-400' },
    { slot: 'B', id: b.id, label: b.label, result: resultB, color: 'text-sky-700 dark:text-sky-400' },
  ];

  return (
    <section className="shrink-0 rounded-xl border border-zinc-200 bg-white/60 p-3 dark:border-white/5 dark:bg-zinc-900/40">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <h2 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100">
            {live ? t('compare.liveSpectrum', 'Live spectrum') : t('compare.averageSpectrum', 'Average spectrum')}
          </h2>
          <div role="group" aria-label={t('compare.spectrumMode', 'Spectrum mode')} className="flex overflow-hidden rounded-md border border-zinc-300 text-xs dark:border-zinc-700">
            {(['average', 'live'] as const).map(m => (
              <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}
                className={`px-2 py-0.5 ${mode === m ? 'bg-pink-600 text-white' : 'text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800'}`}
              >
                {m === 'average' ? t('compare.spectrumAverage', 'Average') : t('compare.spectrumLive', 'Live')}
              </button>
            ))}
          </div>
        </div>
        <Toggle size="sm" accent="pink" checked={peakHold} onChange={setPeakHold}
          label={t('compare.peakHold', 'Peak hold')}
          info={t('compare.peakHoldInfo', 'Dashed lines show the highest level at each frequency: across the sampled windows (Average) or since playback started (Live).')}
        />
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs" aria-live="polite">
        {traces.map(({ slot, label, result, color }) => (
          <span key={slot} className={color}>
            <strong>{slot}</strong> {label}
            {!result && <span className="text-zinc-500"> · {t('compare.spectrumLoading', 'Analysing…')}</span>}
            {result && !result.spectrum && <span className="text-zinc-500"> · {t('compare.spectrumUnavailable', 'Spectrum unavailable')}</span>}
          </span>
        ))}
      </div>
      <svg ref={graphRef} viewBox={`0 0 ${width} ${HEIGHT}`} className="mx-auto mt-1 block h-[236px] w-full" role="img"
        aria-label={t('compare.spectrumGraph', 'Spectrum of A and B in dBFS, 20 Hz to 20 kHz')}
      >
        <SpectrumGrid xAt={xAt} right={right} labels={labels} />
        {live && isPlaying ? traces.map(({ slot, id, color }) => (
          <LiveTrace key={JSON.stringify([slot, id])} id={id} getAnalyser={getAnalyser}
            xAt={xAt} color={color} peakHold={peakHold} />
        )) : traces.map(({ slot, color, result }) => {
          const spectrum = result?.spectrum;
          if (!spectrum) return null;
          return (
            <g key={slot} className={color} fill="none" stroke="currentColor" opacity={live ? 0.3 : 1}>
              <polyline points={plot(spectrum.averageDb, spectrum.binHz, xAt)} strokeWidth={2} />
              {peakHold && (
                <polyline points={plot(spectrum.peakDb, spectrum.binHz, xAt)} strokeWidth={1.5} strokeDasharray="4 3" opacity={0.7} />
              )}
            </g>
          );
        })}
      </svg>
      {live && !isPlaying && (
        <p className="text-xs text-zinc-500">{t('compare.liveIdle', 'Press play to see the live spectrum.')}</p>
      )}
    </section>
  );
}
