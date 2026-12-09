import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Toggle } from '@/components/shared/controls/Toggle';
import { averageSpectrum, FULL_SCALE_POWER, type AverageSpectrum } from './averageSpectrum';
import type { AbEngine } from './useAbEngine';

const MIN_HZ = 20;
const MAX_HZ = 20_000;
const MIN_DB = -100;
const HEIGHT = 236;
const LEFT = 47;
const TOP = 25;
const BOTTOM = HEIGHT - 27;
const FREQUENCIES = [20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000];
const LEVELS = [0, -20, -40, -60, -80, -100];

const yAt = (db: number) => TOP + (BOTTOM - TOP) * Math.min(1, Math.max(0, db / MIN_DB));

function plot(values: Float32Array, binHz: number, xAt: (hz: number) => number): string {
  const start = Math.ceil(MIN_HZ / binHz);
  const end = Math.min(values.length - 1, Math.floor(MAX_HZ / binHz));
  const points: string[] = [];
  for (let bin = start; bin <= end; bin++) {
    points.push(`${xAt(bin * binHz).toFixed(2)},${yAt(values[bin]).toFixed(2)}`);
  }
  return points.join(' ');
}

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
        const spectrum = buffer ? await averageSpectrum(buffer, signal) : null;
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

const FULL_SCALE_DB = 10 * Math.log10(FULL_SCALE_POWER);

interface Props {
  a: { id: string; label: string };
  b: { id: string; label: string };
  loadBuffer: AbEngine['loadBuffer'];
  getAnalyser: AbEngine['getAnalyser'];
  isPlaying: boolean;
  activeId: string | null;
}

export function CompareSpectrum({ a, b, loadBuffer, getAnalyser, isPlaying, activeId }: Props) {
  const { t } = useTranslation();
  const [peakHold, setPeakHold] = useState(false);
  const [mode, setMode] = useState<'average' | 'live'>('average');
  const live = mode === 'live';
  const liveRef = useRef<SVGPolylineElement>(null);
  const livePeakRef = useRef<SVGPolylineElement>(null);
  const analyserRef = useRef(getAnalyser);
  analyserRef.current = getAnalyser;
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
  const xAt = useCallback(
    (hz: number) => LEFT + (right - LEFT) * Math.log(hz / MIN_HZ) / Math.log(MAX_HZ / MIN_HZ),
    [right],
  );
  // Live RTA: write polyline points straight to the DOM each frame (no React
  // re-render); the loop only runs while Live is shown and audio is playing.
  useEffect(() => {
    const analyser = analyserRef.current();
    if (!live || !isPlaying || !analyser) return;
    const bins = new Float32Array(analyser.frequencyBinCount);
    const peaks = new Float32Array(bins.length).fill(-Infinity);
    const binHz = analyser.context.sampleRate / analyser.fftSize;
    let frame = 0;
    const draw = () => {
      analyser.getFloatFrequencyData(bins);
      for (let i = 0; i < bins.length; i++) {
        bins[i] -= FULL_SCALE_DB; // same dBFS reference as the average
        if (bins[i] > peaks[i]) peaks[i] = bins[i];
      }
      liveRef.current?.setAttribute('points', plot(bins, binHz, xAt));
      livePeakRef.current?.setAttribute('points', plot(peaks, binHz, xAt));
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [live, isPlaying, xAt]);
  const labels = width < 440 ? [20, 100, 1_000, 5_000, 20_000] : FREQUENCIES;
  const traces = [
    { slot: 'A', label: a.label, result: resultA, color: 'text-pink-600 dark:text-pink-400' },
    { slot: 'B', label: b.label, result: resultB, color: 'text-sky-700 dark:text-sky-400' },
  ];

  const liveColor = traces.find(tr => (tr.slot === 'A' ? a.id : b.id) === activeId)?.color ?? 'text-zinc-700 dark:text-zinc-300';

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
      <svg ref={graphRef} viewBox={`0 0 ${width} ${HEIGHT}`} className="mx-auto mt-1 block h-[236px] w-full max-w-4xl" role="img"
        aria-label={t('compare.spectrumGraph', 'Average spectrum of A and B in dBFS, 20 Hz to 20 kHz')}
      >
        <g className="stroke-zinc-200 dark:stroke-zinc-700">
          {FREQUENCIES.map(hz => <line key={hz} x1={xAt(hz)} x2={xAt(hz)} y1={TOP} y2={BOTTOM} />)}
          {LEVELS.map(db => <line key={db} x1={LEFT} x2={right} y1={yAt(db)} y2={yAt(db)} />)}
        </g>
        <g className="fill-zinc-500 font-mono text-xs dark:fill-zinc-400">
          <text x={LEFT - 6} y={14} textAnchor="end">dBFS</text>
          {LEVELS.map(db => <text key={db} x={LEFT - 6} y={yAt(db) + 5} textAnchor="end">{db}</text>)}
          {labels.map(hz => (
            <text key={hz} x={xAt(hz)} y={HEIGHT - 8} textAnchor="middle">
              {hz < 1000 ? hz : `${hz / 1000}k`}
            </text>
          ))}
          <text x={LEFT - 20} y={HEIGHT - 8} textAnchor="end">Hz</text>
        </g>
        {traces.map(({ slot, color, result }) => {
          const spectrum = result?.spectrum;
          if (!spectrum) return null;
          // Live: the audible take is drawn live, so its average steps back
          // and the silent side's average stays faint for reference.
          const playing = live && (slot === 'A' ? a.id : b.id) === activeId;
          if (playing && isPlaying) return null;
          return (
            <g key={slot} className={color} fill="none" stroke="currentColor" opacity={live ? 0.3 : 1}>
              <polyline points={plot(spectrum.averageDb, spectrum.binHz, xAt)} strokeWidth={2} />
              {peakHold && (
                <polyline points={plot(spectrum.peakDb, spectrum.binHz, xAt)} strokeWidth={1.5} strokeDasharray="4 3" opacity={0.7} />
              )}
            </g>
          );
        })}
        {live && (
          <g className={liveColor} fill="none" stroke="currentColor">
            <polyline ref={liveRef} strokeWidth={2} />
            {peakHold && <polyline ref={livePeakRef} strokeWidth={1.5} strokeDasharray="4 3" opacity={0.7} />}
          </g>
        )}
      </svg>
      {live && !isPlaying && (
        <p className="text-xs text-zinc-500">{t('compare.liveIdle', 'Press play to see the live spectrum.')}</p>
      )}
    </section>
  );
}
