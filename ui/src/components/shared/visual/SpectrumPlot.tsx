// SpectrumPlot.tsx — the shared grid and live trace for spectrum graphs.

import { useEffect, useMemo, useRef } from 'react';
import {
  BOTTOM,
  FREQUENCIES,
  FULL_SCALE_DB,
  HEIGHT,
  LEFT,
  LEVELS,
  TOP,
  octaveSmoother,
  plot,
  yAt,
} from './spectrumPlot';

export function LiveTrace({
  id,
  getAnalyser,
  xAt,
  color,
  peakHold,
}: {
  id: string;
  getAnalyser: (id: string) => AnalyserNode | null;
  xAt: (hz: number) => number;
  color: string;
  peakHold: boolean;
}) {
  const line = useRef<SVGPolylineElement>(null);
  const peakLine = useRef<SVGPolylineElement>(null);
  const [bins, smooth, peaks] = useMemo(() => {
    const size = 4096; // One-sided spectrum of the 8192-point FFT.
    return [
      new Float32Array(size),
      octaveSmoother(size),
      new Float32Array(size).fill(-Infinity),
    ] as const;
  }, []);
  useEffect(() => {
    let frame = 0;
    const draw = () => {
      const analyser = getAnalyser(id);
      if (analyser) {
        const binHz = analyser.context.sampleRate / analyser.fftSize;
        analyser.getFloatFrequencyData(bins);
        for (let i = 0; i < bins.length; i++) bins[i] -= FULL_SCALE_DB;
        const values = smooth(bins);
        for (let i = 0; i < values.length; i++) peaks[i] = Math.max(peaks[i], values[i]);
        line.current?.setAttribute('points', plot(values, binHz, xAt));
        peakLine.current?.setAttribute('points', plot(peaks, binHz, xAt));
      } else {
        line.current?.removeAttribute('points');
        peakLine.current?.removeAttribute('points');
      }
      frame = requestAnimationFrame(draw);
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [id, getAnalyser, xAt, bins, smooth, peaks]);

  return (
    <g className={color} fill="none" stroke="currentColor">
      <polyline ref={line} strokeWidth={2} />
      {peakHold && (
        <polyline ref={peakLine} strokeWidth={1.5} strokeDasharray="4 3" opacity={0.7} />
      )}
    </g>
  );
}

export function SpectrumGrid({
  xAt,
  right,
  labels,
}: {
  xAt: (hz: number) => number;
  right: number;
  labels: number[];
}) {
  return (
    <>
      <g className="stroke-zinc-200 dark:stroke-zinc-700">
        {FREQUENCIES.map((hz) => (
          <line key={hz} x1={xAt(hz)} x2={xAt(hz)} y1={TOP} y2={BOTTOM} />
        ))}
        {LEVELS.map((db) => (
          <line key={db} x1={LEFT} x2={right} y1={yAt(db)} y2={yAt(db)} />
        ))}
      </g>
      <g className="fill-zinc-500 font-mono text-xs dark:fill-zinc-400">
        <text x={LEFT - 6} y={14} textAnchor="end">
          dBFS
        </text>
        {LEVELS.map((db) => (
          <text key={db} x={LEFT - 6} y={yAt(db) + 5} textAnchor="end">
            {db}
          </text>
        ))}
        {labels.map((hz) => (
          <text key={hz} x={xAt(hz)} y={HEIGHT - 8} textAnchor="middle">
            {hz < 1000 ? hz : `${hz / 1000}k`}
          </text>
        ))}
        <text x={LEFT - 20} y={HEIGHT - 8} textAnchor="end">
          Hz
        </text>
      </g>
    </>
  );
}
