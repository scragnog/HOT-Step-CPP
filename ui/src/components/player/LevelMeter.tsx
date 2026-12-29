/**
 * Small peak / RMS readout in dBFS for the track that is playing.
 *
 * Reads a side AnalyserNode hung off the shared audio graph's tap, so it only
 * listens: nothing is routed through it and the audio is untouched. Updates at
 * most once per animation frame, and only while playing.
 */
import { useEffect, useRef } from 'react';
import { pitchTapNode } from '../../audio/pitchShift';
import { levelDb, LEVEL_FLOOR_DB } from './levelDb';

const FFT_SIZE = 2048;

const fmt = (db: number): string => (db <= LEVEL_FLOOR_DB ? '-inf' : db.toFixed(1));

export function LevelMeter({ playing }: { playing: boolean }) {
  const peakRef = useRef<HTMLSpanElement>(null);
  const rmsRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const show = (peak: string, rms: string) => {
      if (peakRef.current) peakRef.current.textContent = peak;
      if (rmsRef.current) rmsRef.current.textContent = rms;
    };
    const tap = playing ? pitchTapNode() : null;
    if (!tap) { show('-inf', '-inf'); return; }

    const analyser = tap.context.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    tap.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    let raf = 0;
    const frame = () => {
      analyser.getFloatTimeDomainData(buf);
      const { peakDb, rmsDb } = levelDb(buf);
      show(fmt(peakDb), fmt(rmsDb));
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      try { tap.disconnect(analyser); } catch { /* already disconnected */ }
    };
  }, [playing]);

  return (
    <div className="flex items-center gap-3 text-[11px] font-mono tabular-nums text-zinc-500" title="Output level, dBFS">
      <span>Peak <span ref={peakRef} className="text-zinc-300">-inf</span></span>
      <span>RMS <span ref={rmsRef} className="text-zinc-300">-inf</span></span>
      <span>dBFS</span>
    </div>
  );
}
