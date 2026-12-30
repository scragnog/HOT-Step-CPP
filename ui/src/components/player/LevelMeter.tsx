import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { pitchTapNode } from '../../audio/pitchShift';
import { createStereoAnalysers, levelDb, LevelDisplay, LEVEL_FLOOR_DB } from './levelDb';

const fmt = (db: number) => db <= LEVEL_FLOOR_DB ? '-inf' : db.toFixed(1);

export function LevelMeter({ playing }: { playing: boolean }) {
  const { t } = useTranslation();
  const leftRef = useRef<HTMLSpanElement>(null);
  const rightRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const show = (ref: typeof leftRef, peak: number, rms: number) => {
      if (ref.current) ref.current.textContent = `${fmt(peak)} / ${fmt(rms)}`;
    };
    if (!playing) {
      show(leftRef, LEVEL_FLOOR_DB, LEVEL_FLOOR_DB);
      show(rightRef, LEVEL_FLOOR_DB, LEVEL_FLOOR_DB);
      return;
    }
    let graph: ReturnType<typeof createStereoAnalysers> | undefined;
    let left: Float32Array<ArrayBuffer> | undefined;
    let right: Float32Array<ArrayBuffer> | undefined;
    const leftDisplay = new LevelDisplay();
    const rightDisplay = new LevelDisplay();
    let raf = 0;
    const frame = (time: number) => {
      if (!graph) {
        const tap = pitchTapNode();
        if (tap) {
          graph = createStereoAnalysers(tap);
          left = new Float32Array(graph.left.fftSize);
          right = new Float32Array(graph.right.fftSize);
        }
      }
      if (graph && left && right) {
        graph.left.getFloatTimeDomainData(left);
        graph.right.getFloatTimeDomainData(right);
        const l = leftDisplay.add(time, levelDb(left));
        const r = rightDisplay.add(time, levelDb(right));
        if (l) show(leftRef, l.peakDb, l.rmsDb);
        if (r) show(rightRef, r.peakDb, r.rmsDb);
      }
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); graph?.disconnect(); leftDisplay.reset(); rightDisplay.reset(); };
  }, [playing]);

  return <div className="flex flex-wrap items-center gap-x-3 text-[11px] font-mono tabular-nums text-zinc-500"
    title={t('player.levelMeter.title', 'Output level, dBFS')}>
    <span>{t('player.levelMeter.peakRms', 'Peak / RMS')}</span>
    <span>L <span ref={leftRef} className="text-zinc-700 dark:text-zinc-300">-inf / -inf</span></span>
    <span>R <span ref={rightRef} className="text-zinc-700 dark:text-zinc-300">-inf / -inf</span></span>
    <span>dBFS</span>
  </div>;
}
