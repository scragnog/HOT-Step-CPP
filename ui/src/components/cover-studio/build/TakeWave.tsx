// TakeWave.tsx — a take's waveform, with the playhead and the crop overlay.
//
// It is the only interactive SVG in the build page: a tap or drag seeks (and
// plays), the playhead always shows, and a crop's two ends are marked green
// and red with the trimmed-away parts dimmed. The crop itself is set by the
// buttons under the wave; this draws whatever crop it is handed.

import { useRef } from 'react';
import { clamp, clamp01 } from '@/utils/format/clamp';
import type { TakeCrop } from './yue2BuildModel';
import { CROP_IN, CROP_OUT, CROP_SHADE, PLAYED_DIM } from './takeWaveColors';

/** A take's waveform: the playhead always shows, and a tap or drag seeks (and plays). Crops are set
 *  with the buttons under it. What a crop leaves out is dimmed; green and red mark its ends. */
export function TakeWave({
  peaks,
  from,
  to,
  playhead,
  crop,
  canIn,
  colour,
  onSeek,
}: {
  peaks: number[];
  from: number;
  to: number;
  playhead: number | null;
  crop: TakeCrop | null;
  canIn: boolean;
  colour: string;
  onSeek: (at: number) => void;
}) {
  const scrubbing = useRef(false);
  const span = Math.max(0.1, to - from);
  const x = (t: number) => clamp(((t - from) / span) * 100, 0, 100);
  const at = (clientX: number, box: Element) => {
    const r = box.getBoundingClientRect();
    return from + clamp01((clientX - r.left) / Math.max(1, r.width)) * span;
  };
  const shown = crop ? ([crop.in ?? from, crop.out ?? to] as [number, number]) : null;
  const inX = shown ? x(shown[0]) : 0,
    outX = shown ? x(shown[1]) : 100;
  const w = peaks.length ? 100 / peaks.length : 0;
  return (
    <svg
      viewBox="0 0 100 40"
      preserveAspectRatio="none"
      className="block h-14 w-full cursor-crosshair touch-none rounded bg-zinc-100/60 dark:bg-white/5"
      role="group"
      aria-label="Tap or drag to play from a point"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        scrubbing.current = true;
        onSeek(at(e.clientX, e.currentTarget));
      }}
      onPointerMove={(e) => {
        if (scrubbing.current) onSeek(at(e.clientX, e.currentTarget));
      }}
      onPointerUp={() => {
        scrubbing.current = false;
      }}
      onPointerCancel={() => {
        scrubbing.current = false;
      }}
    >
      {peaks.map((p, k) => (
        <rect
          key={k}
          x={k * w + w * 0.15}
          width={w * 0.7}
          y={20 - Math.max(0.5, p * 19)}
          height={Math.max(1, p * 38)}
          fill={k * w + w / 2 >= inX && k * w + w / 2 <= outX ? colour : PLAYED_DIM}
        />
      ))}
      {shown && (
        <>
          <rect x={0} width={inX} y={0} height={40} fill={CROP_SHADE} opacity={0.35} />
          <rect x={outX} width={100 - outX} y={0} height={40} fill={CROP_SHADE} opacity={0.35} />
          {canIn && inX > 0 && (
            <line x1={inX} x2={inX} y1={0} y2={40} stroke={CROP_IN} strokeWidth={1} />
          )}
          {outX < 100 && (
            <line x1={outX} x2={outX} y1={0} y2={40} stroke={CROP_OUT} strokeWidth={1} />
          )}
        </>
      )}
      {playhead !== null && (
        <line x1={x(playhead)} x2={x(playhead)} y1={0} y2={40} stroke={colour} strokeWidth={0.8} />
      )}
    </svg>
  );
}
