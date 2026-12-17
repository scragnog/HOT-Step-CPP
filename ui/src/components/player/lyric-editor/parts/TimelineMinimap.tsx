// TimelineMinimap.tsx — the whole track at a glance, with the visible window
// drawn on it.
//
// At 300 px/s a four-minute track is 72,000 px wide and the scrolling pane shows
// a few seconds of it. Nothing on screen said where those seconds were in the
// song, so zooming in lost the shape of the track and there was no way back
// except paging or the playhead. This strip is the missing frame: one thin mark
// per line, the window as a box, the playhead, and a click that brings that
// moment into the middle of the window.
//
// SVG rather than positioned divs: every coordinate is an attribute (`x`,
// `width`), so hundreds of marks cost no inline style and no style recalc. The
// drawing is done in a fixed 1000-unit viewBox and stretched to the strip, so
// seconds are converted in one place.
import React, { useMemo, useRef } from 'react';
import { clamp01 } from '@/utils/format/clamp';
import { useTranslation } from 'react-i18next';
import { fmt, type EditLine } from '../timingModel';

const VIEW_W = 1000;
const VIEW_H = 20;
const BAR_Y = 6;
const BAR_H = 8;

export interface TimelineMinimapProps {
  lines: EditLine[];
  total: number;
  pxPerSec: number;
  scrollLeft: number;
  /** The scroller's measured width; 0 until the first observation. */
  viewportPx: number;
  currentTime: number;
  /** Centre the timeline on this time. Taking the view switches Follow off. */
  onJump: (time: number) => void;
}

export const TimelineMinimap: React.FC<TimelineMinimapProps> = ({
  lines,
  total,
  pxPerSec,
  scrollLeft,
  viewportPx,
  currentTime,
  onJump,
}) => {
  const { t } = useTranslation();
  const dragging = useRef(false);

  const marks = useMemo(() => {
    if (!(total > 0)) return [];
    const toX = (sec: number) => Math.max(0, Math.min(VIEW_W, sec * (VIEW_W / total)));
    return lines
      .filter((line) => line.words.length > 0)
      .map((line, index) => ({
        key: `${line.start}:${line.end}:${index}`,
        x: toX(line.start),
        width: Math.max(1, toX(line.end) - toX(line.start)),
        checked: line.checked === true,
      }));
  }, [lines, total]);

  if (!(total > 0) || !(pxPerSec > 0)) return null;

  const unit = VIEW_W / total;
  // The window in seconds, from the pane's own measurements: the same two
  // numbers Follow and paging already use, never a fresh guess.
  const windowStart = Math.min(total, scrollLeft / pxPerSec);
  const windowWidth = Math.min(total - windowStart, viewportPx / pxPerSec);
  const step = Math.max(windowWidth, 1) / 2;

  const jump = (clientX: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    if (!(rect.width > 0)) return;
    const fraction = clamp01((clientX - rect.left) / rect.width);
    onJump(fraction * total);
  };

  return (
    <div
      // A minimap is a scrollbar with a picture: the value it reports is the
      // window's left edge, and the arrow keys scroll by half a window.
      role="scrollbar"
      aria-orientation="horizontal"
      aria-valuemin={0}
      aria-valuemax={Math.round(total)}
      aria-valuenow={Math.round(windowStart)}
      aria-valuetext={`${fmt(windowStart)} of ${fmt(total)}`}
      aria-label={t(
        'lyrics.editor.overview',
        'Whole track: click to move the visible window',
      )}
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
        e.preventDefault();
        onJump(Math.max(0, windowStart + (e.key === 'ArrowRight' ? step : -step)));
      }}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        dragging.current = true;
        e.currentTarget.setPointerCapture?.(e.pointerId);
        jump(e.clientX, e.currentTarget);
      }}
      onPointerMove={(e) => {
        if (dragging.current) jump(e.clientX, e.currentTarget);
      }}
      onPointerUp={() => {
        dragging.current = false;
      }}
      onPointerCancel={() => {
        dragging.current = false;
      }}
      className="relative h-6 shrink-0 cursor-pointer touch-none border-t border-zinc-200 bg-zinc-50 text-zinc-400 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-300 dark:border-white/10 dark:bg-white/5 dark:text-zinc-600"
    >
      <svg
        viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
        preserveAspectRatio="none"
        className="h-full w-full"
        aria-hidden
      >
        {marks.map((mark) => (
          <rect
            key={mark.key}
            x={mark.x}
            y={BAR_Y}
            width={mark.width}
            height={BAR_H}
            rx={1}
            fill="currentColor"
            className={mark.checked ? 'text-emerald-400' : 'text-zinc-400 dark:text-zinc-500'}
          />
        ))}
        {/* The window: where the timeline is looking right now. */}
        <rect
          x={windowStart * unit}
          y={1}
          width={Math.max(2, windowWidth * unit)}
          height={VIEW_H - 2}
          rx={2}
          fill="currentColor"
          fillOpacity={0.12}
          stroke="currentColor"
          strokeWidth={1}
          vectorEffect="non-scaling-stroke"
          className="text-sky-500"
        />
        <line
          x1={currentTime * unit}
          x2={currentTime * unit}
          y1={0}
          y2={VIEW_H}
          stroke="currentColor"
          strokeWidth={1}
          vectorEffect="non-scaling-stroke"
          className="text-pink-500"
        />
      </svg>
    </div>
  );
};
