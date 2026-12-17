// useMidiRoll.ts — the canvas pass for MidiPlayer: size the roll, draw it when
// the session changes, and follow the playhead while it plays.
//
// midiRoll.ts decides WHAT the roll looks like and is pure; this hook owns
// WHEN to draw. MidiPlayer keeps the DOM and the controls.

import { useCallback, useEffect, useRef } from 'react';
import type { RefObject } from 'react';
import type { MidiGrid } from '@/services/midiStudioApi';
import type { MidiSynth, PlayNote } from './midiSynth';
import { PPS, ROLL_H, drawRoll, rollWidth } from './midiRoll';

export interface MidiRollOptions {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  scrollRef: RefObject<HTMLDivElement | null>;
  /** Notes accumulate behind the session hook, so the canvas reads the ref. */
  notes: RefObject<PlayNote[]>;
  synthRef: RefObject<MidiSynth | null>;
  grid?: MidiGrid;
  frontier: number | null;
  duration: number;
  curTime: number;
  setCurTime: (time: number) => void;
  isPlaying: boolean;
  /** Bumped by the session whenever notes change; the canvas has no props to go on. */
  noteCount: number;
  /** Bumped by seek/note-replacement so a same-time seek still repaints. */
  redraw: number;
}

export function useMidiRoll({
  canvasRef,
  scrollRef,
  notes,
  synthRef,
  grid,
  frontier,
  duration,
  curTime,
  setCurTime,
  isPlaying,
  noteCount,
  redraw,
}: MidiRollOptions) {
  const lastManualScroll = useRef(0);
  const rafRef = useRef(0);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    drawRoll({
      canvas,
      notes: notes.current,
      grid,
      frontier,
      duration,
      time: synthRef.current?.currentTime ?? curTime,
      dark: document.documentElement.classList.contains('dark'),
    });
  }, [canvasRef, notes, synthRef, grid, frontier, duration, curTime]);

  // resize canvas to content and redraw on data changes
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const wantW = rollWidth(duration, frontier);
    if (canvas.width !== wantW) {
      canvas.width = wantW;
      canvas.height = ROLL_H;
    }
    draw();
  }, [canvasRef, noteCount, redraw, duration, frontier, draw]);

  // animation loop while playing: playhead + auto-follow
  useEffect(() => {
    if (!isPlaying) {
      draw();
      return;
    }
    const loop = () => {
      const tNow = synthRef.current?.currentTime ?? 0;
      setCurTime(tNow);
      draw();
      const sc = scrollRef.current;
      if (sc && Date.now() - lastManualScroll.current > 2500) {
        const target = tNow * PPS - sc.clientWidth * 0.4;
        sc.scrollLeft = Math.max(0, target);
      }
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafRef.current);
  }, [isPlaying, draw, scrollRef, setCurTime, synthRef]);

  /** Tell the auto-follow to stand down for a moment after a manual scroll. */
  const onScroll = useCallback(() => {
    lastManualScroll.current = Date.now();
  }, []);

  return { onScroll };
}
