// midiRoll.ts — the piano-roll canvas pass behind MidiPlayer
//
// Drawing lives here rather than in the component so it can be read and reused
// without React: every input arrives as an argument and nothing holds state.
// MidiPlayer only decides WHEN to draw; this decides WHAT the roll looks like.

import type { MidiGrid } from '@/services/midiStudioApi';

export const PPS = 40; // px per second
export const ROLL_H = 230;
/** dettato's transcriber notes, streamed before its instrument tracks exist; the final notes replace them. */
export const PROVISIONAL = 'provisional';
const PITCH_MIN = 21; // A0
const PITCH_MAX = 108; // C8
const ROWS = PITCH_MAX - PITCH_MIN + 1;

interface RollNote {
  pitch: number; // MIDI 0-127
  start: number; // seconds
  duration: number; // seconds
  family: string; // instrument family key ('drums' special-cased)
}

export interface RollFrame {
  canvas: HTMLCanvasElement;
  notes: readonly RollNote[];
  /** The MIDI's own beats and bars; absent until tempo analysis has landed. */
  grid?: MidiGrid;
  /** Seconds transcribed so far, null once there is nothing left to come. */
  frontier: number | null;
  duration: number;
  /** Playhead position, seconds. */
  time: number;
  dark: boolean;
}

/** Roll width in px: the whole track, never narrower than 600 px or 10 s. */
export function rollWidth(duration: number, frontier: number | null): number {
  return Math.max(600, Math.ceil(Math.max(duration, frontier ?? 0, 10) * PPS) + 40);
}

/** A stable colour per instrument family; drums are always red. */
export function familyColor(family: string, alpha = 1): string {
  if (family === PROVISIONAL) return `hsla(270, 15%, 60%, ${alpha})`;
  if (/drum/i.test(family)) return `hsla(0, 70%, 55%, ${alpha})`;
  let h = 0;
  for (let i = 0; i < family.length; i++) h = (h * 31 + family.charCodeAt(i)) % 360;
  return `hsla(${h}, 70%, 55%, ${alpha})`;
}

export function drawRoll({ canvas, notes, grid, frontier, duration, time, dark }: RollFrame): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const rowH = h / ROWS;
  ctx.fillStyle = dark ? 'rgba(255,255,255,0.35)' : 'rgba(0,0,0,0.35)';
  ctx.font = '9px sans-serif';
  drawGrid(ctx, grid, w, h, dark);
  drawNotes(ctx, notes, rowH);
  drawFrontier(ctx, frontier, duration, w, h, dark);
  drawPlayhead(ctx, time, h);
}

/** The MIDI's own beats and bar lines, numbered as a DAW shows them. */
function drawGrid(
  ctx: CanvasRenderingContext2D,
  grid: MidiGrid | undefined,
  w: number,
  h: number,
  dark: boolean,
): void {
  const line = (x: number) => {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  };
  if (!grid) {
    // no tempo analysis: a plain 10 s grid
    ctx.strokeStyle = dark ? 'rgba(255,255,255,0.07)' : 'rgba(0,0,0,0.07)';
    for (let s = 0; s * PPS < w; s += 10) {
      line(s * PPS);
      ctx.fillText(`${s}s`, s * PPS + 3, 10);
    }
    return;
  }
  ctx.strokeStyle = dark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
  for (const b of grid.beats) line(b * PPS);
  ctx.strokeStyle = dark ? 'rgba(255,255,255,0.14)' : 'rgba(0,0,0,0.14)';
  const firstBar = grid.bars.findIndex((b) => b >= grid.audioShift - 1e-3);
  grid.bars.forEach((b, i) => {
    line(b * PPS);
    if (firstBar >= 0 && i >= firstBar) ctx.fillText(String(i - firstBar + 1), b * PPS + 3, 10);
  });
}

function drawNotes(ctx: CanvasRenderingContext2D, notes: readonly RollNote[], rowH: number): void {
  for (const n of notes) {
    const p = Math.min(PITCH_MAX, Math.max(PITCH_MIN, n.pitch));
    ctx.fillStyle = familyColor(n.family, 0.85);
    ctx.fillRect(
      n.start * PPS,
      (PITCH_MAX - p) * rowH,
      Math.max(1.5, n.duration * PPS),
      Math.max(1.5, rowH - 0.5),
    );
  }
}

/** The not-yet-transcribed region, shaded back to the end of the roll. */
function drawFrontier(
  ctx: CanvasRenderingContext2D,
  frontier: number | null,
  duration: number,
  w: number,
  h: number,
  dark: boolean,
): void {
  if (frontier === null || duration <= 0) return;
  const x = frontier * PPS;
  ctx.fillStyle = dark ? 'rgba(255,255,255,0.05)' : 'rgba(0,0,0,0.05)';
  ctx.fillRect(x, 0, w - x, h);
}

function drawPlayhead(ctx: CanvasRenderingContext2D, time: number, h: number): void {
  ctx.strokeStyle = 'rgba(236,72,153,0.9)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(time * PPS, 0);
  ctx.lineTo(time * PPS, h);
  ctx.stroke();
}
