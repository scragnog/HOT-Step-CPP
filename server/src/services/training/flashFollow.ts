// training/flashFollow.ts — does a Flash render still play the score that was written for it?
//
// Too many LM steps and the music stops following its own ABC score: the singer drops the tune
// first, then the instruments go. Each render is transcribed (SheetSage2) and its notes are
// compared with the written ones, voice by voice, on pitch classes only. The numbers and the
// pass lines were set on renders that were also judged by ear (HOTSTEP-1774, HOTSTEP-1777).
// flashFollowCheck.ts renders, transcribes and stores the readings; this file only compares.

import abcjs from 'abcjs';
import type { FlashFollowMark, FlashFollowReading, FlashFollowResult, FlashFollowSong } from '../../contracts/flashTraining.js';

/** Seconds per frame. */
const H = 0.25;
/** 170 s. ponytail: the pass lines were set on this window, so a longer song is judged on its first 170 s. */
const T = 680;
/** Frames the heard notes may drift from the written ones (6 s). */
const BAND = 24;

export type FollowNote = [start: number, end: number, pitch: number];
export interface FollowNotes { vocal: FollowNote[]; instruments: FollowNote[] }

/** Timed notes of the two melody voices, as abcjs plays them. Throws on text it cannot read. */
export function followNotes(abc: string): FollowNotes {
  const secondsPerWhole = 4 * 60 / Number(/^Q:1\/4=([\d.]+)/m.exec(abc)?.[1] ?? 120);
  const tracks = (abcjs.parseOnly(abc)[0] as any).setUpAudio({}).tracks as Array<Array<{ cmd: string; start: number; duration: number; pitch: number }>>;
  const notes = (track: (typeof tracks)[number] | undefined): FollowNote[] => (track ?? []).filter(n => n.cmd === 'note')
    .map(n => [n.start * secondsPerWhole, (n.start + n.duration) * secondsPerWhole, n.pitch]);
  return { vocal: notes(tracks[0]), instruments: notes(tracks[1]) };
}

/** Pitch classes sounding per frame: `roll[t * 12 + pitchClass]` is 0 or 1. */
function rollOf(notes: readonly FollowNote[]): Float64Array {
  const roll = new Float64Array(12 * T);
  for (const [start, end, pitch] of notes) {
    const from = Math.trunc(start / H), to = Math.min(T, Math.max(from + 1, Math.trunc(end / H)));
    for (let t = from; t < to; t++) roll[t * 12 + pitch % 12] = 1;
  }
  return roll;
}

const sounding = (roll: Float64Array, t: number): boolean => {
  for (let p = 0; p < 12; p++) if (roll[t * 12 + p]) return true;
  return false;
};

function normalized(roll: Float64Array): Float64Array {
  const out = new Float64Array(roll.length);
  for (let t = 0; t < T; t++) {
    let sum = 0;
    for (let p = 0; p < 12; p++) sum += roll[t * 12 + p] ** 2;
    for (let p = 0; p < 12; p++) out[t * 12 + p] = roll[t * 12 + p] / (Math.sqrt(sum) + 1e-6);
  }
  return out;
}

/** Share of the heard notes that are the written ones, in order, allowing the two to drift apart by BAND frames. */
function matchShare(heard: Float64Array, written: Float64Array): number {
  const a = normalized(heard), s = normalized(written);
  let before = new Float64Array(T + 1).fill(-1e9), heardFrames = 0;
  before.fill(0, 0, BAND);
  for (let i = 1; i <= T; i++) {
    if (sounding(heard, i - 1)) heardFrames++;
    const row = new Float64Array(T + 1).fill(-1e9);
    for (let j = Math.max(1, i - BAND); j <= Math.min(T, i + BAND); j++) {
      let same = 0;
      for (let p = 0; p < 12; p++) same += a[(i - 1) * 12 + p] * s[(j - 1) * 12 + p];
      row[j] = same + Math.max(before[j - 1], before[j] - 0.15, j > 1 ? before[j - 2] - 0.15 : -1e9);
    }
    before = row;
  }
  return Math.max(...before) / T / Math.max(1e-6, heardFrames / T);
}

/** The same for a singer who comes in late or early: per 40 s window, the best share at one lag of up to 30 s.
 *  Null when no window holds 5 s of singing. */
function lateShare(heard: Float64Array, written: Float64Array): number | null {
  const shares: number[] = [];
  for (let start = 10; start < T * H; start += 40) {
    const from = start / H, to = Math.min((start + 40) / H, T);
    let sung = 0;
    for (let t = from; t < to; t++) if (sounding(heard, t)) sung++;
    if (sung < 5 / H) continue;
    let best = -1;
    for (let lag = -30 / H; lag <= 30 / H; lag++) {
      let same = 0;
      for (let t = Math.max(from, lag); t < Math.min(to, T + lag); t++) {
        for (let p = 0; p < 12; p++) same += heard[t * 12 + p] * written[(t - lag) * 12 + p];
      }
      best = Math.max(best, same / sung);
    }
    shares.push(best);
  }
  return shares.length ? shares.reduce((sum, x) => sum + x, 0) / shares.length : null;
}

/** Compare the notes heard in a render with the written ones. A voice the score leaves empty reads null. */
export function compareFollow(written: FollowNotes, heard: FollowNotes): Omit<FlashFollowReading, 'seed'> {
  const vocal = [rollOf(heard.vocal), rollOf(written.vocal)] as const;
  return {
    vocal: written.vocal.length ? matchShare(...vocal) : null,
    late: written.vocal.length ? lateShare(...vocal) : null,
    instruments: written.instruments.length ? matchShare(rollOf(heard.instruments), rollOf(written.instruments)) : null,
  };
}

// ── verdicts ─────────────────────────────────────────────────────────────
// Read from the stored numbers each time, so moving a line never needs a new render.

/** Pass lines. A miss of up to TIE counts as a pass. */
export const FLASH_FOLLOW_VOCAL = 0.85;
export const FLASH_FOLLOW_INSTRUMENTS = 0.70;
/** A vocal under its line still passes when it is the written tune, only late. Unrelated songs read 0.24 to 0.40. */
export const FLASH_FOLLOW_LATE = 0.75;
const TIE = 0.01;
const reaches = (value: number, line: number): boolean => value >= line - TIE - 1e-9;

const vocalFollows = (r: FlashFollowReading): boolean =>
  r.vocal === null || reaches(r.vocal, FLASH_FOLLOW_VOCAL) || (r.late !== null && r.late >= FLASH_FOLLOW_LATE);
const songFollows = (r: FlashFollowReading): boolean =>
  vocalFollows(r) && (r.instruments === null || reaches(r.instruments, FLASH_FOLLOW_INSTRUMENTS));

/** What the run folder keeps: the songs every step plays, and each step's readings in the same order ('0' = the base LM). */
export interface FlashFollowRecord {
  songs: Array<{ seed: number; abc: string; language?: string }>;
  readings: Record<string, FlashFollowReading[]>;
}

/** The marks for a run's saved steps. A song the base LM loses too judges nothing. */
export function flashFollowResult(record: FlashFollowRecord | undefined, steps: readonly number[]): FlashFollowResult | undefined {
  const base = record?.readings['0'];
  if (!base) return undefined;
  // A failed transcription says nothing, nor does a score without the tune when the other song has one.
  const sung = base.some(r => r.vocal !== null);
  const readable = (r: FlashFollowReading): boolean => !r.error && (sung ? r.vocal : r.instruments) !== null;
  const songsOf = (readings: FlashFollowReading[]): FlashFollowSong[] => readings.map((r, i) =>
    ({ ...r, follows: songFollows(r), vocalFollows: vocalFollows(r), judges: readable(r) && !!base[i] && readable(base[i]) && songFollows(base[i]) }));
  const marked = steps.flatMap(step => {
    const readings = record.readings[step];
    if (!readings) return [];
    const songs = songsOf(readings), judged = songs.filter(s => s.judges);
    const mark: FlashFollowMark = !judged.length ? 'unknown' : judged.every(s => s.follows) ? 'follows'
      : judged.every(s => sung ? !s.vocalFollows : !s.follows) ? 'loses' : 'partly';
    return [{ step, mark, songs }];
  });
  return { base: songsOf(base), steps: marked, lastFollowing: marked.filter(s => s.mark === 'follows').at(-1)?.step };
}

/** Target mode's stop, read at the last of `saves`: it and the save before it no longer follow the score.
 *  One bad save can be luck. A save the test could not judge breaks the row, so a missing answer never stops a run. */
export function flashFollowStops(follow: FlashFollowResult | undefined, saves: readonly number[]): boolean {
  const row = saves.slice(-2).map(step => follow?.steps.find(s => s.step === step)?.mark);
  return row.length === 2 && row.every(mark => mark === 'partly' || mark === 'loses');
}
