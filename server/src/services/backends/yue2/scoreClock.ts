import abcjs from 'abcjs';
import { barsIn, isScoreVocalVoice, scoreBarSegments, vocalVoiceIds } from './scoreHealth.js';

interface Tempo { bpm: number; beatWholeNotes: number }

export interface ScoreClockBar extends Tempo {
  start: number;
  end: number;
  wholeStart: number;
  wholeEnd: number;
  meter: string;
  /** Inline [Q:] changes after the downbeat; bpm/beatWholeNotes are the downbeat tempo. */
  changes: Array<Tempo & { whole: number; start: number }>;
}

function parseTempo(value: string): Tempo {
  const match = /^\s*(?:(\d+)\s*\/\s*(\d+)\s*=\s*)?(\d+(?:\.\d+)?)\s*$/.exec(value);
  if (!match || (match[1] && (Number(match[1]) <= 0 || Number(match[2]) <= 0)) || Number(match[3]) <= 0) {
    throw new Error('Unsupported score Q: tempo.');
  }
  return { bpm: Number(match[3]), beatWholeNotes: match[1] ? Number(match[1]) / Number(match[2]) : 1 / 4 };
}

const secondsPerWhole = (tempo: Tempo) => 60 / tempo.bpm / tempo.beatWholeNotes;

/** Walk the active SheetSage M:/Q: fields over Vocal bars. Bars stay meter-sized;
 * tempo is piecewise: Q: lines apply from the next bar, inline [Q:] from its note position. */
export function scoreBarClock(abc: string, inlineTempo = false): ScoreClockBar[] {
  const vocalIds = vocalVoiceIds(abc);
  const grid: Array<{ wholeStart: number; wholeEnd: number; meter: string }> = [];
  const marks: Array<Tempo & { whole: number }> = [];
  let meter = '';
  let meterWholeNotes = 0;
  let tempo: Tempo | null = null;
  let inVocal = false;
  let wholeNotes = 0;
  for (const raw of abc.split('\n')) {
    const line = raw.trim();
    if (!line || line.startsWith('%')) continue;
    if (line.startsWith('M:')) {
      const match = /^M:\s*(\d+)\s*\/\s*(\d+)\s*$/.exec(line);
      if (!match || Number(match[2]) === 0 || Number(match[1]) === 0) throw new Error('Unsupported score M: meter.');
      meter = `${Number(match[1])}/${Number(match[2])}`;
      meterWholeNotes = Number(match[1]) / Number(match[2]);
      continue;
    }
    if (line.startsWith('Q:')) {
      tempo = parseTempo(line.slice(2));
      marks.push({ whole: wholeNotes, ...tempo });
      continue;
    }
    if (line.startsWith('V:')) { inVocal = isScoreVocalVoice(line, vocalIds); continue; }
    if (/^[A-Za-z]:/.test(line) || !inVocal) continue;
    if (!meterWholeNotes || !tempo) throw new Error('Vocal score lacks an active M: meter or Q: tempo.');
    for (const part of line.split(/(\[M:\s*[^\]]+\])/)) {
      const inlineMeter = /^\[M:\s*(\d+)\s*\/\s*(\d+)\s*\]$/.exec(part);
      if (inlineMeter) {
        if (!Number(inlineMeter[1]) || !Number(inlineMeter[2])) throw new Error('Unsupported score M: meter.');
        meter = `${Number(inlineMeter[1])}/${Number(inlineMeter[2])}`;
        meterWholeNotes = Number(inlineMeter[1]) / Number(inlineMeter[2]);
        continue;
      }
      for (const segment of scoreBarSegments(part)) for (let i = 0; i < barsIn(segment); i++) {
        grid.push({ wholeStart: wholeNotes, wholeEnd: wholeNotes + meterWholeNotes, meter });
        wholeNotes += meterWholeNotes;
      }
    }
  }
  if (!grid.length) throw new Error('Score has no Vocal bars.');
  // Inline [Q:] can sit mid-bar, so its grid position needs note durations; abcjs has them.
  if (inlineTempo && abc.includes('[Q:')) {
    const { source, events } = vocalTimeline(abc, grid.length);
    for (const { event, bar, offset } of events) {
      if (event.el_type !== 'tempo' || source[event.startChar] !== '[' || bar >= grid.length) continue;
      const value = source.slice(event.startChar + 3, event.endChar - 1);
      if (!/\d/.test(value)) continue; // text-only marking such as [Q:"rit."]
      marks.push({ whole: grid[bar].wholeStart + offset, ...parseTempo(value) });
    }
    marks.sort((a, b) => a.whole - b.whole); // stable: a later mark at the same position wins
  }
  const bars: ScoreClockBar[] = [];
  let seconds = 0;
  let mark = 0;
  let current = marks[0];
  for (const cell of grid) {
    while (mark < marks.length && marks[mark].whole <= cell.wholeStart + 1e-7) current = marks[mark++];
    const bar: ScoreClockBar = { ...cell, start: seconds, end: 0, bpm: current.bpm,
      beatWholeNotes: current.beatWholeNotes, changes: [] };
    let at = cell.wholeStart;
    while (mark < marks.length && marks[mark].whole < cell.wholeEnd - 1e-7) {
      seconds += (marks[mark].whole - at) * secondsPerWhole(current);
      at = marks[mark].whole;
      current = marks[mark++];
      bar.changes.push({ whole: at, start: seconds, bpm: current.bpm, beatWholeNotes: current.beatWholeNotes });
    }
    seconds += (cell.wholeEnd - at) * secondsPerWhole(current);
    bar.end = seconds;
    bars.push(bar);
  }
  return bars;
}

export function scoreSecondsAtWhole(bars: ScoreClockBar[], position: number): number {
  const bar = bars.find(item => position >= item.wholeStart - 1e-7 && position < item.wholeEnd - 1e-7) ?? bars.at(-1)!;
  const from = bar.changes.findLast(change => change.whole <= position + 1e-7)
    ?? { whole: bar.wholeStart, start: bar.start, bpm: bar.bpm, beatWholeNotes: bar.beatWholeNotes };
  return from.start + (position - from.whole) * secondsPerWhole(from);
}

/** Opening tempo in quarter-note BPM; undefined for missing or unsupported Q:. */
export function openingScoreBpm(abc: string): number | undefined {
  const match = /^\s*Q:([^\r\n]*)/m.exec(abc);
  if (!match) return undefined;
  try { const t = parseTempo(match[1]); return t.bpm * t.beatWholeNotes * 4; } catch { return undefined; }
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AbcEvent = any;

/** Vocal staff events with their score bar index and in-bar whole-note offset.
 * SheetSage puts Vocal on the first staff; Ins is a separate staff. */
function vocalTimeline(abc: string, barCount: number) {
  const source = abc.split('\n').filter(line => line.trim()).join('\n');
  const tune = abcjs.parseOnly(source)[0];
  if (!tune) throw new Error('ABC parser returned no tune.');
  const events: Array<{ event: AbcEvent; bar: number; offset: number }> = [];
  // abcjs numbers staves in voice-declaration order; the Vocal voice is not
  // always the first one declared.
  const vocalIds = vocalVoiceIds(abc);
  const declared = new Map<string, string>();
  for (const raw of abc.split('\n')) {
    const line = raw.trim();
    if (!line.startsWith('V:')) continue;
    const id = line.slice(2).trim().split(/\s+/)[0] ?? '';
    // Keep the full declaration: the voice's name="Vocal" may carry the label.
    if (id && !declared.has(id)) declared.set(id, line);
  }
  const staffIndex = Math.max(0, [...declared.values()].findIndex(line => isScoreVocalVoice(line, vocalIds)));
  let bar = 0;
  let offset = 0;
  let spanBars = 1;
  for (const line of tune.lines) {
    for (const event of line.staff?.[staffIndex]?.voices?.[0] ?? []) {
      events.push({ event, bar, offset });
      if (event.el_type === 'note') {
        const duration = Number(event.duration);
        if (!(duration > 0) || !Number.isFinite(duration)) throw new Error('Invalid Vocal note duration.');
        if (event.rest?.type === 'multimeasure') {
          spanBars = Number(event.rest.text);
          if (!Number.isInteger(spanBars) || spanBars < 1) throw new Error('Invalid Vocal multibar rest.');
        }
        offset += duration;
      } else if (event.el_type === 'bar' && bar < barCount) {
        // ABC's Z4 duration is not consistently meter-scaled; use its bar count.
        bar += spanBars;
        offset = 0;
        spanBars = 1;
      }
    }
  }
  return { source, events, bars: bar };
}

/** First sounding Vocal event in each score bar, using ABC note/rest durations. */
export function scoreVocalNoteOnsets(abc: string, bars: ScoreClockBar[]): Array<number | null> {
  const timeline = vocalTimeline(abc, bars.length);
  const onsets: Array<number | null> = Array(bars.length).fill(null);
  for (const { event, bar, offset } of timeline.events) {
    if (event.el_type !== 'note') continue;
    if (bar >= bars.length) throw new Error(`ABC notes extend beyond the Vocal bar grid at bar ${bar + 1}, char ${event.startChar}.`);
    if (event.pitches?.length && onsets[bar] === null) onsets[bar] = scoreSecondsAtWhole(bars, bars[bar].wholeStart + offset);
  }
  if (timeline.bars !== bars.length) throw new Error('ABC notes and Vocal bar grid disagree.');
  return onsets;
}

/** Every sounding Vocal note onset, in score seconds, in order. Rests are not
 *  onsets, and a chord counts once at its own start. Throws on a score the
 *  clock cannot read, so the caller can choose to ignore it. */
export function scoreVocalNoteTimes(abc: string): number[] {
  const bars = scoreBarClock(abc, true);
  const timeline = vocalTimeline(abc, bars.length);
  const times: number[] = [];
  for (const { event, bar, offset } of timeline.events) {
    if (event.el_type !== 'note' || !event.pitches?.length) continue;
    // A tie continuation is the same attack as the note it extends.
    if (event.pitches.every((pitch: { endTie?: unknown }) => pitch.endTie)) continue;
    if (bar >= bars.length) throw new Error(`ABC notes extend beyond the Vocal bar grid at bar ${bar + 1}, char ${event.startChar}.`);
    times.push(scoreSecondsAtWhole(bars, bars[bar].wholeStart + offset));
  }
  if (timeline.bars !== bars.length) throw new Error('ABC notes and Vocal bar grid disagree.');
  return times;
}

/** Return a fractional bar index for an audio time, extrapolating at the edges. */
export function scoreBarPosition(bars: ScoreClockBar[], seconds: number): number {
  const index = bars.findIndex(bar => seconds < bar.end);
  if (index >= 0) return index + (seconds - bars[index].start) / (bars[index].end - bars[index].start);
  const last = bars.at(-1)!;
  return bars.length + (seconds - last.end) / (last.end - last.start);
}
