import { instrumental, lyricBlocks, sectionKind } from './coverDrift.js';
import { scoreBarClock, scoreVocalNoteOnsets } from './scoreClock.js';
import { scoreSections } from './scoreSections.js';

/** C6 wire entry: a timed section the engine may hide from the codec stream. */
export interface Yue2LyricScheduleSection {
  start_sec: number;
  lyric: [number, number];
  abc?: Array<[number, number]>;
}

export interface Yue2LyricScheduleWire {
  mode: 'bias' | 'mask';
  bias?: number;
  abc?: boolean;
  lead_sec?: number;
  behind?: number;
  sections: Yue2LyricScheduleSection[];
  blind?: Yue2BlindWindow[];
}

/** An improvised stretch: while the composer writes [from_sec, to_sec) these
 *  lyric and score spans are hidden whatever the sections say. */
export interface Yue2BlindWindow {
  from_sec: number;
  to_sec: number;
  lyric?: Array<[number, number]>;
  abc?: Array<[number, number]>;
}

export interface Yue2LyricScheduleOptions {
  mode: 'bias' | 'mask';
  bias: number;
  abc: boolean;
  leadSec: number;
  behind: number;
  inlineTempo?: boolean;
  /** The score before Tempo = Free removed its Q:; only its tempo is read. */
  tempoFrom?: string;
}

const codepoints = (text: string) => Array.from(text).length;

/**
 * Tie each sung lyric block to its score section's first Vocal note, on the
 * same clock and with the same in-order label matching as the S13 drift
 * metric (coverDrift.ts). Spans are codepoint offsets into the exact `abc`
 * and `lyrics` strings sent to the engine. Blocks with no timed section are
 * left out, so the engine never hides them; they are reported in `untimed`.
 */
export function buildYue2LyricSchedule(abc: string, lyrics: string, options: Yue2LyricScheduleOptions):
  { wire: Yue2LyricScheduleWire; untimed: string[] } {
  if (lyrics.includes('\r')) throw new Error('lyric schedule needs \\n line endings in the lyrics');
  // Free tempo strips every Q: from the score sent; the clock then reads the lead sheet it came from,
  // which keeps tempo changes at their own bars. Its Vocal bars must match the sent score's.
  const hasQ = /^[ \t]*Q:/m.test(abc);
  const source = hasQ ? undefined : options.tempoFrom;
  if (!hasQ && !/^[ \t]*Q:/m.test(source ?? '')) throw new Error('lyric schedule needs a score tempo (Q:); free-tempo covers have no clock');
  const clockAbc = source ?? abc;
  const bars = scoreBarClock(clockAbc, options.inlineTempo);
  if (source) {
    const first = source.match(/^[ \t]*Q:[^\r\n]*/m)![0].trim();
    if (scoreBarClock(abc.replace(/^K:/m, `${first}\n$&`), options.inlineTempo).length !== bars.length) {
      throw new Error('lyric schedule: the lead sheet and the sent score have different Vocal bars');
    }
  }
  const onsets = scoreVocalNoteOnsets(clockAbc, bars);
  const sections = scoreSections(abc);
  if (!sections.length) throw new Error('lyric schedule needs a score with labelled sections');
  const abcSpans = sectionLineSpans(abc);
  if (abcSpans.length !== sections.length) throw new Error('lyric schedule could not locate the score section lines');
  const lyricChars = Array.from(lyrics);
  const tags = lyricBlocks(lyrics);
  let nextTag = 0;
  const used = new Set<number>();
  const wire: Yue2LyricScheduleSection[] = [];
  sections.forEach((section, index) => {
    const match = instrumental(section.label) ? -1 : tags.findIndex((tag, tagIndex) =>
      tagIndex >= nextTag && tag.hasLyrics && !instrumental(tag.label) &&
      sectionKind(tag.label) === sectionKind(section.label));
    if (match < 0) return;
    nextTag = match + 1;
    const endBar = index + 1 < sections.length ? sections[index + 1].startBar - 1 : bars.length;
    const onset = onsets.slice(section.startBar - 1, endBar).find(value => value !== null) ?? null;
    if (onset === null) return;
    used.add(match);
    let end = tags[match].end;
    while (end > tags[match].start && /\s/.test(lyricChars[end - 1])) end--;
    wire.push({
      start_sec: Math.round(onset * 1000) / 1000,
      lyric: [tags[match].start, end],
      ...(options.abc && abcSpans[index].length ? { abc: abcSpans[index] } : {}),
    });
  });
  if (!wire.length) throw new Error('lyric schedule found no sung lyric block with a timed score section');
  const untimed = tags.flatMap((tag, index) => tag.hasLyrics && !used.has(index) ? [tag.label] : []);
  return {
    wire: {
      mode: options.mode,
      ...(options.mode === 'bias' ? { bias: options.bias } : {}),
      ...(options.abc ? { abc: true } : {}),
      ...(options.leadSec ? { lead_sec: options.leadSec } : {}),
      ...(options.behind >= 0 ? { behind: options.behind } : {}),
      sections: wire,
    },
    untimed,
  };
}

/** Per score section, the codepoint spans of its own lines: the "% label"
 *  line and its music, never a field line (M:, Q:, K:, V: ...), which stays
 *  in force past the section and so must stay visible. */
function sectionLineSpans(abc: string): Array<Array<[number, number]>> {
  const abcEnd = codepoints(abc);
  const abcSpans: Array<Array<[number, number]>> = [];
  let at = 0;
  for (const line of abc.split('\n')) {
    const trimmed = line.trim();
    const next = Math.min(at + codepoints(line) + 1, abcEnd);
    if (trimmed.startsWith('%') && trimmed.slice(1).trim()) abcSpans.push([]);
    const spans = abcSpans.at(-1);
    if (spans && trimmed && !/^[A-Za-z+]:/.test(trimmed)) {
      const last = spans.at(-1);
      if (last && last[1] === at) last[1] = next; else spans.push([at, next]);
    }
    at = next;
  }
  return abcSpans;
}

/**
 * A schedule that hides every lyric and every score section line while the
 * composer writes each window (seconds on the score clock), and nothing
 * outside them: the take improvises there from the style and what it already
 * played. Header fields stay visible, so key, meter and tempo hold.
 */
export function blindYue2Schedule(abc: string, lyrics: string, windows: Array<[number, number]>): Yue2LyricScheduleWire {
  const lines = sectionLineSpans(abc).flat();
  const sung = codepoints(lyrics.trimEnd());
  return {
    mode: 'mask', sections: [],
    blind: windows.map(([from, to]) => ({
      from_sec: Math.round(from * 1000) / 1000, to_sec: Math.round(to * 1000) / 1000,
      ...(sung ? { lyric: [[0, sung] as [number, number]] } : {}),
      ...(lines.length ? { abc: lines } : {}),
    })),
  };
}
