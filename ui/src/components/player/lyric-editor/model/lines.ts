// model/lines.ts — the line as a unit: its bounds, its section label, its
// spoken-by-ear tick, and the splits and merges that change the row count.
//
// Every function is pure over `EditLine[]`: no React, no DOM, no audio engine.
import { byNumber } from '@/utils/sort';
import { round3 } from './constants';
import type { EditLine, MergeResult, SectionRun, VocalLayer } from './types';

/** Line bounds and text are always derived from the words, never stale. */
export function withBounds(line: EditLine): EditLine {
  if (line.words.length === 0) return line;
  return {
    ...line,
    start: line.words[0].start,
    end: line.words[line.words.length - 1].end,
    text: line.words.map((w) => w.word).join(' '),
  };
}

/** Cut a line in two at `cut`, which becomes the first word of the new line. */
export function splitLineAt(lines: EditLine[], li: number, cut: number): EditLine[] | null {
  const line = lines[li];
  if (!line || cut <= 0 || cut >= line.words.length) return null;
  const atSec = round3(line.words[cut].start);
  const left: EditLine = {
    ...line,
    end: atSec,
    words: line.words.slice(0, cut),
    text: line.words
      .slice(0, cut)
      .map((w) => w.word)
      .join(' '),
  };
  const right: EditLine = {
    ...line,
    start: atSec,
    words: line.words.slice(cut),
    text: line.words
      .slice(cut)
      .map((w) => w.word)
      .join(' '),
  };
  return [...lines.slice(0, li), left, right, ...lines.slice(li + 1)];
}

/**
 * Fold a line into its neighbour. The earlier line keeps its section label,
 * which is the rule; a merge across a chorus boundary relabels the second half.
 */
export function mergeLineAt(lines: EditLine[], idx: number, dir: -1 | 1): MergeResult | null {
  const other = idx + dir;
  if (idx < 0 || idx >= lines.length || other < 0 || other >= lines.length) return null;
  const [earlier, later] = dir === -1 ? [lines[other], lines[idx]] : [lines[idx], lines[other]];
  const merged = withBounds({
    ...earlier,
    words: [...earlier.words, ...later.words].sort(byNumber((x) => x.start)),
  });
  const at = Math.min(idx, other);
  return { lines: [...lines.slice(0, at), merged, ...lines.slice(at + 2)], at };
}

/**
 * Set or clear one line's section label. The label is a property of the line,
 * not of a word: it marks where a section starts, and an empty value means
 * "no new section here", so the player keeps showing the one above.
 */
export function setLineSection(lines: EditLine[], index: number, section: string): EditLine[] {
  const label = section.trim();
  return lines.map((line, i) => {
    if (i !== index) return line;
    const next = { ...line };
    if (label) next.section = label;
    else delete next.section;
    return next;
  });
}

/**
 * The track's sections, in order: one entry per run of lines sharing a label.
 *
 * A label repeating after a different one is a new run, so a chorus that comes
 * back after a verse is listed twice — once for each place it starts, which is
 * what a delete button has to act on.
 */
export function sectionRuns(lines: EditLine[]): SectionRun[] {
  const runs: SectionRun[] = [];
  // The label in effect, carried down through unlabelled lines: a line that
  // repeats the label already in force starts nothing, so it is not a second
  // place to delete from.
  let current = '';
  lines.forEach((line, index) => {
    const label = (line.section ?? '').trim();
    if (!label || label === current) return;
    runs.push({ section: label, from: index });
    current = label;
  });
  return runs;
}

/**
 * Start a section at the playhead.
 *
 * If the playhead is past the line's first word, the boundary needs a line of
 * its own, so the line is split there first: the words on either side keep the
 * times they had, because a section is a label and never a timing change. Before
 * the line's first word there is nothing to split, and the line is labelled.
 * Null means there was nothing to do — no line, or no name to give it.
 */
export function addSectionAt(
  lines: EditLine[],
  li: number,
  time: number,
  label: string,
): { lines: EditLine[]; at: number } | null {
  const name = label.trim();
  const line = lines[li];
  if (!line || !name) return null;
  const cut = line.words.findIndex((w) => w.start >= time);
  const split = cut > 0 ? splitLineAt(lines, li, cut) : null;
  const at = split ? li + 1 : li;
  return { lines: setLineSection(split ?? lines, at, name), at };
}

/**
 * Delete the section that starts on this line: the label comes off the whole
 * run, and nothing else moves. The lines join the section above, so the words
 * keep their times.
 *
 * The run is what `sectionRuns` calls one: the starting line and every line
 * after it that repeats the same label (unlabelled lines belong to it too),
 * stopping at the next different label. Clearing only the first line left a
 * repeated label a line or two below, which then surfaced as a fresh run — the
 * reason deleting a section with a repeated label took two presses.
 */
export function removeSectionAt(lines: EditLine[], li: number): EditLine[] | null {
  const label = (lines[li]?.section ?? '').trim();
  if (!label) return null;
  const out = lines.slice();
  for (let index = li; index < lines.length; index++) {
    const at = (lines[index].section ?? '').trim();
    if (at && at !== label) break;
    if (at !== label) continue;
    const next = { ...lines[index] };
    delete next.section;
    out[index] = next;
  }
  return out;
}

/**
 * Mark a line as placed by ear, or clear the mark. The save path carries the
 * flag, and the fixture store keeps only the lines that have it: a time nobody
 * checked must not become the reference a later run is scored against.
 */
export function setLineChecked(lines: EditLine[], index: number, checked: boolean): EditLine[] {
  return lines.map((line, i) => {
    if (i !== index) return line;
    const next = { ...line };
    if (checked) next.checked = true;
    else delete next.checked;
    return next;
  });
}

/** A sidecar as it arrives: every field unknown until it is checked. */
interface RawTimingWord {
  word?: unknown;
  start?: unknown;
  end?: unknown;
  confidence?: unknown;
  source?: unknown;
  layer?: unknown;
}

interface RawTimingLine {
  start?: unknown;
  end?: unknown;
  text?: unknown;
  section?: unknown;
  checked?: unknown;
  layer?: unknown;
  words?: unknown;
}

const LAYERS: VocalLayer[] = ['lead', 'backing', 'adlib'];
const asLayer = (value: unknown): VocalLayer | undefined =>
  LAYERS.includes(value as VocalLayer) ? (value as VocalLayer) : undefined;

export function cloneLines(raw: unknown): EditLine[] {
  if (!Array.isArray(raw)) return [];
  return (
    (raw as RawTimingLine[])
      .map((l: RawTimingLine) => ({
        start: Number(l?.start) || 0,
        end: Number(l?.end) || 0,
        text: typeof l?.text === 'string' ? l.text : '',
        ...(typeof l?.section === 'string' && l.section ? { section: l.section } : {}),
        ...(l?.checked === true ? { checked: true } : {}),
        ...(asLayer(l?.layer) ? { layer: asLayer(l?.layer) } : {}),
        words: Array.isArray(l?.words)
          ? (l.words as RawTimingWord[])
              .map((w: RawTimingWord) => ({
                word: typeof w?.word === 'string' ? w.word : '',
                start: Number(w?.start) || 0,
                end: Number(w?.end) || 0,
                ...(Number.isFinite(Number(w?.confidence))
                  ? { confidence: Number(w.confidence) }
                  : {}),
                ...(typeof w?.source === 'string' ? { source: w.source } : {}),
                ...(asLayer(w?.layer) ? { layer: asLayer(w?.layer) } : {}),
              }))
              .filter((w) => w.word.trim().length > 0)
          : [],
      }))
      // A line with text but no words is kept: it is a real line the aligner timed
      // but never word-timed, and dropping it here used to erase it on the next
      // save. It shows as a plain label and cannot be selected.
      .filter((l: EditLine) => l.words.length > 0 || l.text.trim().length > 0)
  );
}

/**
 * The lines a time span touches.
 *
 * The waveform strip hands a drag to this: the run works on whole lines, so a
 * dragged span has to become the rows it covers rather than a pair of times the
 * server would quietly round to its own idea of a line. A span that covers no
 * row is null, and nothing gets selected.
 */
export function linesInSpan(
  lines: EditLine[],
  start: number,
  end: number,
): { fromLine: number; toLine: number } | null {
  if (!(end > start)) return null;
  let from = -1;
  let to = -1;
  lines.forEach((line, index) => {
    if (!line.words.length) return;
    const lineStart = line.words[0].start;
    const lineEnd = line.words[line.words.length - 1].end;
    if (lineEnd <= start || lineStart >= end) return;
    if (from < 0) from = index;
    to = index;
  });
  return from < 0 ? null : { fromLine: from, toLine: to };
}

/** Index of the last line that has started by `time`, or -1. */
export function lineAtOrBefore(lines: EditLine[], time: number): number {
  let idx = -1;
  for (let i = 0; i < lines.length; i++) if (lines[i].start <= time) idx = i;
  return idx;
}
