// model/selection.ts — which words are selected, and the edits that move the
// whole selection as one block.
import { isPresent } from '@/utils/guards';
import { clamp } from '@/utils/format/clamp';
import { round3 } from './constants';
import { withBounds } from './lines';
import type { EditLine, SelectionSpan, WordRef } from './types';

/** Every word in reading order, as coordinates into `lines`. */
export function wordOrder(lines: EditLine[]): WordRef[] {
  const out: WordRef[] = [];
  lines.forEach((line, l) => line.words.forEach((_w, w) => out.push({ line: l, word: w })));
  return out;
}

function refKeyOf(ref: WordRef): string {
  return `${ref.line}:${ref.word}`;
}

function refIndex(order: WordRef[], ref: WordRef): number {
  return order.findIndex((o) => o.line === ref.line && o.word === ref.word);
}

/** The two ends of a selection in reading order, or null when either is gone. */
export function orderSpan(
  lines: EditLine[],
  span: SelectionSpan,
): { from: WordRef; to: WordRef } | null {
  const order = wordOrder(lines);
  const anchor = refIndex(order, span.anchor);
  const focus = refIndex(order, span.focus);
  if (anchor < 0 || focus < 0) return null;
  return anchor <= focus
    ? { from: order[anchor], to: order[focus] }
    : { from: order[focus], to: order[anchor] };
}

/** Every selected word, in reading order. Empty when the selection is stale. */
export function selectedRefs(lines: EditLine[], span: SelectionSpan | null): WordRef[] {
  if (!span) return [];
  const order = wordOrder(lines);
  const anchor = refIndex(order, span.anchor);
  const focus = refIndex(order, span.focus);
  if (anchor < 0 || focus < 0) return [];
  return order.slice(Math.min(anchor, focus), Math.max(anchor, focus) + 1);
}

/** Membership test that is cheap enough for one Set per render. */
export function selectedKeys(lines: EditLine[], span: SelectionSpan | null): Set<string> {
  return new Set(selectedRefs(lines, span).map(refKeyOf));
}

/** The key used by `selectedKeys`. */
export function refKey(ref: WordRef): string {
  return refKeyOf(ref);
}

/** Selecting a line means selecting every word on it. */
export function lineSpan(line: EditLine, lineIndex: number): SelectionSpan | null {
  if (line.words.length === 0) return null;
  return {
    anchor: { line: lineIndex, word: 0 },
    focus: { line: lineIndex, word: line.words.length - 1 },
  };
}

/** How many words are selected. */
export function spanWordCount(lines: EditLine[], span: SelectionSpan | null): number {
  return selectedRefs(lines, span).length;
}

/** The time the selection covers, from its first onset to its last end. */
export function spanTimeRange(
  lines: EditLine[],
  span: SelectionSpan | null,
): { start: number; end: number } | null {
  const words = selectedRefs(lines, span)
    .map((ref) => lines[ref.line]?.words?.[ref.word])
    .filter(isPresent);
  if (words.length === 0) return null;
  return {
    start: Math.min(...words.map((w) => w.start)),
    end: Math.max(...words.map((w) => w.end)),
  };
}

/**
 * The lines a selection touches, inclusive. Re-alignment works in whole lines,
 * so a selection that starts mid-line widens to that line rather than leaving
 * half of it on the old timings.
 */
export function spanLineRange(
  lines: EditLine[],
  span: SelectionSpan | null,
): { fromLine: number; toLine: number } | null {
  const ordered = span ? orderSpan(lines, span) : null;
  if (!ordered) return null;
  return { fromLine: ordered.from.line, toLine: ordered.to.line };
}

/**
 * The selection as a block: its words in reading order, the word before it and
 * the word after it. Null when nothing is selected or the selection is stale.
 */
function selectionBlock(lines: EditLine[], span: SelectionSpan | null) {
  const refs = selectedRefs(lines, span);
  if (refs.length === 0) return null;
  const order = wordOrder(lines);
  const keys = new Set(refs.map(refKeyOf));
  let first = -1;
  let last = -1;
  order.forEach((o, i) => {
    if (!keys.has(refKeyOf(o))) return;
    if (first < 0) first = i;
    last = i;
  });
  const before = first > 0 ? order[first - 1] : null;
  const after = last >= 0 && last < order.length - 1 ? order[last + 1] : null;
  return {
    refs,
    first: lines[refs[0].line].words[refs[0].word],
    last: lines[refs[refs.length - 1].line].words[refs[refs.length - 1].word],
    prevEnd: before ? lines[before.line].words[before.word].end : null,
    nextStart: after ? lines[after.line].words[after.word].start : null,
  };
}

/** Where the selection has to start to sit against the word before it, or null. */
export function selectionPrevEnd(lines: EditLine[], span: SelectionSpan | null): number | null {
  return selectionBlock(lines, span)?.prevEnd ?? null;
}

/** The selection's first and last word, for the commands that act on its ends. */
export function selectionEnds(
  lines: EditLine[],
  span: SelectionSpan | null,
): { first: WordRef; last: WordRef } | null {
  const refs = selectedRefs(lines, span);
  return refs.length === 0 ? null : { first: refs[0], last: refs[refs.length - 1] };
}

/**
 * Move every selected word by `delta`, keeping their spacing.
 *
 * A command acts on the selection as a block rather than on the word last
 * clicked: nudging eight words that are all early is one gesture, not eight.
 * The block stops when any of its words would collide with a word outside it,
 * so the no-overlap rule still holds across the edges.
 */
export function shiftSelection(
  lines: EditLine[],
  span: SelectionSpan | null,
  delta: number,
): EditLine[] {
  const block = selectionBlock(lines, span);
  if (!block || !delta) return lines;
  const low = Math.max(0, block.prevEnd ?? 0) - block.first.start;
  const high = block.nextStart == null ? Infinity : block.nextStart - block.last.end;
  const move = clamp(delta, low, high);
  if (Math.abs(move) < 1e-9) return lines;

  const moving = new Set(block.refs.map(refKeyOf));
  return lines.map((line, li) => {
    if (!line.words.some((_w, wi) => moving.has(`${li}:${wi}`))) return line;
    return withBounds({
      ...line,
      words: line.words.map((w, wi) =>
        moving.has(`${li}:${wi}`)
          ? { ...w, start: round3(w.start + move), end: round3(w.end + move) }
          : w,
      ),
    });
  });
}

/**
 * A drag of a whole selection: `shiftSelection` plus the end of the audio.
 *
 * The block stops at the words outside it like any other command, and it also
 * stops before the last second of the track, because a drag has no neighbour
 * below the final word to hold it back the way a nudge does.
 */
export function dragSelection(
  lines: EditLine[],
  span: SelectionSpan | null,
  delta: number,
  total: number,
): EditLine[] {
  const block = selectionBlock(lines, span);
  if (!block) return lines;
  const room = total > 0 ? total - block.last.end : Infinity;
  return shiftSelection(lines, span, Math.min(delta, room));
}

/**
 * Where a split's break goes: before the selection's first word, or before the
 * first word at or after the playhead when nothing is selected. -1 when there
 * is nothing to break at.
 *
 * The first word, not the focus. A line chip selects the whole row and leaves
 * the focus on its last word, so resolving the break from the focus cut that
 * word off into a line of its own — a split that looked like it landed on the
 * wrong row. With a range selection the break belongs where the range starts,
 * because that is the word the person pointed at.
 */
export function splitCutAt(
  lines: EditLine[],
  li: number,
  span: SelectionSpan | null,
  time: number,
): number {
  const line = lines[li];
  if (!line) return -1;
  const ends = selectionEnds(lines, span);
  if (ends) return ends.first.line === li ? ends.first.word : -1;
  return line.words.findIndex((w) => w.start >= time);
}
