// model/words.ts — the edits that work on words: their times, their text, and
// the no-overlap rule that every one of them has to respect.
import { clamp } from '@/utils/format/clamp';
import { MIN_WORD_SEC, NEW_WORD_SEC, round3 } from './constants';
import { withBounds } from './lines';
import { wordOrder } from './selection';
import type { EditLine, EditWord, ResizeOptions, ResizeResult, WordRef } from './types';

/**
 * Replace one word's text, leaving its times where they are.
 *
 * A person types this because the recogniser heard the wrong word, not because
 * the syllable moved, so `source` keeps describing where the timing came from.
 * An empty value is refused: the save path drops blank words, so clearing one
 * would delete it rather than rename it.
 */
export function setWordText(lines: EditLine[], li: number, wi: number, text: string): EditLine[] {
  const current = lines[li]?.words?.[wi];
  const word = text.replace(/\s+/g, ' ').trim();
  if (!current || !word || word === current.word) return lines;
  return lines.map((line, i) => {
    if (i !== li) return line;
    return withBounds({
      ...line,
      words: line.words.map((w, j) => (j === wi ? { ...w, word } : w)),
    });
  });
}

/**
 * Insert a word after `wi` on line `li`; `wi = -1` inserts before the first one.
 *
 * The new word takes the gap to its neighbour, so nothing already placed is
 * overwritten. When the gap is too short it borrows the shortfall from what
 * follows — the same move Auto shift makes for a lengthened word — and it
 * refuses rather than push anything past the end of the audio.
 */
export function addWordAfter(
  lines: EditLine[],
  li: number,
  wi: number,
  text: string,
  opts: { total: number },
): { lines: EditLine[]; at: number } | null {
  const line = lines[li];
  const word = text.replace(/\s+/g, ' ').trim();
  if (!line || !word || wi < -1 || wi > line.words.length - 1) return null;

  const prevEnd = wi >= 0 ? line.words[wi].end : (lines[li - 1]?.words.at(-1)?.end ?? 0);
  const nextStart =
    wi + 1 < line.words.length
      ? line.words[wi + 1].start
      : (lines[li + 1]?.words[0]?.start ?? Infinity);
  const cap = opts.total > 0 ? opts.total : Infinity;

  const gap = nextStart - prevEnd;
  let span = Math.min(NEW_WORD_SEC, gap);
  let push = 0;
  if (!(span >= MIN_WORD_SEC)) {
    span = MIN_WORD_SEC;
    push = Number.isFinite(gap) ? MIN_WORD_SEC - gap : 0;
  }

  const start = round3(Math.max(0, prevEnd));
  const end = round3(Math.min(start + span, cap));
  if (end - start < MIN_WORD_SEC) return null;
  if (push > 0) {
    const lastEnd = lines.at(-1)?.words.at(-1)?.end ?? 0;
    if (lastEnd + push > cap) return null;
  }

  const at = wi + 1;
  const pushed = push > 0 ? pushWordsAfter(lines, li, wi, push) : lines;
  const next = pushed.map((l, i) => {
    if (i !== li) return l;
    return withBounds({
      ...l,
      words: [...l.words.slice(0, at), { word, start, end }, ...l.words.slice(at)],
    });
  });
  return { lines: next, at };
}

/**
 * Cut one word in two at a fraction of its span, both halves keeping the text.
 *
 * This is the missing unit below a word: a syllable sung across two notes is
 * two timings, not one long one. The cut lands at `preferred` when the playhead
 * is inside the word (so the split is where the person is listening) and at the
 * midpoint otherwise. The letters are divided at the same fraction, and the
 * halves keep no `confidence`: the recogniser scored the whole word, not this
 * division.
 *
 * Null means the word cannot be cut: no word there, a span shorter than two
 * minimum words, or a single-letter word whose text cannot be divided.
 */
export function splitWordAt(
  lines: EditLine[],
  li: number,
  wi: number,
  preferred: number | null = null,
): { lines: EditLine[]; at: number } | null {
  const line = lines[li];
  const word = line?.words?.[wi];
  if (!word) return null;
  const text = word.word.trim();
  const span = word.end - word.start;
  if (span < MIN_WORD_SEC * 2 || text.length < 2) return null;

  // A minimum word has to fit on each side, so a split never creates a word the
  // editor would itself refuse to keep.
  const lo = word.start + MIN_WORD_SEC;
  const hi = word.end - MIN_WORD_SEC;
  const inside = preferred != null && preferred > lo && preferred < hi;
  const cut = round3(inside ? preferred! : (word.start + word.end) / 2);

  // The text is divided where the sound is: the same fraction of its letters.
  const letters = Math.max(
    1,
    Math.min(text.length - 1, Math.round(((cut - word.start) / span) * text.length)),
  );
  const head = text.slice(0, letters).trim();
  const tail = text.slice(letters).trim();
  if (!head || !tail) return null;

  const left: EditWord = { word: head, start: word.start, end: cut };
  const right: EditWord = { word: tail, start: cut, end: word.end };
  if (word.layer) {
    left.layer = word.layer;
    right.layer = word.layer;
  }

  const next = lines.map((l, i) =>
    i === li
      ? withBounds({
          ...l,
          words: [...l.words.slice(0, wi), left, right, ...l.words.slice(wi + 1)],
        })
      : l,
  );
  return { lines: next, at: wi };
}

/**
 * Join one word with its neighbour on `dir`, keeping both times as one span.
 *
 * The text is concatenated without a space, which is the inverse of
 * `splitWordAt`: two chips that came from one syllable go back to one word. Two
 * words that were always separate become one word with their letters run
 * together, and can be retyped from the chip if that is not what was meant.
 * Nothing outside the pair moves.
 */
export function mergeWordsAt(
  lines: EditLine[],
  li: number,
  wi: number,
  dir: -1 | 1,
): { lines: EditLine[]; at: number } | null {
  const line = lines[li];
  const other = wi + dir;
  const word = line?.words?.[wi];
  const neighbour = line?.words?.[other];
  if (!word || !neighbour) return null;

  const merged: EditWord = {
    word: dir === -1 ? `${neighbour.word}${word.word}` : `${word.word}${neighbour.word}`,
    start: Math.min(word.start, neighbour.start),
    end: Math.max(word.end, neighbour.end),
  };
  const layer = word.layer ?? neighbour.layer;
  if (layer) merged.layer = layer;

  const at = Math.min(wi, other);
  const words = [...line.words.slice(0, at), merged, ...line.words.slice(at + 2)];
  const next = lines.map((l, i) => (i === li ? withBounds({ ...l, words }) : l));
  return { lines: next, at };
}

/**
 * Remove every referenced word. A line whose words all went has nothing left to
 * say, so it goes with them rather than staying behind with a stale text.
 */
export function deleteWords(lines: EditLine[], refs: WordRef[]): EditLine[] {
  const drop = new Map<number, Set<number>>();
  for (const ref of refs) {
    const gone = drop.get(ref.line) ?? new Set<number>();
    gone.add(ref.word);
    drop.set(ref.line, gone);
  }
  return lines
    .map((line, li) => {
      const gone = drop.get(li);
      if (!gone || gone.size === 0) return line;
      const words = line.words.filter((_w, wi) => !gone.has(wi));
      return words.length > 0 ? withBounds({ ...line, words }) : { ...line, words, text: '' };
    })
    .filter((l) => l.words.length > 0 || l.text.trim().length > 0);
}

/**
 * The nearest legal onset for one word: at or after the previous word's end, and
 * early enough to finish before the next word (or the next line) begins.
 */
export function clampStart(
  line: EditLine,
  wi: number,
  wanted: number,
  span: number,
  nextLineStart: number,
): number {
  const prevEnd = wi > 0 ? line.words[wi - 1].end : 0;
  const nextWordStart = wi + 1 < line.words.length ? line.words[wi + 1].start : Infinity;
  const hardNext = Math.min(nextWordStart, nextLineStart);
  const minStart = Math.max(0, prevEnd);
  const start = Math.max(minStart, wanted);
  if (!Number.isFinite(hardNext)) return start;
  const room = Math.max(MIN_WORD_SEC, hardNext - minStart);
  return Math.min(start, Math.max(minStart, hardNext - Math.min(span, room)));
}

function replaceWord(
  lines: EditLine[],
  li: number,
  wi: number,
  fn: (w: EditWord) => EditWord,
): EditLine[] {
  return lines.map((line, i) => {
    if (i !== li) return line;
    return { ...line, words: line.words.map((w, j) => (j === wi ? fn(w) : w)) };
  });
}

function setWordRange(
  lines: EditLine[],
  li: number,
  wi: number,
  start: number,
  end: number,
): EditLine[] {
  return replaceWord(lines, li, wi, (w) => ({ ...w, start: round3(start), end: round3(end) }));
}

/** Move one word's onset, clamped so it cannot collide with its neighbours. */
export function moveWordTo(lines: EditLine[], li: number, wi: number, wanted: number): EditLine[] {
  const line = lines[li];
  const w = line?.words?.[wi];
  if (!w) return lines;
  const span = Math.max(MIN_WORD_SEC, w.end - w.start);
  const nextLineStart =
    li + 1 < lines.length ? (lines[li + 1]?.words[0]?.start ?? Infinity) : Infinity;
  const nextWordStart = wi + 1 < line.words.length ? line.words[wi + 1].start : Infinity;
  const hardNext = Math.min(nextWordStart, nextLineStart);
  const start = clampStart(line, wi, wanted, span, nextLineStart);
  // Both bounds, not just the line's: a long word squeezed into a short gap
  // used to be drawn over its neighbour until the save repaired it.
  const end = Math.min(
    start + span,
    Number.isFinite(hardNext) ? Math.max(start + MIN_WORD_SEC, hardNext) : start + span,
  );
  return setWordRange(lines, li, wi, start, end);
}

/** Move every word after this one by `delta` seconds, keeping the order. */
function pushWordsAfter(lines: EditLine[], li: number, wi: number, delta: number): EditLine[] {
  if (!delta) return lines;
  const order = wordOrder(lines);
  const from = order.findIndex((o) => o.line === li && o.word === wi);
  if (from < 0 || from === order.length - 1) return lines;
  const moving = new Set(order.slice(from + 1).map((o) => `${o.line}:${o.word}`));
  return lines.map((line, l) =>
    withBounds({
      ...line,
      words: line.words.map((w, w2) => {
        if (!moving.has(`${l}:${w2}`)) return w;
        return { ...w, start: round3(w.start + delta), end: round3(w.end + delta) };
      }),
    }),
  );
}

/**
 * Resize one edge of a word. The left edge stops at the previous word. The
 * right edge stops at the next word unless Auto shift is on, in which case
 * everything after it moves by the overhang instead. Neither can push a word
 * past the end of the track: there is nothing to play there.
 */
export function resizeWordEdge(
  lines: EditLine[],
  li: number,
  wi: number,
  edge: 'left' | 'right',
  wanted: number,
  opts: ResizeOptions,
): ResizeResult | null {
  const line = lines[li];
  const w = line?.words?.[wi];
  if (!w) return null;

  if (edge === 'left') {
    const prevEnd = wi > 0 ? line.words[wi - 1].end : 0;
    const start = round3(clamp(wanted, prevEnd, w.end - MIN_WORD_SEC));
    return { lines: setWordRange(lines, li, wi, start, w.end), start, end: w.end, noRoom: false };
  }

  const nextLineStart =
    li + 1 < lines.length ? (lines[li + 1]?.words[0]?.start ?? Infinity) : Infinity;
  const nextWordStart = wi + 1 < line.words.length ? line.words[wi + 1].start : Infinity;
  const bound = Math.min(nextWordStart, nextLineStart);
  let wantedEnd = Math.max(w.start + MIN_WORD_SEC, wanted);
  if (opts.total > 0) wantedEnd = Math.min(wantedEnd, opts.total);

  let end = wantedEnd;
  let overflow = Number.isFinite(bound) && wantedEnd > bound ? wantedEnd - bound : 0;
  let noRoom = false;
  if (overflow > 0) {
    const lastWordEnd = lines[lines.length - 1]?.words.at(-1)?.end ?? 0;
    const room = opts.total > 0 ? Math.max(0, opts.total - lastWordEnd) : Infinity;
    if (!opts.autoShift || overflow > room) {
      // Off, or nowhere left to push to: stop at the neighbour rather than
      // writing words that would never play.
      end = Math.max(w.start + MIN_WORD_SEC, bound);
      noRoom = !!opts.autoShift;
      overflow = 0;
    }
  }
  let next = setWordRange(lines, li, wi, w.start, end);
  if (overflow > 0) next = pushWordsAfter(next, li, wi, overflow);
  return { lines: next, start: w.start, end, noRoom };
}

/** Every word and line by the same amount, for a uniform offset. */
export function shiftEveryWord(lines: EditLine[], delta: number): EditLine[] {
  return lines.map((line) =>
    withBounds({
      ...line,
      start: round3(Math.max(0, line.start + delta)),
      end: round3(Math.max(MIN_WORD_SEC, line.end + delta)),
      words: line.words.map((w) => ({
        ...w,
        start: round3(Math.max(0, w.start + delta)),
        end: round3(Math.max(MIN_WORD_SEC, w.end + delta)),
      })),
    }),
  );
}

/**
 * Ripple: the selected word and everything after it, by `delta`. The words
 * before it stay put, which is how a drift that starts mid-track gets closed
 * without retyping the part that is already right.
 */
export function shiftFrom(lines: EditLine[], li: number, wi: number, delta: number): EditLine[] {
  const order = wordOrder(lines);
  const from = order.findIndex((o) => o.line === li && o.word === wi);
  if (from < 0) return lines;
  const moving = new Set(order.slice(from).map((o) => `${o.line}:${o.word}`));
  return lines.map((line, l) =>
    withBounds({
      ...line,
      words: line.words.map((w, w2) => {
        if (!moving.has(`${l}:${w2}`)) return w;
        return {
          ...w,
          start: round3(Math.max(0, w.start + delta)),
          end: round3(Math.max(MIN_WORD_SEC, w.end + delta)),
        };
      }),
    }),
  );
}
