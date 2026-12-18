// model/review.ts — what the review surfaces: the words worth checking by ear,
// and the rows a re-align run proposes.
import { DOUBT_CONFIDENCE, round3 } from './constants';
import { withBounds } from './lines';
import type { EditLine, EditWord, ProposedLine, WordRef } from './types';

/**
 * The words worth checking by ear, in reading order: the ones the recogniser
 * was unsure of.
 *
 * A missing or zero confidence is an absence, not a doubt — many whisper models
 * report no probability, and zero is how that arrives. Treating it as doubtful
 * would underline the whole track and make the queue useless, so only a real
 * probability below the threshold counts.
 *
 * Ad-libs are deliberately not here. They are marked by `adlibRefs`, but a
 * word the singer really did add is usually the right word, and a queue that
 * walks them teaches the person to delete true lyrics.
 */
export function doubtfulRefs(lines: EditLine[], threshold = DOUBT_CONFIDENCE): WordRef[] {
  const out: WordRef[] = [];
  lines.forEach((line, l) =>
    line.words.forEach((w, i) => {
      if (typeof w.confidence === 'number' && w.confidence > 0 && w.confidence < threshold) {
        out.push({ line: l, word: i });
      }
    }),
  );
  return out;
}

/**
 * The next or previous doubtful word from the current selection or playhead.
 *
 * With a doubtful word selected, stepping moves one place and wraps. With
 * nothing selected, stepping resumes where the person already is: forward finds
 * the first doubtful word at or after the playhead, backward the last one before
 * it. That is what makes the left and right arrows useful before the first
 * click as well as after it.
 */
export function doubtfulStepRef(
  lines: EditLine[],
  doubtful: WordRef[],
  selected: WordRef | null,
  currentTime: number,
  dir: -1 | 1,
): WordRef | null {
  if (doubtful.length === 0) return null;
  const at = selected
    ? doubtful.findIndex((ref) => ref.line === selected.line && ref.word === selected.word)
    : -1;
  if (at >= 0) return doubtful[(at + dir + doubtful.length) % doubtful.length];
  const starts = doubtful.map((ref) => lines[ref.line]?.words?.[ref.word]?.start ?? 0);
  if (dir > 0) {
    const after = starts.findIndex((start) => start >= currentTime);
    return doubtful[after < 0 ? 0 : after];
  }
  let before = -1;
  for (let i = 0; i < starts.length; i++) if (starts[i] < currentTime) before = i;
  return doubtful[before < 0 ? doubtful.length - 1 : before];
}

/** A word shorter than this, at an instant shared with another, is not placed. */
const ROUGH_SPAN_SEC = 0.02;

/**
 * Whether the open timings are too rough to check by ear.
 *
 * After a run the editor's work is listening, so an offer to align again has to
 * be a judgement about the timings and not about how many words doubt happens to
 * report — a track the aligner placed can be full of low confidence and still be
 * the right timing. Three shapes are beyond checking, though:
 *
 *   - no word has a length at all: a lyric sheet with no times on it, which is
 *     what "every line at 0:00" looks like once it reaches the editor;
 *   - most words are stacked on one instant, after a hand edit or a run that
 *     gave up, which is the same piling in a different disguise;
 *   - the words stop long before the track does — inside a fifth of it, on a
 *     track long enough for that to mean something — which is what a run that
 *     only heard the first verse produces.
 *
 * Everything else is left to the doubtful queue. Offering a re-align on a track
 * that is already placed invites throwing good timings away.
 */
export function timingsLookRough(lines: EditLine[], total: number): boolean {
  const words = lines.flatMap((line) => line.words);
  if (words.length < 2) return false;
  const timed = words.filter((w) => w.end - w.start > ROUGH_SPAN_SEC).length;
  if (timed === 0) return true;
  if (timed < words.length / 2) return true;
  const lastEnd = words.reduce((last, w) => Math.max(last, w.end), 0);
  return total > 60 && lastEnd < total * 0.2;
}

/**
 * Words the recogniser heard but the lyric sheet never asked for.
 *
 * Marked on the timeline so an invented word is visible at a glance, and kept
 * out of the doubt queue for the reason above. Deleting or keeping one is a
 * judgement about the performance, not a repair.
 */
export function adlibRefs(lines: EditLine[]): WordRef[] {
  const out: WordRef[] = [];
  lines.forEach((line, l) =>
    line.words.forEach((w, i) => {
      if (w.source === 'ad-lib') out.push({ line: l, word: i });
    }),
  );
  return out;
}

/**
 * A proposed line as an editable one.
 *
 * The tick is deliberately not carried: `checked` means a person listened to
 * this placement, which is exactly what taking the run's version replaces.
 */
function proposedToLine(line: ProposedLine): EditLine {
  const words: EditWord[] = (line.words ?? []).map((word) => ({
    word: word.word,
    start: round3(word.start),
    end: round3(word.end),
    ...(typeof word.confidence === 'number' ? { confidence: word.confidence } : {}),
    ...(word.layer ? { layer: word.layer } : {}),
  }));
  return withBounds({
    start: 0,
    end: 0,
    text: line.text?.trim() || words.map((word) => word.word).join(' '),
    ...(line.section ? { section: line.section } : {}),
    words,
  });
}

/**
 * The sheet a mixed accept writes: the run's row where `take` says so, the one
 * on screen everywhere else.
 *
 * Rows the run produced and the sheet does not have are appended rather than
 * dropped, so a run that found an extra line can be taken without losing it.
 */
export function mergeProposed(
  current: EditLine[],
  proposed: ProposedLine[],
  take: boolean[],
): EditLine[] {
  const out = current.map((line, index) =>
    proposed[index] && take[index] !== false ? proposedToLine(proposed[index]) : line,
  );
  for (let index = current.length; index < proposed.length; index++) {
    if (take[index] !== false) out.push(proposedToLine(proposed[index]));
  }
  return out;
}

/**
 * Whether taking this row would write exactly the line already on screen.
 *
 * Compared as the accept would write it (`proposedToLine`), not as the two
 * payloads are shaped: empty line text normalises to its words, and a word's
 * times are rounded to milliseconds. Timings, text, section, layer and
 * confidence all count — a line whose start and text did not move still changed
 * if a word inside it did, and a new doubt mark is a different sheet.
 */
export function sameProposedLine(line: EditLine, proposed: ProposedLine): boolean {
  const fresh = proposedToLine(proposed);
  const text = line.text?.trim() || line.words.map((word) => word.word).join(' ');
  return (
    round3(line.start) === fresh.start &&
    round3(line.end) === fresh.end &&
    text === fresh.text &&
    (line.section ?? '') === (fresh.section ?? '') &&
    line.words.length === fresh.words.length &&
    line.words.every((word, index) => {
      const other = fresh.words[index];
      return (
        word.word === other.word &&
        round3(word.start) === other.start &&
        round3(word.end) === other.end &&
        (word.layer ?? 'lead') === (other.layer ?? 'lead') &&
        (word.confidence ?? null) === (other.confidence ?? null)
      );
    })
  );
}

/**
 * The proposed rows that are actually changes.
 *
 * A re-align rebuilds every word in its span, so most of the track's rows come
 * back identical; they are not changes and the review must not ask about them.
 * Only the run's own rows are considered: the accept cannot drop a line the run
 * did not produce, because `mergeProposed` keeps it.
 */
export function changedProposedRows(current: EditLine[], proposed: ProposedLine[]): number[] {
  const changed: number[] = [];
  proposed.forEach((fresh, index) => {
    const old = current[index];
    if (!old || !sameProposedLine(old, fresh)) changed.push(index);
  });
  return changed;
}
