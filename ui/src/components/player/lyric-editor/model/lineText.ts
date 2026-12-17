// model/lineText.ts — rewriting a whole line's text, as a plan the editor
// can show before it asks for a yes.
import { isPresent } from '@/utils/guards';
import { MIN_WORD_SEC, round3 } from './constants';
import { withBounds } from './lines';
import type { EditLine, EditWord, LineEditPlan, LineTextChange } from './types';

/**
 * Rewrite a whole line's text, keeping the timings words already have.
 *
 * Words are paired by position: the first new word takes the first word's
 * times, and so on. A line the person shortens keeps its last word until the
 * old end, so the gap after the line does not grow; a line they lengthen splits
 * the last word's own interval between it and the names that follow, because
 * inventing time outside the line would push the next line rather than edit this
 * one. A line with no words at all splits its own span instead.
 *
 * Nothing is written here: the plan is what the editor shows before it asks for
 * a yes, and `null` means there is nothing to ask about — empty text or the text
 * the line already has.
 */
export function planLineText(line: EditLine, lineIndex: number, text: string): LineEditPlan | null {
  if (!line) return null;
  const tokens = text.replace(/\s+/g, ' ').trim().split(' ').filter(isPresent);
  if (!tokens.length) return null;
  const old = line.words;
  if (tokens.length === old.length && tokens.every((token, index) => token === old[index].word))
    return null;

  const added = Math.max(0, tokens.length - old.length);
  const removed = Math.max(0, old.length - tokens.length);
  const tail = old.length > 0 ? old[old.length - 1] : null;
  const spanStart = tail ? tail.start : line.start;
  const spanEnd = tail ? tail.end : line.end;
  // The tail keeps the first slice, so the new words start where its own
  // syllable ended up rather than before it.
  const slices = tail ? added + 1 : Math.max(1, added);
  const slice = Math.max(MIN_WORD_SEC, (spanEnd - spanStart) / slices);

  const words: EditWord[] = [];
  const changes: LineTextChange[] = [];
  let renamed = 0;

  tokens.forEach((token, index) => {
    if (index < old.length) {
      const prev = old[index];
      const changed = token !== prev.word;
      if (changed) renamed += 1;
      words.push(
        changed
          ? // A renamed syllable is not the one the recogniser scored, so its
            // probability no longer describes this word and is dropped.
            (() => {
              const renamed = { ...prev, word: token };
              delete renamed.confidence;
              return renamed;
            })()
          : { ...prev, word: token },
      );
      changes.push(
        changed
          ? { kind: 'renamed', from: prev.word, to: token, start: prev.start, end: prev.end }
          : { kind: 'same', from: token, to: token, start: prev.start, end: prev.end },
      );
      return;
    }
    const start = round3(spanStart + slice * (index - old.length + (tail ? 1 : 0)));
    const end = round3(start + slice);
    words.push({ word: token, start, end });
    changes.push({ kind: 'added', to: token, start, end });
  });

  trimmedTailEnd(words, old, added, spanStart, slice);
  if (removed > 0 && words.length > 0) {
    // The words that went away hand their time to the last one kept, so the line
    // still ends where it did and does not leave a hole for the next line.
    words[words.length - 1] = {
      ...words[words.length - 1],
      end: round3(Math.max(words[words.length - 1].start + MIN_WORD_SEC, old[old.length - 1].end)),
    };
    for (let index = tokens.length; index < old.length; index++) {
      changes.push({
        kind: 'removed',
        from: old[index].word,
        start: old[index].start,
        end: old[index].end,
      });
    }
  }

  return {
    line: lineIndex,
    edited: withBounds({ ...line, text: tokens.join(' '), words }),
    renamed,
    added,
    removed,
    changes,
  };
}

/**
 * Give the tail word the first slice of its own interval when new words follow
 * it. `true` when it was long enough to keep at least the duration floor, the
 * one case where the added words do not need to start earlier.
 */
function trimmedTailEnd(
  words: EditWord[],
  old: EditWord[],
  added: number,
  spanStart: number,
  slice: number,
): boolean {
  if (added <= 0 || old.length === 0 || words.length < old.length) return false;
  const tail = words[old.length - 1];
  const end = round3(spanStart + slice);
  if (end - tail.start < MIN_WORD_SEC) return false;
  words[old.length - 1] = { ...tail, end };
  return true;
}
