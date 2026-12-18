import type React from 'react';
import { clamp } from '@/utils/format/clamp';
import {
  ANCHOR_RATIO,
  PLAY_LEAD_SEC,
  setWordText,
  wordOrder,
  type EditLine,
  type WordRef,
} from './timingModel';
import { seek } from '@/audio/engine';

interface Args {
  lines: EditLine[];
  record: () => void;
  setLines: React.Dispatch<React.SetStateAction<EditLine[]>>;
  selected: WordRef | null;
  selectedWord: { start: number; end: number } | null;
  selectWord: (ref: WordRef, extend: boolean) => void;
  scrollerRef: React.RefObject<HTMLDivElement | null>;
  pxPerSec: number;
  currentTime: number;
  frameWord: (start: number, end: number, line: number) => void;
  revealWord: (start: number, line: number) => void;
}

export function useEditorNavigation({
  lines,
  record,
  setLines,
  selected,
  selectedWord,
  selectWord,
  scrollerRef,
  pxPerSec,
  currentTime,
  frameWord,
  revealWord,
}: Args) {
  /**
   * Jump to a word a repair moved: select it, seek just before its onset and
   * scroll it into view. The selection is what makes the word actions row act
   * on it, so the next press of Play from word plays the syllable in question.
   */
  const jumpToWord = (ref: WordRef) => {
    const word = lines[ref.line]?.words?.[ref.word];
    if (!word) return;
    selectWord(ref, false);
    seek(Math.max(0, word.start - PLAY_LEAD_SEC));
    const el = scrollerRef.current;
    if (el) el.scrollLeft = Math.max(0, word.start * pxPerSec - el.clientWidth * ANCHOR_RATIO);
  };

  /**
   * Jump to a section's first line from its chip: the same move a repair row
   * makes, so the timeline scrolls there and the word actions target the line.
   * A line with no words (an instrumental marker) can only seek.
   */
  const jumpToSection = (lineIndex: number) => {
    const line = lines[lineIndex];
    if (!line) return;
    if (line.words.length > 0) {
      jumpToWord({ line: lineIndex, word: 0 });
      return;
    }
    seek(Math.max(0, line.start - PLAY_LEAD_SEC));
    const el = scrollerRef.current;
    if (el) el.scrollLeft = Math.max(0, line.start * pxPerSec - el.clientWidth * ANCHOR_RATIO);
  };

  /**
   * Jump to a preview row's time. A review row can be heard either as the run
   * placed it or as the line is on screen, so this seeks only; whether it is
   * the old or the new time is the row's choice, not this handler's.
   */
  const jumpToTime = (time: number) => {
    seek(Math.max(0, time - PLAY_LEAD_SEC));
    const el = scrollerRef.current;
    if (el) el.scrollLeft = Math.max(0, time * pxPerSec - el.clientWidth * ANCHOR_RATIO);
  };

  /**
   * Retype a word from its chip, leaving its times where they are. Kept apart
   * from `edits.renameWord` because that one acts on the selection: a chip being
   * edited is not always the selection the toolbar would act on.
   */
  const renameWordAt = (ref: WordRef, text: string) => {
    const next = setWordText(lines, ref.line, ref.word, text);
    if (next === lines) return;
    record();
    setLines(next);
  };

  /** Frame the selected word and jump to it on both axes. */
  const frameSelection = () => {
    if (!selectedWord || !selected) return;
    frameWord(selectedWord.start, selectedWord.end, selected.line);
  };

  /** Bring the selected word into view without zooming or moving the playhead. */
  const jumpToSelection = () => {
    if (!selectedWord || !selected) return;
    revealWord(selectedWord.start, selected.line);
  };

  /**
   * Move the selection one word, without moving its timing: walking the words
   * is the other half of placing them, and Ctrl with the arrows keeps the hand
   * on the keys while checking a line by ear. It scrolls only when the word
   * would be off screen, so it does not fight Follow.
   */
  const stepSelection = (dir: 1 | -1) => {
    const order = wordOrder(lines);
    if (order.length === 0) return;
    const at = selected
      ? order.findIndex((ref) => ref.line === selected.line && ref.word === selected.word)
      : -1;
    let index: number;
    if (at >= 0) {
      index = clamp(at + dir, 0, order.length - 1);
    } else {
      // Nothing selected yet: walk from the playhead, not from an end of the
      // track, so a key press lands near where the person is listening.
      const after = order.findIndex(
        (ref) => (lines[ref.line]?.words?.[ref.word]?.start ?? 0) >= currentTime,
      );
      index = after < 0 ? order.length - 1 : dir === 1 ? after : clamp(after - 1, 0, order.length - 1);
    }
    const ref = order[index];
    selectWord(ref, false);
    const word = lines[ref.line]?.words?.[ref.word];
    const el = scrollerRef.current;
    if (!word || !el) return;
    const x = word.start * pxPerSec;
    if (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth - 40) {
      el.scrollLeft = Math.max(0, x - el.clientWidth * ANCHOR_RATIO);
    }
  };

  return {
    jumpToWord,
    jumpToSection,
    jumpToTime,
    renameWordAt,
    frameSelection,
    jumpToSelection,
    stepSelection,
  };
}
