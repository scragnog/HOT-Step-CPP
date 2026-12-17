import { useState } from 'react';
import {
  lineSpan,
  linesInSpan,
  type EditLine,
  type SelectionSpan,
  type WordRef,
} from './timingModel';

export function useLyricSelection(lines: EditLine[]) {
  // A selection is a span, not a word: re-alignment works on the lines it
  // touches, and shift-click has to be able to extend it without moving the
  // word the nudge buttons act on.
  const [selection, setSelection] = useState<SelectionSpan | null>(null);
  /**
   * The stretch drawn on the waveform, in seconds, when the selection came from
   * there.
   *
   * Kept apart from the word selection because its edges have to stay where the
   * person put them: a band that snapped to whole words would not move when a
   * handle is dragged past a long word. Every timeline selection clears it, so
   * the two can never point at different stretches of the track.
   */
  const [waveSpan, setWaveSpan] = useState<{ start: number; end: number } | null>(null);
  const selected = selection?.focus ?? null;
  /** The word just added, so its text box takes the cursor once. */
  const [freshWord, setFreshWord] = useState<WordRef | null>(null);

  /** Plain click selects one word; shift-click moves the far end. */
  const selectWord = (ref: WordRef, extend: boolean) => {
    setFreshWord(null);
    setWaveSpan(null);
    setSelection((prev) =>
      extend && prev ? { anchor: prev.anchor, focus: ref } : { anchor: ref, focus: ref },
    );
  };

  /** The line's chip selects every word on it, widening an existing selection. */
  const selectLine = (li: number, extend: boolean) => {
    const span = lineSpan(lines[li], li);
    if (!span) return;
    setFreshWord(null);
    setWaveSpan(null);
    setSelection((prev) => (extend && prev ? { anchor: prev.anchor, focus: span.focus } : span));
  };

  /** Split and merge set one word; they never keep a range alive. */
  const selectSingle = (ref: WordRef | null) => {
    setFreshWord(null);
    setWaveSpan(null);
    setSelection(ref ? { anchor: ref, focus: ref } : null);
  };

  /**
   * Take a section drawn, moved or resized on the waveform.
   *
   * The band is kept exactly as drawn, because it is what the loop replays; the
   * word selection is the lines it covers, because that is what Re-align turns
   * into whole lines. A section over no words still keeps its band — it has
   * simply nothing to align.
   */
  const setWaveSection = (next: { start: number; end: number } | null) => {
    setFreshWord(null);
    setWaveSpan(next);
    if (!next) {
      setSelection(null);
      return;
    }
    const covered = linesInSpan(lines, next.start, next.end);
    const last = covered ? lines[covered.toLine] : null;
    if (!covered || !last?.words.length) {
      setSelection(null);
      return;
    }
    setSelection({
      anchor: { line: covered.fromLine, word: 0 },
      focus: { line: covered.toLine, word: last.words.length - 1 },
    });
  };

  return {
    selection,
    setSelection,
    waveSpan,
    setWaveSpan,
    freshWord,
    setFreshWord,
    selected,
    selectWord,
    selectLine,
    selectSingle,
    setWaveSection,
  };
}
