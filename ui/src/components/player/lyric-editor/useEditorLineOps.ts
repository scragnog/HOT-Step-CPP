import type React from 'react';
import type { TFunction } from 'i18next';
import { toastInfo } from '@/utils/toast';
import { ANCHOR_RATIO, PLAY_LEAD_SEC, setLineChecked, type EditLine, type WordRef } from './timingModel';
import { seek } from '@/audio/engine';

interface Args {
  lines: EditLine[];
  targetLine: number;
  setLines: React.Dispatch<React.SetStateAction<EditLine[]>>;
  record: () => void;
  edits: {
    addWord: () => WordRef | null;
    mergeLine: (dir: -1 | 1) => void;
  };
  setFreshWord: (word: WordRef | null) => void;
  selectWord: (ref: WordRef, extend: boolean) => void;
  playing: boolean;
  scrollerRef: React.RefObject<HTMLDivElement | null>;
  pxPerSec: number;
  t: TFunction;
}

export function useEditorLineOps({
  lines,
  targetLine,
  setLines,
  record,
  edits,
  setFreshWord,
  selectWord,
  playing,
  scrollerRef,
  pxPerSec,
  t,
}: Args) {
  /** Add a word, then hand the cursor to its box so typing replaces the placeholder. */
  const addWord = () => {
    const at = edits.addWord();
    if (at) setFreshWord(at);
  };

  /**
   * Merging across a section boundary is legal but lossy: one label goes. It is
   * said out loud with both names instead of refused, because a line that
   * straddles a chorus is a real thing to have to represent.
   */
  const mergeLines = (dir: -1 | 1) => {
    const from = lines[targetLine]?.section?.trim();
    const to = lines[targetLine + dir]?.section?.trim();
    edits.mergeLine(dir);
    if (from && to && from !== to) {
      toastInfo(
        t(
          'lyrics.editor.mergeSections',
          'Merged [{{from}}] with [{{to}}]: the line keeps [{{from}}]. Use the section field if it should read otherwise.',
          { from, to },
        ),
      );
    }
  };

  /**
   * Tick a line as placed by ear, and move on to the next one.
   *
   * The tick ends a check, so the next thing the person needs is the next line
   * ready to play: selecting its first word and seeking just before it turns
   * "listen, tick, find the next line" into "listen, tick". Ticking off does not
   * move anything — it is a correction, not a step in the loop.
   */
  const toggleChecked = (li: number) => {
    const line = lines[li];
    if (!line) return;
    const turningOn = !line.checked;
    record();
    setLines((prev) => setLineChecked(prev, li, turningOn));
    if (!turningOn) return;
    const next = lines[li + 1]?.words?.[0];
    if (!next) return;
    selectWord({ line: li + 1, word: 0 }, false);
    // While it is playing, seeking would skip the music being judged; the
    // selection simply moves on and the audio carries the next line in.
    if (!playing) seek(Math.max(0, next.start - PLAY_LEAD_SEC));
    const el = scrollerRef.current;
    if (el) el.scrollLeft = Math.max(0, next.start * pxPerSec - el.clientWidth * ANCHOR_RATIO);
  };

  return { addWord, mergeLines, toggleChecked };
}
