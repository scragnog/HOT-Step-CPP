import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { toastError } from '@/utils/toast';
import {
  adlibRefs,
  doubtfulRefs,
  doubtfulStepRef,
  refKey,
  type EditLine,
  type WordRef,
} from './timingModel';

interface Args {
  lines: EditLine[];
  selected: WordRef | null;
  currentTime: number;
  jumpToWord: (ref: WordRef) => void;
  stale: boolean;
  dirty: boolean;
  save: () => Promise<void>;
  runAlign: (range: {
    fromLine: number;
    toLine: number;
    fromStart?: number;
    toStart?: number;
  }) => Promise<void>;
}

export function useDoubtfulQueue({
  lines,
  selected,
  currentTime,
  jumpToWord,
  stale,
  dirty,
  save,
  runAlign,
}: Args) {
  const { t } = useTranslation();
  /**
   * The words the aligner was least sure of, in reading order. They are
   * underlined on the timeline and the transport's buttons walk them: the run
   * already knows where it was weak, and that list is the shortest way to spend
   * a minute of listening.
   */
  const doubtful = useMemo(() => doubtfulRefs(lines), [lines]);
  // Ad-libs are marked but never queued: they are the singer's own additions,
  // so walking them as "check this" mostly teaches people to delete true words.
  const adlib = useMemo(() => adlibRefs(lines), [lines]);
  const doubtfulKeys = useMemo(() => new Set(doubtful.map(refKey)), [doubtful]);
  const adlibKeys = useMemo(() => new Set(adlib.map(refKey)), [adlib]);

  /** Where the selection is in the queue, or -1 when it is not doubtful. */
  const doubtfulIndex = useMemo(
    () =>
      selected
        ? doubtful.findIndex((ref) => ref.line === selected.line && ref.word === selected.word)
        : -1,
    [doubtful, selected],
  );
  const doubtfulCurrentKey =
    doubtfulIndex >= 0 && selected ? refKey(selected) : null;

  /** The lines the queue spans, for the selection-alignment auto pass. */
  const doubtfulAlignRange = useMemo(() => {
    if (doubtful.length === 0) return null;
    const first = doubtful[0];
    const last = doubtful[doubtful.length - 1];
    const fromLine = lines[first.line];
    const toLine = lines[last.line];
    if (!fromLine || !toLine) return null;
    return { fromLine: first.line, toLine: last.line, fromStart: fromLine.start, toStart: toLine.start };
  }, [doubtful, lines]);

  const current = doubtfulIndex >= 0 ? doubtful[doubtfulIndex] : null;
  const currentWord = current ? lines[current.line]?.words?.[current.word] : undefined;
  const doubtfulCurrentLabel =
    current && currentWord
      ? t('lyrics.editor.doubtfulCurrentLabel', 'Doubtful {{index}} of {{count}}: “{{word}}” on line {{line}}', {
          index: doubtfulIndex + 1,
          count: doubtful.length,
          word: currentWord.word,
          line: current.line + 1,
        })
      : undefined;

  /**
   * Selection-align the span that holds the doubtful words. The server crops
   * only that span and its statistics pass reuses repeated lines, same-word
   * peers from other sections with a matching sound profile, and voiced onsets.
   */
  const autoAlignDoubtful = async () => {
    if (!doubtfulAlignRange) return;
    if (stale) {
      toastError(
        t('lyrics.editor.realignStale', 'The timings changed on disk. Reload before aligning.'),
      );
      return;
    }
    if (dirty) await save();
    await runAlign(doubtfulAlignRange);
  };

  /** Walk forward through the doubtful words, wrapping. */
  const checkNextDoubtful = () => {
    const next = doubtfulStepRef(lines, doubtful, selected, currentTime, 1);
    if (next) jumpToWord(next);
  };

  /** Walk backward through the doubtful words, wrapping. */
  const checkPrevDoubtful = () => {
    const prev = doubtfulStepRef(lines, doubtful, selected, currentTime, -1);
    if (prev) jumpToWord(prev);
  };

  return {
    doubtful,
    adlib,
    doubtfulKeys,
    adlibKeys,
    doubtfulIndex,
    doubtfulCurrentKey,
    doubtfulAlignRange,
    doubtfulCurrentLabel,
    autoAlignDoubtful,
    checkNextDoubtful,
    checkPrevDoubtful,
  };
}
