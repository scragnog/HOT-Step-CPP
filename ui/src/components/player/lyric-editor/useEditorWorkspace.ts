import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { toastSuccess } from '@/utils/toast';
import { useLatest } from '@/hooks/useLatest';
import { scopeFromAudioUrl } from '@/storage/trackScope';
import {
  editorPrefs,
  loadRealignSettings,
  saveRealignSettings,
  type RealignSettings,
} from '@/storage/lyricEditorSettings';
import { useEditHistory } from './useEditHistory';
import { useLyricSelection } from './useLyricSelection';
import { useLyricSaver } from './useLyricSaver';
import { useTimelineView } from './useTimelineView';
import { useTimingEdits } from './useTimingEdits';
import { useWordGestures } from './useWordGestures';
import { useLyricAlign } from './useLyricAlign';
import { REPAIR_REASON } from './alignmentReviewModel';
import {
  STEP_DEFAULT,
  cloneLines,
  mergeProposed,
  sectionRuns,
  type EditLine,
} from './timingModel';

interface EditorWordData {
  lines?: Parameters<typeof cloneLines>[0];
  revision?: unknown;
}

interface Args {
  audioUrl: string;
  duration: number;
  currentTime: number;
  seed?: EditLine[] | null;
  wordData: EditorWordData | null;
}

export function useEditorWorkspace({ audioUrl, duration, currentTime, seed, wordData }: Args) {
  const { t } = useTranslation();

  /**
   * The lines the editor opens on: the sidecar when the track has one, the
   * seeded ones otherwise. Read once — the query above may still be in flight,
   * and the effect below adopts a sidecar that lands later.
   */
  const [initialLines] = useState(() => {
    const fromSidecar = cloneLines(wordData?.lines);
    const fromSeed = cloneLines(seed);
    // A sidecar can carry lines and not one word; that is not something to
    // place, so the seed is only secondary to a sidecar that has words in it.
    return fromSidecar.some((line) => line.words.length > 0)
      ? fromSidecar
      : fromSeed.length > 0
        ? fromSeed
        : fromSidecar;
  });
  // The editor's identity on disk, and the scope its undo history is stored
  // under: the file itself, so a reopen of the same track can offer the stack
  // back and a different track never sees it.
  const trackScope = useMemo(() => scopeFromAudioUrl(audioUrl), [audioUrl]);
  const { data: historyData, ...history } = useEditHistory(initialLines, { scope: trackScope });
  const { lines, linesRef, canUndo, canRedo } = historyData;
  const { setLines, record, reset, replace, undo, redo } = history;

  const {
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
  } = useLyricSelection(lines);
  /** True while a selected section is being cut out and transcribed. */
  const [melodyBusy, setMelodyBusy] = useState(false);
  const [step, setStep] = useState(STEP_DEFAULT);
  const [autoSave, setAutoSave] = useState(() => editorPrefs.autosave.read(true));
  useEffect(() => {
    editorPrefs.autosave.write(autoSave);
  }, [autoSave]);

  // Repair settings are per track: a sparse verse and a legato ballad want
  // different passes. The key is `realign-<track scope>:1`; a missing or older
  // value opens on the documented defaults.
  const [realignSettings, setRealignSettings] = useState<RealignSettings>(() =>
    loadRealignSettings(trackScope),
  );
  const changeRealignSettings = (next: RealignSettings) => {
    setRealignSettings(next);
    saveRealignSettings(trackScope, next);
  };
  // Lengthening a word normally pushes what follows it along, which is what
  // keeps a resize from colliding with the next word.
  const [autoShift, setAutoShift] = useState(true);

  const scrollerRef = useRef<HTMLDivElement>(null);

  const total = duration || lines[lines.length - 1]?.end || 0;
  const selectedWord = selected ? (lines[selected.line]?.words?.[selected.word] ?? null) : null;

  const { data: saveState, ...saver } = useLyricSaver({
    audioUrl,
    lines,
    getLines: () => linesRef.current,
    autoSave,
    // A seeded track has no sidecar to wait for; its first save creates one.
    enabled: !!wordData || !!seed?.length,
    revision: Number(wordData?.revision) || undefined,
  });
  const { dirty, saving, saveError, stale, savedLines } = saveState;
  const { save, adopt, reload, delayAutosave } = saver;

  /**
   * After a run the sidecar on disk is the truth: adopt it and drop the range.
   * `replace`, not `reset`: an Apply is one undoable step, so a diff that turns
   * out wrong is Ctrl+Z away rather than a fresh alignment.
   */
  const refreshAfterAlign = async () => {
    const fresh = await reload();
    replace(fresh.lines);
    setSelection(null);
    setWaveSpan(null);
  };
  const {
    data: alignData,
    run: runAlign,
    runPolish: runPolishAlign,
    apply: applyAlign,
    discard: discardAlign,
    markApplied,
  } = useLyricAlign({ audioUrl, onDone: refreshAfterAlign });

  /**
   * Take the run's sheet line by line.
   *
   * A mix is not the run's output, so it is written as an ordinary edit — one
   * undo entry, saved by the same autosave — rather than through the server's
   * accept, which writes all of it and would attach the run's diagnostics to a
   * sheet they no longer describe.
   */
  const applyMixedAlign = (next: EditLine[], summary: { taken: number; kept: number }) => {
    record();
    setLines(next);
    markApplied();
    toastSuccess(
      t(
        'lyrics.editor.reviewMixed',
        'Took {{taken}} lines from the run and kept {{kept}} as they were',
        summary,
      ),
    );
  };

  /**
   * Take one row of the run now, leaving the other rows undecided.
   *
   * This is an ordinary edit, not the server's accept: one undo entry, saved by
   * the same autosave. The review stays on screen so the rest can be judged on
   * their own evidence, and a later bulk Apply writes only what is still open.
   */
  const applyAlignLine = (lineIndex: number) => {
    const proposed = alignData.preview?.result.proposed;
    if (!proposed?.[lineIndex]) return;
    const take = proposed.map(() => false);
    take[lineIndex] = true;
    record();
    setLines(mergeProposed(lines, proposed, take));
    toastSuccess(
      t('lyrics.editor.reviewLineApplied', 'Took line {{line}} from the run', {
        line: lineIndex + 1,
      }),
    );
  };

  const { data: view, ...timeline } = useTimelineView({
    scrollerRef,
    lines,
    currentTime,
    total,
    // A section drawn on the waveform is what the person is looking at, and the
    // word selection it makes covers whole lines: its last word can sit well
    // past the band's end, so anchoring there zoomed the band out of the window.
    anchorTime: waveSpan
      ? (waveSpan.start + waveSpan.end) / 2
      : (selectedWord?.start ?? currentTime),
  });
  const { pxPerSec, scrollLeft, follow, canPageLeft, canPageRight, viewportPx } = view;
  const {
    setPxPerSec,
    zoomBy,
    setScrollLeft,
    setFollow,
    goToPlayhead,
    revealWord,
    frameWord,
    jumpToTime: jumpViewToTime,
    releaseFollow,
    pageBy,
  } = timeline;

  // The sidecar can land after the modal opens (slow disk, first read).
  const seeded = useRef(!!wordData);
  const seedRef = useLatest(seed);
  const resetRef = useLatest(reset);
  const adoptRef = useLatest(adopt);
  useEffect(() => {
    if (seeded.current || !wordData) return;
    seeded.current = true;
    const next = cloneLines(wordData.lines);
    // Same rule as the opening state: a wordless sidecar does not replace the
    // seeded lines someone is already placing against.
    if (seedRef.current?.length && !next.some((line) => line.words.length > 0)) return;
    resetRef.current(next);
    adoptRef.current(next, Number(wordData.revision) || 0);
  }, [wordData, seedRef, resetRef, adoptRef]);

  const { data: gestureData, ...gestures } = useWordGestures({
    lines,
    setLines,
    record,
    onSelect: selectWord,
    selection,
    pxPerSec,
    autoShift,
    total,
    follow,
    onPanWhileFollowing: releaseFollow,
    scrollerRef,
  });

  const { data: editData, ...edits } = useTimingEdits({
    lines,
    setLines,
    record,
    selected,
    selection,
    onSelect: selectSingle,
    step,
    currentTime,
    autoShift,
    total,
  });
  const { targetLine } = editData;
  const targetSection = targetLine >= 0 ? (lines[targetLine]?.section ?? '') : '';

  /**
   * The track's sections, in order, each with the line it starts on.
   *
   * A section is a label on a line, not a row of its own, so this is what the
   * add and delete buttons act on: the run start is the line whose label has to
   * come off, and a chorus that comes back is listed once per appearance.
   */
  const sectionRunsInTrack = useMemo(() => sectionRuns(lines), [lines]);

  /**
   * The words a just-applied pass moved, keyed `line:word`.
   *
   * Only while the array still is the one that was applied: the repairs are
   * positions, and the first edit, merge or delete renumbers them, so a mark
   * that outlived an edit would point at the wrong syllable.
   */
  const repaired = useMemo(() => {
    const marks = new Map<string, string>();
    if (!alignData.preview?.applied || dirty) return marks;
    for (const repair of alignData.preview.result.repairs ?? []) {
      marks.set(`${repair.line}:${repair.word}`, REPAIR_REASON[repair.reason] ?? repair.reason);
    }
    return marks;
  }, [alignData.preview, dirty]);

  return {
    lines,
    canUndo,
    canRedo,
    setLines,
    record,
    replace,
    undo,
    redo,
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
    melodyBusy,
    setMelodyBusy,
    step,
    setStep,
    autoSave,
    setAutoSave,
    realignSettings,
    changeRealignSettings,
    autoShift,
    setAutoShift,
    scrollerRef,
    total,
    selectedWord,
    dirty,
    saving,
    saveError,
    stale,
    savedLines,
    save,
    reload,
    delayAutosave,
    alignData,
    runAlign,
    runPolishAlign,
    applyAlign,
    discardAlign,
    applyMixedAlign,
    applyAlignLine,
    pxPerSec,
    scrollLeft,
    follow,
    canPageLeft,
    canPageRight,
    viewportPx,
    setPxPerSec,
    zoomBy,
    setScrollLeft,
    setFollow,
    goToPlayhead,
    revealWord,
    frameWord,
    jumpViewToTime,
    pageBy,
    gestureData,
    gestures,
    edits,
    targetLine,
    targetSection,
    sectionRunsInTrack,
    repaired,
  };
}
