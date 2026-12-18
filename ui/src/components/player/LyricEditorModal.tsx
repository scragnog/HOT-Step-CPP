import { toastError, toastInfo } from '@/utils/toast';
// LyricEditorModal.tsx — the editor's shell and the state it composes.
//
// This file is the connector: it reads the sidecar, owns the selection, the step
// and the switches, and wires the hooks to the rows. Everything visible lives in
// `lyric-editor/`, so a row can be read, or changed, without scrolling past the
// others:
//
//   `LyricEditorHeader`      title, save badge, undo/redo, close
//   `LyricPeaks`             the waveform strip for the visible window
//   `LyricEditorTimeline`    ruler, rows, word chips, playhead, paging arrows
//   `LyricEditorWordActions` line tools, the selected word's row, Re-align and
//                            Repair timings
//   `LyricEditorAlignmentReview` the run's diff, per-repair rows and Apply
//   `LyricEditorPreview`     the line being sung, with the View controls beside
//                            it: zoom at its left edge, playhead/jump/frame at
//                            its right
//   `LyricEditorTransport`   play, seek, speed, volume, Follow and Auto shift, with
//                            the File cluster (Auto save, Reload, Save, Export) at
//                            its right end and Export as the last control
//
// Each row owns what only it needs: the header decides the save badge from the
// four facts about the file, the timeline thins its own ruler, the word row
// holds the half-typed step, the transport reads the engine, and the preview
// finds the current line. What is left here is shared: the selection, the
// committed step, the switches, and the three commands that span several hooks
// (close, reload, export).
//
// The behaviour lives beside this file, and belongs there rather than here:
// `timingModel` (clamps, transforms, paging, the ruler, every distance),
// `useEditHistory` (undo), `useTimingEdits` (every word and line change),
// `useLyricSaver` (writing and its revision rules), `useTimelineView` (zoom,
// Follow, paging), `useWordGestures` (dragging, resizing, panning),
// `useWordPlayback` (playing and looping one word), `useVisiblePeaks` (the
// waveform) and `useLyricAlign` (starting a run, following its stage and holding
// the preview until Apply). `lrcSeed` is the one input that is not a sidecar: the
// words of a line-level `.lrc`, spread over the time that file gives each line.
//
// Every button carries the house hover card through `HintButton`, including
// play/pause, so a control explains itself the same way the Auto save switch
// does. Word chips keep a plain title: they are hundreds of drag targets inside
// the scrolling timeline, and their name and times are on the chip and in its
// aria-label.
//
// Words cannot overlap. A move is clamped to the previous word's end and the
// next word's start; a resize either stops at the next word or, with Auto shift,
// pushes the words after it. The save endpoint repairs any overlap the same way,
// so nobody can produce two words fighting for one instant, including through
// the API.
//
// Keys are declared as a list of bindings for the shared `useKeyboardShortcuts`
// (`hooks/`), which owns modifier matching, the focused-field rule and consuming
// the event: Space plays and pauses, left and right move the selected word,
// Ctrl with them walks to the previous and next word, Shift+left/right resizes,
// Ctrl with - and = zooms, Ctrl+Z undoes, Escape closes. On a focused chip F2
// opens its text box. The cards name those keys too.
//
// Edits save themselves about a second after the last change unless Auto save
// is switched off, in which case Save is shown and nothing is written until it
// is pressed. A failed save is not retried on a timer. If the file moved on
// underneath (a crop, a retranscription, another window), the save is refused
// and the footer offers Reload instead of writing stale timings back. The
// backdrop does not close the modal.

import React, { useMemo, useSyncExternalStore } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { getSnapshot as getEngineSnapshot, subscribe as subscribeEngine } from '@/audio/engine';
import { lyricsJsonOptions } from '@/queries/shell-queue/lyrics';
import { LyricEditorAlignmentReview } from './lyric-editor/LyricEditorAlignmentReview';
import { LyricEditorFileControls } from './lyric-editor/LyricEditorFileControls';
import { LyricEditorHeader } from './lyric-editor/LyricEditorHeader';
import { LyricEditorPreview } from './lyric-editor/LyricEditorPreview';
import { LyricEditorTimeline } from './lyric-editor/LyricEditorTimeline';
import { LyricEditorTransport } from './lyric-editor/LyricEditorTransport';
import { LyricEditorWordActions } from './lyric-editor/LyricEditorWordActions';
import { LyricPeaks } from './lyric-editor/LyricPeaks';
import { isWhisperMissing } from './lyric-editor/model/alignRun';
import { WhisperSetup } from './lyric-editor/parts/WhisperSetup';
import { useWordPlayback } from './lyric-editor/useWordPlayback';
import { useEditorWorkspace } from './lyric-editor/useEditorWorkspace';
import { useEditorCommands } from './lyric-editor/useEditorCommands';
import { useEditorNavigation } from './lyric-editor/useEditorNavigation';
import { useEditorLineOps } from './lyric-editor/useEditorLineOps';
import { useDoubtfulQueue } from './lyric-editor/useDoubtfulQueue';
import { useEditorShortcuts } from './lyric-editor/useEditorShortcuts';
import { editorProvenance } from './lyric-editor/editorProvenance';
import {
  selectedRefs,
  spanLineRange,
  spanTimeRange,
  spanWordCount,
  timingsLookRough,
  type EditLine,
} from './lyric-editor/timingModel';
import { Modal } from '@/components/shared/overlays/Modal';

export interface LyricEditorModalProps {
  audioUrl: string;
  title?: string;
  duration: number;
  currentTime: number;
  /** What to open on when the track has no `.lyrics.json`: the words of a
   *  line-level `.lrc`, spread over the time it gives each line. The first save
   *  creates the word sidecar beside the audio. */
  seed?: EditLine[] | null;
  onClose: () => void;
}

export const LyricEditorModal: React.FC<LyricEditorModalProps> = ({
  audioUrl,
  title,
  duration,
  currentTime,
  seed,
  onClose,
}) => {
  const { t } = useTranslation();
  const wordData = useQuery(lyricsJsonOptions(audioUrl)).data ?? null;
  const engine = useSyncExternalStore(subscribeEngine, getEngineSnapshot);

  const {
    lines, canUndo, canRedo, setLines, record, replace, undo, redo,
    selection, setSelection, waveSpan, setWaveSpan, freshWord, setFreshWord,
    selected, selectWord, selectLine, setWaveSection,
    melodyBusy, setMelodyBusy, step, setStep, autoSave, setAutoSave,
    realignSettings, changeRealignSettings, autoShift, setAutoShift,
    scrollerRef, total, selectedWord, dirty, saving, saveError, stale, savedLines,
    save, reload, delayAutosave, alignData, runAlign, runPolishAlign,
    applyAlign, discardAlign, applyMixedAlign, applyAlignLine,
    pxPerSec, scrollLeft, follow, canPageLeft, canPageRight, viewportPx,
    setPxPerSec, zoomBy, setScrollLeft, setFollow, goToPlayhead,
    revealWord, frameWord, jumpViewToTime, pageBy,
    gestureData, gestures, edits, targetLine, targetSection, sectionRunsInTrack, repaired,
  } = useEditorWorkspace({
    audioUrl,
    duration: duration || engine.duration,
    currentTime,
    seed,
    wordData,
  });

  // Checking a range by ear means hearing the range: playback starts at the
  // first selected word and loops to the end of the last one.
  const picked = selectedRefs(lines, selection);
  const pickedFirst = picked[0] ? (lines[picked[0].line]?.words?.[picked[0].word] ?? null) : null;
  const pickedLast =
    picked.length > 1 && picked.at(-1)
      ? (lines[picked.at(-1)!.line]?.words?.[picked.at(-1)!.word] ?? null)
      : null;
  const playbackWord =
    pickedFirst && pickedLast ? { ...pickedFirst, end: pickedLast.end } : selectedWord;

  /** The band on the waveform: the drawn section, or the words' own span. */
  const waveBand = useMemo(
    () => waveSpan ?? (selection ? spanTimeRange(lines, selection) : null),
    [waveSpan, selection, lines],
  );

  const {
    confirmDiscard, setConfirmDiscard, revert, undoEdit, redoEdit,
    reloadFromDisk, requestClose, exportLyrics, convertSectionToMelody,
  } = useEditorCommands({
    audioUrl, title, dirty, stale, saving, savedLines, onClose, save, reload, record,
    setLines, replace, undo, redo, delayAutosave, setSelection, setWaveSpan,
    waveBand, melodyBusy, setMelodyBusy, t,
  });

  // The line loop needs a stable span, or its restart effect re-arms on every
  // render and the audio never gets past the line's first word.
  const targetLineSpan = useMemo(() => {
    const line = targetLine >= 0 ? lines[targetLine] : null;
    return line ? { start: line.start, end: line.end } : null;
  }, [lines, targetLine]);

  const { data: playbackData, ...playback } = useWordPlayback({
    selectedWord: playbackWord,
    span: waveBand,
    line: targetLineSpan,
    currentTime,
  });
  const { loopWord, loopLine } = playbackData;

  const {
    jumpToWord,
    jumpToSection,
    jumpToTime,
    renameWordAt,
    frameSelection,
    jumpToSelection,
    stepSelection,
  } = useEditorNavigation({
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
  });

  const { addWord, mergeLines, toggleChecked } = useEditorLineOps({
    lines, targetLine, setLines, record, edits, setFreshWord, selectWord,
    playing: engine.playing, scrollerRef, pxPerSec, t,
  });

  const {
    doubtful, doubtfulKeys, adlibKeys, doubtfulIndex, doubtfulCurrentKey,
    doubtfulCurrentLabel, autoAlignDoubtful, checkNextDoubtful, checkPrevDoubtful,
  } = useDoubtfulQueue({
    lines, selected, currentTime, jumpToWord, stale, dirty, save, runAlign,
  });

  /**
   * Whether to offer an alignment from the header. The reason this editor can
   * tell is the timings themselves: a sheet split out of line times, or one
   * whose words all share an instant, is not something anyone can check by ear,
   * and "go to the transport and press Re-align" assumes a word was selected
   * first. A track the aligner placed is left alone — its remaining work is
   * listening, which is what the doubtful queue is for.
   */
  // A seeded editor is rough by construction even though its chips have lengths:
  // the words were spread inside line times nobody listened to, which is exactly
  // the case that wants the aligner. Once a sidecar is what is open, the
  // timings themselves decide.
  const roughTimings = useMemo(
    () => timingsLookRough(lines, total) || (!wordData && !!seed?.length),
    [lines, total, wordData, seed],
  );

  /**
   * Repair with the panel's switches. No saved word timings means there is
   * nothing to repair, and the useful run is the full alignment.
   */
  const applyRepair = () => {
    if (wordData) {
      void runPolishAlign(realignSettings);
      return;
    }
    toastInfo(
      t(
        'lyrics.editor.repairNeedsAlign',
        'This track has no saved word timings yet, so there is nothing to repair. Starting a full alignment instead.',
      ),
    );
    void realign();
  };

  /** Re-align the selection, or the whole track with nothing selected. */
  const realign = async () => {
    if (stale) {
      toastError(
        t('lyrics.editor.realignStale', 'The timings changed on disk. Reload before aligning.'),
      );
      return;
    }
    // The server reads the sidecar, so pending placements must land first or the
    // re-aligned lines would replace timings the editor has already moved on.
    if (dirty) await save();
    const linesRange = spanLineRange(lines, selection);
    const times = spanTimeRange(lines, selection);
    // The server picks the lines by time when an index drifted, and it reads
    // those times as `fromStart`/`toStart`; `spanTimeRange` calls them
    // start/end, so spreading it sent keys the run never looked at.
    await runAlign(
      linesRange
        ? { ...linesRange, ...(times ? { fromStart: times.start, toStart: times.end } : {}) }
        : null,
      !linesRange && realignSettings.uniqueRefine
        ? { refineUniqueLines: true }
        : undefined,
    );
  };

  // ── Keyboard ────────────────────────────────────────────────────────────

  useEditorShortcuts({
    requestClose,
    undoEdit,
    redoEdit,
    stepSelection,
    pageBy,
    zoomBy,
    hasSelection: !!selected,
    wordStep: edits.wordStep,
    resizeWordBy: edits.resizeWordBy,
  });

  const provenance = editorProvenance(wordData, seed);

  return (
    <Modal
      onClose={requestClose}
      ariaLabel={t('lyrics.editor.title', 'Lyric editor')}
      closeOnBackdrop={false}
      panelClassName="flex max-h-[94vh] w-[96vw] max-w-[1800px] flex-col overflow-hidden rounded-xl p-0 space-y-0"
    >
      <>
        <LyricEditorHeader
          title={title}
          provenance={provenance}
          save={{ stale, saving, saveError, dirty }}
          busy={alignData.running ? { label: alignData.stage || 'starting' } : null}
          align={
            roughTimings && !alignData.preview
              ? {
                  onAlign: () => {
                    void realign();
                  },
                  aligning: alignData.running,
                  disabled: saving || stale,
                }
              : undefined
          }
          canUndo={canUndo}
          canRedo={canRedo}
          handlers={{ undo: undoEdit, redo: redoEdit }}
          onClose={requestClose}
        />

        {/* A missing whisper-cli is not a bad track: the run cannot start until
            the binary exists, and the message that says so also names the path
            to put it at. The panel is outside the review strip so it survives
            every run and is visible whether or not the Timing row is open. */}
        {alignData.error && isWhisperMissing(alignData.error) && (
          <WhisperSetup reason={alignData.error} />
        )}

        {alignData.preview && (
          <LyricEditorAlignmentReview
            key={alignData.preview.jobId}
            preview={alignData.preview}
            current={lines}
            applying={alignData.applying}
            applied={alignData.preview.applied}
            onApplyNew={() => {
              void applyAlign();
            }}
            onApplyMix={applyMixedAlign}
            onJump={jumpToWord}
            onJumpTime={jumpToTime}
            onFocusLine={(index) => {
              selectLine(index, false);
              // The lanes exist only for the selected line, so a row clicked in
              // the strip has to be brought into view or it is selected off
              // screen. Wait for that selection to render: the selected row may
              // grow into its two-lane form, and the scroll has to measure the
              // row it actually became, not the one it was a frame earlier.
              const line = lines[index];
              if (line) requestAnimationFrame(() => revealWord(line.start, index));
            }}
            onApplyLine={applyAlignLine}
            onDiscard={discardAlign}
          />
        )}

        {/* The waveform never shrinks out of the modal: a preview above it is
            capped and scrolls, so the picture being judged stays visible. */}
        <div className="shrink-0">
          <LyricPeaks
            peaks={engine.peaks}
            total={total}
            pxPerSec={pxPerSec}
            scrollLeft={scrollLeft}
            span={waveBand}
            onSpanChange={setWaveSection}
            scrollerRef={scrollerRef}
            looping={loopWord}
            onLoop={playback.toggleLoop}
            onRealign={() => {
              void realign();
            }}
            // A band over no words has nothing to align, and the whole-track run
            // is what the header's Align button is for.
            realignDisabled={alignData.running || saving || !selection}
            onMelody={() => {
              void convertSectionToMelody();
            }}
            melodyBusy={melodyBusy}
          />
        </div>

        <LyricEditorTimeline
          lines={lines}
          selection={selection}
          onLineSelect={selectLine}
          onLineCheck={toggleChecked}
          onRenameWord={renameWordAt}
          doubtful={doubtfulKeys}
          doubtfulCurrent={doubtfulCurrentKey}
          adlib={adlibKeys}
          repaired={repaired}
          proposed={
            alignData.preview && !alignData.preview.applied
              ? alignData.preview.result.proposed
              : null
          }
          currentTime={currentTime}
          total={total}
          pxPerSec={pxPerSec}
          viewportPx={viewportPx}
          scrollLeft={scrollLeft}
          scrollerRef={scrollerRef}
          onScrollLeft={setScrollLeft}
          onJumpToTime={jumpViewToTime}
          dragLabel={gestureData.dragLabel}
          gestures={gestures}
          canPageLeft={canPageLeft}
          canPageRight={canPageRight}
          onPage={pageBy}
        />

        {/* The sung line sits above the controls: it is feedback on the timing
            rows below it, not another row at the very bottom of the editor. */}
        <LyricEditorPreview
          lines={lines}
          currentTime={currentTime}
          pxPerSec={pxPerSec}
          onZoom={setPxPerSec}
          onZoomBy={zoomBy}
          onGoToPlayhead={goToPlayhead}
          onJumpToSelection={jumpToSelection}
          onFrameSelection={frameSelection}
          hasSelection={!!selectedWord}
        />

        <LyricEditorWordActions
          selectedWord={selectedWord}
          selectionCount={spanWordCount(lines, selection)}
          selectionLines={spanLineRange(lines, selection)}
          selectionRange={waveBand}
          onRealign={() => {
            void realign();
          }}
          realignDisabled={alignData.running || saving}
          // Repair needs timings on disk. With none saved yet there is nothing
          // to repair, and the task the button promises is a full alignment.
          onRepairTimings={applyRepair}
          repairDisabled={alignData.running || saving}
          repairSettings={realignSettings}
          onRepairSettingsChange={changeRealignSettings}
          alignStage={alignData.running ? alignData.stage : null}
          alignError={alignData.error}
          targetLine={targetLine}
          targetSection={targetSection}
          onSectionChange={edits.renameSection}
          onAddSection={edits.addSection}
          onDeleteSection={edits.deleteSection}
          onJumpSection={jumpToSection}
          targetLineData={targetLine >= 0 ? (lines[targetLine] ?? null) : null}
          onApplyLine={edits.applyLinePlan}
          sections={sectionRunsInTrack}
          autoFocusWord={
            !!freshWord && selected?.line === freshWord.line && selected?.word === freshWord.word
          }
          onWordAutoFocus={() => setFreshWord(null)}
          onAddWord={addWord}
          onDeleteWord={edits.deleteWord}
          step={step}
          onStep={setStep}
          onShiftAll={edits.shiftAll}
          onShiftFromSelection={edits.shiftFromSelection}
          onNudge={edits.wordStep}
          onResize={edits.resizeWordBy}
          onSplitWord={edits.splitWord}
          onMergeWord={edits.mergeWord}
          canMergeWordPrev={!!selected && selected.word > 0}
          canMergeWordNext={
            !!selected && selected.word < (lines[selected.line]?.words.length ?? 0) - 1
          }
          onSnapToPrevious={edits.snapToPrevious}
          onStartAtPlayhead={edits.setWordAtPlayhead}
          onPlayFromWord={playback.playFromWord}
          onToggleLoop={playback.toggleLoop}
          loopWord={loopWord}
          onToggleLineLoop={playback.toggleLineLoop}
          loopLine={loopLine}
          canMergePrev={targetLine > 0 && lines.length >= 2}
          canMergeNext={targetLine >= 0 && targetLine < lines.length - 1}
          onMerge={mergeLines}
          onSplit={edits.splitLine}
        />

        <LyricEditorTransport
          currentTime={currentTime}
          total={total}
          follow={follow}
          onFollow={setFollow}
          autoShift={autoShift}
          onAutoShift={setAutoShift}
          doubtfulCount={doubtful.length}
          doubtfulIndex={doubtfulIndex}
          doubtfulCurrentLabel={doubtfulCurrentLabel}
          onPreviousDoubtful={checkPrevDoubtful}
          onCheckDoubtful={checkNextDoubtful}
          onAutoAlignDoubtful={() => void autoAlignDoubtful()}
          autoAlignDoubtfulDisabled={alignData.running || saving || stale}
          right={
            <LyricEditorFileControls
              autoSave={autoSave}
              onAutoSave={setAutoSave}
              stale={stale}
              confirmDiscard={confirmDiscard}
              dirty={dirty}
              saving={saving}
              onReload={() => {
                void reloadFromDisk();
              }}
              onDiscard={onClose}
              onKeepEditing={() => setConfirmDiscard(false)}
              onRevert={revert}
              onSave={() => {
                void save();
              }}
              onExport={() => {
                void exportLyrics();
              }}
              exportDisabled={saving}
            />
          }
        />
      </>
    </Modal>
  );
};
