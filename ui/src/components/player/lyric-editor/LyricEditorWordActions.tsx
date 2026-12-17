// LyricEditorWordActions.tsx — the editing scope rows: the line, the word, and
// the timing commands that act on whole runs.
//
// Each row is one scope, named in the same gutter as every other control row in
// the editor, and the buttons inside it are divided into clusters in the order
// the work goes:
//
//   Line    the section label, the whole line's text, merge and split
//   Word    what is selected, the step, the nudge/length/snap commands, the
//           word-level playback, add, delete and the two loops
//   Timing  the two AI passes over whole spans, their licence badge, and the
//           offsets that move every word or everything after the selection
//
// Three rows rather than one long run: eighteen buttons in a single row read as
// a wall, and the one you want is never where you look first. The gutter means
// the first button of each scope starts at the same x.
//
// Each row and each line widget owns its draft state, so this file is only the
// wiring: which line, which word, and which callback goes where. The pieces are
// in `parts/LineRow.tsx`, `parts/WordRow.tsx`, `parts/TimingRow.tsx`,
// `parts/SectionBar.tsx` and `parts/LineField.tsx`.

import React from 'react';
import type { RealignSettings } from '@/storage/lyricEditorSettings';
import type { EditLine, EditWord, LineEditPlan, SectionRun } from './timingModel';
import { LineRow } from './parts/LineRow';
import { TimingRow } from './parts/TimingRow';
import { WordRow } from './parts/WordRow';

export interface LyricEditorWordActionsProps {
  selectedWord: EditWord | null;
  /** Words in the current selection; more than one is a range. */
  selectionCount: number;
  /** The lines the selection touches, or null with nothing selected. */
  selectionLines: { fromLine: number; toLine: number } | null;
  /** From the first selected onset to the last selected end. */
  selectionRange?: { start: number; end: number } | null;
  onRealign: () => void;
  realignDisabled?: boolean;
  /** Re-runs only the statistics pass: seconds, no Whisper and no model. */
  onRepairTimings: () => void;
  repairDisabled?: boolean;
  /** The pass's switches, remembered per track. */
  repairSettings: RealignSettings;
  onRepairSettingsChange: (next: RealignSettings) => void;
  /** The pipeline stage while a run is in flight, for the label beside it. */
  alignStage?: string | null;
  alignError?: string | null;
  /** The line the line tools act on, or -1 when the track has no lines. */
  targetLine: number;
  /** That line's section label, empty when it starts no section. */
  targetSection: string;
  onSectionChange: (section: string) => void;
  /** The line the tools act on, as it is now. Its text is edited as a whole:
   *  retyping a chorus one word at a time is the tedium this replaces. */
  targetLineData: EditLine | null;
  /** Writes a rewritten line, after its diff has been shown and accepted. */
  onApplyLine: (plan: LineEditPlan) => void;
  /** The track's sections, each with the line it starts on. */
  sections?: SectionRun[];
  /** Starts a section at the playhead, named by the label box. */
  onAddSection: (name: string) => void;
  /** Takes a section's label off the line it starts on. */
  onDeleteSection: (lineIndex: number) => void;
  /** Scrolls the timeline to a section's first line, from its chip. */
  onJumpSection: (lineIndex: number) => void;
  /** A word was just added, so the text box should take the cursor. */
  autoFocusWord?: boolean;
  onWordAutoFocus?: () => void;
  /** Inserts a word after the selection, or after the playhead's word. */
  onAddWord: () => void;
  onDeleteWord: () => void;
  /** The committed step, in milliseconds, shared with the offsets and the keys. */
  step: number;
  onStep: (step: number) => void;
  onNudge: (dir: 1 | -1) => void;
  onResize: (dir: 1 | -1) => void;
  /** Cut the selected word in two, keeping the text and the times. */
  onSplitWord: () => void;
  /** Join the selected word with its neighbour on that side. */
  onMergeWord: (dir: -1 | 1) => void;
  canMergeWordPrev: boolean;
  canMergeWordNext: boolean;
  onSnapToPrevious: () => void;
  onStartAtPlayhead: () => void;
  onPlayFromWord: () => void;
  onToggleLoop: () => void;
  loopWord: boolean;
  /** Replays the target line, for checking a phrase rather than a syllable. */
  onToggleLineLoop: () => void;
  loopLine: boolean;
  /** Moves every word by `ms`, for an offset that is wrong throughout. */
  onShiftAll: (ms: number) => void;
  /** Moves the selection and everything after it by `ms`. */
  onShiftFromSelection: (ms: number) => void;
  canMergePrev: boolean;
  canMergeNext: boolean;
  onMerge: (dir: -1 | 1) => void;
  onSplit: () => void;
}

export const LyricEditorWordActions: React.FC<LyricEditorWordActionsProps> = (props) => (
  <>
    <LineRow
      targetLine={props.targetLine}
      targetSection={props.targetSection}
      onSectionChange={props.onSectionChange}
      targetLineData={props.targetLineData}
      onApplyLine={props.onApplyLine}
      sections={props.sections ?? []}
      onAddSection={props.onAddSection}
      onDeleteSection={props.onDeleteSection}
      onJumpSection={props.onJumpSection}
      autoFocusWord={props.autoFocusWord}
      onWordAutoFocus={props.onWordAutoFocus}
      canMergePrev={props.canMergePrev}
      canMergeNext={props.canMergeNext}
      onMerge={props.onMerge}
      onSplit={props.onSplit}
    />
    <WordRow
      selectedWord={props.selectedWord}
      selectionCount={props.selectionCount}
      selectionRange={props.selectionRange}
      targetLine={props.targetLine}
      onAddWord={props.onAddWord}
      onDeleteWord={props.onDeleteWord}
      step={props.step}
      onStep={props.onStep}
      onNudge={props.onNudge}
      onResize={props.onResize}
      onSplitWord={props.onSplitWord}
      onMergeWord={props.onMergeWord}
      canMergeWordPrev={props.canMergeWordPrev}
      canMergeWordNext={props.canMergeWordNext}
      onSnapToPrevious={props.onSnapToPrevious}
      onStartAtPlayhead={props.onStartAtPlayhead}
      onPlayFromWord={props.onPlayFromWord}
      onToggleLoop={props.onToggleLoop}
      loopWord={props.loopWord}
      onToggleLineLoop={props.onToggleLineLoop}
      loopLine={props.loopLine}
    />
    <TimingRow
      onRealign={props.onRealign}
      realignDisabled={props.realignDisabled}
      onRepairTimings={props.onRepairTimings}
      repairDisabled={props.repairDisabled}
      repairSettings={props.repairSettings}
      onRepairSettingsChange={props.onRepairSettingsChange}
      selectionLines={props.selectionLines}
      hasWord={props.selectedWord !== null}
      step={props.step}
      onShiftAll={props.onShiftAll}
      onShiftFromSelection={props.onShiftFromSelection}
      alignStage={props.alignStage}
      alignError={props.alignError}
    />
  </>
);

