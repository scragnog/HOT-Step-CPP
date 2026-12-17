// WordRow.tsx — the Word scope: what is selected, the step, the timing
// commands, the word-level playback and the two loops.
//
// The step box's draft lives here rather than in the editor's shell. Nothing
// else can type into it, so the half-typed value is this row's private state;
// only the committed number travels up, through `onStep`. The clamping rule is
// `timingModel`'s `clampStep`, so the range is one definition for the box and
// the keyboard that reads the same step.
import React, { useState } from 'react';
import { ArrowLeftToLine, ChevronsLeft, ChevronsRight, Play, Plus, Scissors, Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { BTN, DIVIDER, ROW, ROW_BODY, ROW_LABEL } from '../editorStyles';
import {
  MIN_WORD_SEC,
  STEP_MAX,
  STEP_MIN,
  clampStep,
  fmt,
  type EditWord,
} from '../timingModel';
import { formatDecimal } from '@/utils/format/format';

export interface WordRowProps {
  selectedWord: EditWord | null;
  /** Words in the current selection; more than one is a range. */
  selectionCount: number;
  /** From the first selected onset to the last selected end. */
  selectionRange?: { start: number; end: number } | null;
  targetLine: number;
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
}

export const WordRow: React.FC<WordRowProps> = ({
  selectedWord,
  selectionCount,
  selectionRange,
  targetLine,
  onAddWord,
  onDeleteWord,
  step,
  onStep,
  onNudge,
  onResize,
  onSplitWord,
  onMergeWord,
  canMergeWordPrev,
  canMergeWordNext,
  onSnapToPrevious,
  onStartAtPlayhead,
  onPlayFromWord,
  onToggleLoop,
  loopWord,
  onToggleLineLoop,
  loopLine,
}) => {
  const { t } = useTranslation();
  // What is typed, until it is committed. Typing 100 no longer passes through
  // 1 and 10, because the value is read on blur or Enter.
  const [draft, setDraft] = useState(String(step));

  const commitStep = () => {
    const value = clampStep(Number(draft));
    setDraft(String(value));
    onStep(value);
  };

  // A word needs two minimum words of span and at least two letters to become
  // two words; the handler refuses the same cases with a reason, but a button
  // that cannot act should not look as if it can.
  const canSplit =
    !!selectedWord &&
    selectedWord.end - selectedWord.start >= MIN_WORD_SEC * 2 &&
    selectedWord.word.trim().length >= 2;

  const deleteLabel =
    selectionCount > 1
      ? t('lyrics.editor.deleteWords', 'Delete {{count}} words', { count: selectionCount })
      : t('lyrics.editor.deleteWord', 'Delete word');

  // A selection is what the loop replays, so the label says which one it will
  // be rather than promising a single word it is not going to play.
  const loopLabel =
    selectionCount > 1
      ? t('lyrics.editor.loopSelection', 'Loop {{count}} words', { count: selectionCount })
      : t('lyrics.editor.loop', 'Loop word');

  // A range shows what the commands act on: the span, not the focus word.
  const fromSec =
    selectionCount > 1 && selectionRange ? selectionRange.start : (selectedWord?.start ?? 0);
  const toSec =
    selectionCount > 1 && selectionRange ? selectionRange.end : (selectedWord?.end ?? 0);

  return (
    <div className={ROW}>
      <span className={ROW_LABEL}>{t('lyrics.editor.scopeWord', 'Word')}</span>
      <div className={ROW_BODY}>
        {selectedWord ? (
          <>
            {selectionCount > 1 && (
              <ParamLabel
                label={t('lyrics.editor.range', 'Selection')}
                info={t(
                  'lyrics.editor.rangeHint',
                  'Shift-click another word to extend the selection. Re-align works on whole lines.',
                )}
              >
                <span className="rounded bg-pink-500/15 px-1.5 py-0.5 font-semibold text-pink-300">
                  {selectionCount} {t('lyrics.editor.words', 'words')}
                </span>
              </ParamLabel>
            )}
            <span className="font-mono tabular-nums">
              {fmt(fromSec)} → {fmt(toSec)}
            </span>
            <span className="tabular-nums opacity-50">
              ({formatDecimal(toSec - fromSec, 2)}s)
            </span>
            <span className={DIVIDER} />
            <ParamLabel
              label={t('lyrics.editor.step', 'Step')}
              info={t(
                'lyrics.editor.stepInfo',
                'How far the nudge, length and ripple buttons move a word, in milliseconds. Applied when you leave the box or press Enter, so typing a three-digit value does not step through one and ten.',
              )}
            >
              <input
                type="number"
                min={STEP_MIN}
                max={STEP_MAX}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onBlur={commitStep}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.currentTarget.blur();
                  }
                }}
                className="w-14 rounded border border-zinc-300 bg-transparent px-1 py-0.5 text-center dark:border-white/10"
                aria-label={t('lyrics.editor.step', 'Nudge step in milliseconds')}
              />
            </ParamLabel>
            <span className="opacity-60">ms</span>
            <HintButton
              label={t('lyrics.editor.nudgeEarlier', 'Move earlier')}
              info={t(
                'lyrics.editor.shiftEarlierHint',
                'Moves this word earlier by the step. It stops at the end of the word before it, so two words never share an instant. Left arrow does the same.',
              )}
              className={BTN}
              onClick={() => onNudge(-1)}
            >
              -{step}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.nudgeLater', 'Move later')}
              info={t(
                'lyrics.editor.shiftLaterHint',
                'Moves this word later by the step, stopping before the next word. Right arrow does the same.',
              )}
              className={BTN}
              onClick={() => onNudge(1)}
            >
              +{step}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.shorter', 'Shorten')}
              info={t(
                'lyrics.editor.shorterHint',
                'Makes this word end earlier by the step. It cannot end before it starts, and the next word does not move. Shift+Left arrow does the same.',
              )}
              className={BTN}
              onClick={() => onResize(-1)}
            >
              {t('lyrics.editor.len', 'Len')} -{step}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.longer', 'Lengthen')}
              info={t(
                'lyrics.editor.longerHint',
                'Makes this word last longer by the step. With Auto shift on, everything after it moves later by the overhang; off, it stops at the next word. Shift+Right arrow does the same.',
              )}
              className={BTN}
              onClick={() => onResize(1)}
            >
              {t('lyrics.editor.len', 'Len')} +{step}
            </HintButton>
            <span className={DIVIDER} />
            <HintButton
              label={t('lyrics.editor.splitWord', 'Split word')}
              info={t(
                'lyrics.editor.splitWordHint',
                'Cuts this word in two at the playhead, or halfway through when the playhead is elsewhere. Each half keeps its share of the letters and gets its own times, so one syllable sung across two notes can be placed as it is sung. Use Merge to put them back.',
              )}
              className={BTN}
              onClick={onSplitWord}
              disabled={!canSplit}
            >
              <Scissors size={12} /> {t('lyrics.editor.splitWord', 'Split word')}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.mergeWordPrev', 'Merge with previous')}
              info={t(
                'lyrics.editor.mergeWordPrevHint',
                'Joins this word with the one before it: the text is concatenated and the times cover both. Used on two chips that are really one syllable. Nothing else moves.',
              )}
              className={BTN}
              onClick={() => onMergeWord(-1)}
              disabled={!canMergeWordPrev}
            >
              <ChevronsLeft size={12} /> {t('lyrics.editor.mergeLeft', 'Merge left')}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.mergeWordNext', 'Merge with next')}
              info={t(
                'lyrics.editor.mergeWordNextHint',
                'Joins this word with the one after it: the text is concatenated and the times cover both. Used on two chips that are really one syllable. Nothing else moves.',
              )}
              className={BTN}
              onClick={() => onMergeWord(1)}
              disabled={!canMergeWordNext}
            >
              {t('lyrics.editor.mergeRight', 'Merge right')} <ChevronsRight size={12} />
            </HintButton>
            <span className={DIVIDER} />
            <HintButton
              label={t('lyrics.editor.snap', 'Snap to prev')}
              info={t(
                'lyrics.editor.snapHint',
                'Starts this word exactly where the previous word ends, across a line break too. The fix for a word that landed with a gap before it.',
              )}
              className={BTN}
              onClick={onSnapToPrevious}
            >
              <ArrowLeftToLine size={12} /> {t('lyrics.editor.snap', 'Snap to prev')}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.setStart', 'Start at playhead')}
              info={t(
                'lyrics.editor.setStartInfo',
                'Moves this word\u2019s onset to the playhead, clamped like any move: after the previous word and early enough to finish before the next one.',
              )}
              className={BTN}
              onClick={onStartAtPlayhead}
            >
              {t('lyrics.editor.setStart', 'Start at playhead')}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.playFrom', 'Play from word')}
              info={t(
                'lyrics.editor.playFromHint',
                'Seeks a quarter second before this word and plays, so a check starts on the syllable instead of a minute earlier.',
              )}
              className={BTN}
              onClick={onPlayFromWord}
            >
              <Play size={12} /> {t('lyrics.editor.playFrom', 'Play from word')}
            </HintButton>
            <HintButton
              label={deleteLabel}
              info={t(
                'lyrics.editor.deleteWordHint',
                'Removes every selected word. A line that loses all of its words goes with them; the last word of the track is kept, so the lyrics cannot end up empty.',
              )}
              className={BTN}
              onClick={onDeleteWord}
            >
              <Trash2 size={12} /> {deleteLabel}
            </HintButton>
          </>
        ) : (
          // An empty row reads as broken; say what to do instead.
          <span className="opacity-60">
            {t('lyrics.editor.noWord', 'Select a word on the timeline to edit its timing')}
          </span>
        )}
        <span className={DIVIDER} />
        <HintButton
          label={t('lyrics.editor.addWord', 'Add word')}
          info={t(
            'lyrics.editor.addWordHint',
            'Inserts a word after the selected one, or after the word the playhead is on, and puts the cursor in its box so you can type over the placeholder. It takes the gap to the next word; if that gap is too short, the words after it move along by the shortfall.',
          )}
          className={BTN}
          onClick={onAddWord}
          disabled={targetLine < 0}
        >
          <Plus size={12} /> {t('lyrics.editor.addWord', 'Add word')}
        </HintButton>
        {/* The loop toggles live outside the selection branch: a loop that is on
            has to stay clickable when the selection moves on or is cleared, or
            the only way to silence it is closing the editor. */}
        <span className={DIVIDER} />
        <HintButton
          label={loopLabel}
          info={t(
            'lyrics.editor.loopHint',
            'Replays the selected word, or the whole selection when several are selected, until it is switched off. Arming it seeks just before the start, and the loop restarts whenever playback passes the end. It stays here while it is on, so clearing the selection never traps you with a loop you cannot switch off.',
          )}
          className={`${BTN} ${loopWord ? 'border-pink-400 text-pink-400' : ''}`}
          onClick={onToggleLoop}
          disabled={!selectedWord && !loopWord}
          ariaPressed={loopWord}
        >
          {loopLabel}
        </HintButton>
        <HintButton
          label={t('lyrics.editor.loopLine', 'Loop line')}
          info={t(
            'lyrics.editor.loopLineHint',
            'Replays the line the tools above act on, from a fifth of a second before its first word. Clicking a row and arming this is a two-click check of a phrase; Loop word does the same for one syllable, and arming either releases the other. It stays here while it is on, including when nothing is selected.',
          )}
          className={`${BTN} ${loopLine ? 'border-pink-400 text-pink-400' : ''}`}
          onClick={onToggleLineLoop}
          disabled={targetLine < 0 && !loopLine}
          ariaPressed={loopLine}
        >
          {t('lyrics.editor.loopLine', 'Loop line')}
        </HintButton>
      </div>
    </div>
  );
};

