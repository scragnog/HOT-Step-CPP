// LineRow.tsx — the Line scope: the section label, the whole line's text and
// the three structural commands.
//
// Kept out of the shell because the scope owns three widgets that each carry
// their own draft state; the shell should only decide what a line is.
import React from 'react';
import { ChevronsDown, ChevronsUp, Scissors } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { BTN, DIVIDER, ROW, ROW_BODY, ROW_LABEL } from '../editorStyles';
import { LineField } from './LineField';
import { SectionBar } from './SectionBar';
import type { EditLine, LineEditPlan, SectionRun } from '../timingModel';

export interface LineRowProps {
  /** The line the line tools act on, or -1 when the track has no lines. */
  targetLine: number;
  /** That line's section label, empty when it starts no section. */
  targetSection: string;
  onSectionChange: (section: string) => void;
  /** The line the tools act on, as it is now. */
  targetLineData: EditLine | null;
  onApplyLine: (plan: LineEditPlan) => void;
  /** The track's sections, each with the line it starts on. */
  sections: SectionRun[];
  onAddSection: (name: string) => void;
  onDeleteSection: (lineIndex: number) => void;
  onJumpSection: (lineIndex: number) => void;
  /** A word was just added, so the text box should take the cursor. */
  autoFocusWord?: boolean;
  onWordAutoFocus?: () => void;
  canMergePrev: boolean;
  canMergeNext: boolean;
  onMerge: (dir: -1 | 1) => void;
  onSplit: () => void;
}

export const LineRow: React.FC<LineRowProps> = ({
  targetLine,
  targetSection,
  onSectionChange,
  targetLineData,
  onApplyLine,
  sections,
  onAddSection,
  onDeleteSection,
  onJumpSection,
  autoFocusWord,
  onWordAutoFocus,
  canMergePrev,
  canMergeNext,
  onMerge,
  onSplit,
}) => {
  const { t } = useTranslation();
  return (
    <div className={ROW}>
      <span className={ROW_LABEL}>{t('lyrics.editor.scopeLine', 'Line')}</span>
      <div className={ROW_BODY}>
        <SectionBar
          key={`${targetLine}:${targetSection}:${sections.length}`}
          line={targetLine}
          section={targetSection}
          onChange={onSectionChange}
          onAdd={onAddSection}
          onDelete={onDeleteSection}
          onJump={onJumpSection}
          sections={sections}
        />
        <LineField
          key={`${targetLine}:${targetLineData?.text ?? ''}`}
          line={targetLineData}
          lineIndex={targetLine}
          onApply={onApplyLine}
          autoFocus={autoFocusWord}
          onAutoFocus={onWordAutoFocus}
        />
        <span className={DIVIDER} />
        <HintButton
          label={t('lyrics.editor.mergePrev', 'Merge previous')}
          info={t(
            'lyrics.editor.mergePrevHint',
            'Folds this line into the one above it. The words are re-sorted by time and the earlier line keeps its section label.',
          )}
          className={BTN}
          onClick={() => onMerge(-1)}
          disabled={!canMergePrev}
        >
          <ChevronsUp size={12} /> {t('lyrics.editor.mergePrev', 'Merge previous')}
        </HintButton>
        <HintButton
          label={t('lyrics.editor.mergeNext', 'Merge next')}
          info={t(
            'lyrics.editor.mergeNextHint',
            'Folds the line below into this one. The words are re-sorted by time and this line keeps its section label.',
          )}
          className={BTN}
          onClick={() => onMerge(1)}
          disabled={!canMergeNext}
        >
          <ChevronsDown size={12} /> {t('lyrics.editor.mergeNext', 'Merge next')}
        </HintButton>
        <HintButton
          label={t('lyrics.editor.split', 'Split line')}
          info={t(
            'lyrics.editor.splitHint',
            'Starts a new line at the selected word, or at the word under the playhead when nothing is selected. The selected word becomes the first word of the new line, so the break lands where that syllable is sung.',
          )}
          className={BTN}
          onClick={onSplit}
        >
          <Scissors size={12} /> {t('lyrics.editor.split', 'Split line')}
        </HintButton>
      </div>
    </div>
  );
};

