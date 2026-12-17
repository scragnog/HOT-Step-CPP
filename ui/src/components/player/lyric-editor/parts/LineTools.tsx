// LineTools.tsx — what sits in the gutter of one timeline row: tick it as
// placed by ear, select its words, and name its layer when it is not the lead.
//
// The two buttons are one per line, so they use the house hover card like every
// other button in the editor; the badge is a label, not a control.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import type { EditLine } from '../timingModel';

export interface LineToolsProps {
  lineIndex: number;
  line: EditLine;
  /** These controls sit on the current-word lane of the row. */
  laneTop: number;
  pxPerSec: number;
  /** The row's layer, from `model/layers.ts`; the badge shows the non-lead ones. */
  layer: 'lead' | 'backing' | 'adlib';
  onLineCheck: (lineIndex: number) => void;
  /** Select every word on a line; `extend` is a shift-click. */
  onLineSelect: (lineIndex: number, extend: boolean) => void;
}

export const LineTools: React.FC<LineToolsProps> = ({
  lineIndex,
  line,
  laneTop,
  pxPerSec,
  layer,
  onLineCheck,
  onLineSelect,
}) => {
  const { t } = useTranslation();
  if (line.words.length === 0) return null;

  return (
    <>
      <div
        className="pointer-events-auto absolute z-10"
        style={{ top: 8 + laneTop, left: Math.max(0, line.start * pxPerSec - 34) }}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <HintButton
          label={t('lyrics.editor.markCheckedLabel', 'Placed by ear')}
          info={t(
            'lyrics.editor.markCheckedInfo',
            'Tick a line once you have listened to it and its timing is right. A re-align keeps a ticked line’s words where they are and moves the other words around them, and only ticked lines are saved to the alignment fixtures — an unticked line is a machine guess, not a reference.',
          )}
          onClick={() => onLineCheck(lineIndex)}
          ariaLabel={t('lyrics.editor.markChecked', 'Mark this line as placed by ear')}
          ariaPressed={!!line.checked}
          className={`flex h-[14px] w-[14px] items-center justify-center rounded border text-[9px] leading-none ${
            line.checked
              ? 'border-emerald-400 bg-emerald-500/20 text-emerald-500'
              : 'border-zinc-300 bg-white/80 text-zinc-400 hover:border-emerald-400 hover:text-emerald-500 dark:border-white/15 dark:bg-zinc-900/80'
          }`}
        >
          ✓
        </HintButton>
      </div>
      <div
        className="pointer-events-auto absolute z-10"
        style={{ top: 8 + laneTop, left: Math.max(0, line.start * pxPerSec - 16) }}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <HintButton
          label={t('lyrics.editor.selectLineLabel', 'Select line')}
          info={t(
            'lyrics.editor.selectLine',
            'Selects every word on this line, which is the span Re-align works on. Shift-click another line to extend the selection.',
          )}
          onClick={(e) => onLineSelect(lineIndex, e.shiftKey)}
          ariaLabel={t('lyrics.editor.selectLineAria', 'Select every word on this line')}
          className="flex h-[14px] w-[14px] items-center justify-center rounded border border-zinc-300 bg-white/80 text-[9px] leading-none text-zinc-500 hover:border-pink-400 hover:text-pink-500 dark:border-white/15 dark:bg-zinc-900/80 dark:text-zinc-400"
        >
          ≡
        </HintButton>
      </div>
      {layer !== 'lead' && (
        // A duplicate row under the lead is invisible otherwise: the badge says
        // why this line may overlap instead of pushing.
        <div
          className="pointer-events-none absolute z-10 whitespace-nowrap rounded border border-sky-400/60 bg-sky-500/10 px-1 text-[9px] font-semibold uppercase leading-[14px] tracking-wide text-sky-500"
          style={{ top: 8 + laneTop, left: line.end * pxPerSec + 6 }}
        >
          {layer === 'backing'
            ? t('lyrics.editor.layerBacking', 'Backing')
            : t('lyrics.editor.layerAdlib', 'Ad-lib')}
        </div>
      )}
    </>
  );
};

