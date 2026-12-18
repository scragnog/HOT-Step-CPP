// RepairRow.tsx — one paired row of the alignment review: the run's line above
// the one on screen, with that row's Take / Keep decision.
import React from 'react';
import { Check, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { BTN } from '../editorStyles';
import { fmt, type EditLine } from '../timingModel';

export interface RepairRowProps {
  index: number;
  /** The run's line for this row. */
  fresh: EditLine;
  /** What is on screen now; undefined when the row is new. */
  old: EditLine | undefined;
  keepsNew: boolean;
  /** Set once this row was written, or kept and no longer asked about. */
  state: 'applied' | 'kept' | null;
  /** The whole review has been applied: the rows are a receipt. */
  applied?: boolean;
  canTake: boolean;
  /** Switch the row's side and jump to the side just chosen. */
  onToggle: () => void;
  onTake: () => void;
  onKeep: () => void;
}

export const RepairRow: React.FC<RepairRowProps> = ({
  index,
  fresh,
  old,
  keepsNew,
  state,
  applied,
  canTake,
  onToggle,
  onTake,
  onKeep,
}) => {
  const { t } = useTranslation();
  return (
    <div
      className={`grid w-full grid-cols-[3.2rem_1fr_auto] gap-2 rounded px-1 py-0.5 hover:bg-amber-500/10 ${
        state === 'applied' ? 'bg-emerald-500/10' : state === 'kept' ? 'opacity-50' : ''
      }`}
    >
      <span className="pt-0.5 text-[9px] uppercase tracking-wider opacity-60">line {index + 1}</span>
      <button
        type="button"
        onClick={onToggle}
        disabled={applied || state !== null}
        data-tooltip={
          applied
            ? ''
            : t(
                'lyrics.editor.reviewRowHint',
                'Click to switch this row between the run’s version and the one on screen; the timeline jumps to the one you chose, so it can be played there.',
              )
        }
        className="flex flex-col gap-0.5 text-left disabled:cursor-default"
      >
        {/* New above: the run's line, struck through once it is not taken. */}
        <span className={`flex gap-2 ${keepsNew ? '' : 'line-through opacity-40'}`}>
          <span className="w-12 shrink-0 text-pink-400">new</span>
          <span className="w-12 shrink-0 opacity-70">{fmt(fresh.start)}</span>
          <span className="truncate">{fresh.text}</span>
        </span>
        {/* Old below: what is on screen now. */}
        <span className={`flex gap-2 ${keepsNew ? 'opacity-45' : ''}`}>
          <span className="w-12 shrink-0 text-zinc-400">old</span>
          <span className="w-12 shrink-0 opacity-70">{old ? fmt(old.start) : '—'}</span>
          <span className="truncate">{old?.text ?? t('lyrics.editor.reviewNoOld', 'nothing here')}</span>
        </span>
      </button>
      {/* One row at a time: Take writes this line as an ordinary edit;
          Keep stops asking and leaves the others open. */}
      <span className="flex items-center gap-1 self-center">
        {state === 'applied' ? (
          <span className="text-[9px] font-semibold uppercase tracking-wider text-emerald-500">
            {t('lyrics.editor.reviewLineTaken', 'taken')}
          </span>
        ) : state === 'kept' ? (
          <span className="text-[9px] font-semibold uppercase tracking-wider opacity-60">
            {t('lyrics.editor.reviewLineKept', 'kept')}
          </span>
        ) : (
          <>
            <HintButton
              label={t('lyrics.editor.reviewTakeLine', 'Take this line')}
              info={t(
                'lyrics.editor.reviewTakeLineInfo',
                'Writes this one line from the run as an ordinary edit, without waiting for the rest. The other rows stay open, and Apply later writes only those still undecided.',
              )}
              className={BTN}
              onClick={onTake}
              disabled={applied || !canTake}
            >
              <Check size={10} /> {t('lyrics.editor.reviewTake', 'Take')}
            </HintButton>
            <HintButton
              label={t('lyrics.editor.reviewKeepLine', 'Keep this line')}
              info={t(
                'lyrics.editor.reviewKeepLineInfo',
                'Leaves this line exactly as it is on screen and stops asking about it. The other rows can still be taken, one at a time or with Apply.',
              )}
              className={BTN}
              onClick={onKeep}
              disabled={applied}
            >
              <X size={10} /> {t('lyrics.editor.reviewKeep', 'Keep')}
            </HintButton>
          </>
        )}
      </span>
    </div>
  );
};
