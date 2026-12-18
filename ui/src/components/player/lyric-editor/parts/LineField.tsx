// LineField.tsx — the whole line's text, with the diff shown before anything
// is written.
//
// This replaces retyping a line one word at a time. Committing the box (Enter or
// leaving it) never writes: it builds a plan and shows it — the words that keep
// their slot, the ones renamed, the ones added and the ones dropped — and Apply
// is the write. Cancel puts the line back exactly as it was.
//
// The word count may change. Words pair by position, new ones split the last
// word's own interval, and a line that loses words keeps its old end, so a
// spelling fix never moves the lines after it.
import React, { useEffect, useRef, useState } from 'react';
import { Check, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { BTN } from '../editorStyles';
import { fmt, planLineText, type EditLine, type LineEditPlan } from '../timingModel';
import { isPresent } from '@/utils/guards';

export interface LineFieldProps {
  line: EditLine | null;
  lineIndex: number;
  onApply: (plan: LineEditPlan) => void;
  autoFocus?: boolean;
  onAutoFocus?: () => void;
}

export const LineField: React.FC<LineFieldProps> = ({
  line,
  lineIndex,
  onApply,
  autoFocus,
  onAutoFocus,
}) => {
  const { t } = useTranslation();
  const text = line?.text ?? '';
  const [draft, setDraft] = useState(text);
  const [plan, setPlan] = useState<LineEditPlan | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!autoFocus) return;
    inputRef.current?.focus();
    inputRef.current?.setSelectionRange(text.length, text.length);
    onAutoFocus?.();
  }, [autoFocus, onAutoFocus, text.length]);

  /** Build the plan, or leave the box holding the line's own text. */
  const review = (value: string) => {
    const next = value.replace(/\s+/g, ' ').trim();
    setDraft(next);
    if (!line) return;
    setPlan(planLineText(line, lineIndex, next));
  };

  const applyPlan = () => {
    if (!plan) return;
    onApply(plan);
    setDraft(plan.edited.text);
    setPlan(null);
  };

  const cancelPlan = () => {
    setPlan(null);
    setDraft(text);
  };

  if (plan) {
    const counts = [
      plan.renamed
        ? t('lyrics.editor.lineRenamed', '{{count}} renamed', { count: plan.renamed })
        : '',
      plan.added ? t('lyrics.editor.lineAdded', '{{count}} added', { count: plan.added }) : '',
      plan.removed
        ? t('lyrics.editor.lineRemoved', '{{count}} dropped', { count: plan.removed })
        : '',
    ]
      .filter(isPresent)
      .join(' · ');
    return (
      <div className="flex items-center gap-1.5 rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5">
        <span className="font-mono text-[10px] leading-4">
          {plan.changes.map((change, index) => (
            <span
              key={`${index}-${change.kind}-${change.kind === 'renamed' ? change.from : ''}`}
              className={
                change.kind === 'added'
                  ? 'ml-1 text-emerald-500'
                  : change.kind === 'removed'
                    ? 'ml-1 text-red-400 line-through'
                    : change.kind === 'renamed'
                      ? 'ml-1 text-amber-500'
                      : 'ml-1 opacity-60'
              }
            >
              {change.kind === 'renamed'
                ? `${change.from}\u2192${change.to}`
                : change.kind === 'added'
                  ? `+${change.to}@${fmt(change.start ?? 0)}`
                  : change.kind === 'removed'
                    ? `\u2212${change.from}`
                    : change.to}
            </span>
          ))}
        </span>
        <span className="shrink-0 opacity-70">{counts}</span>
        <HintButton
          label={t('lyrics.editor.lineApply', 'Apply')}
          info={t(
            'lyrics.editor.lineApplyInfo',
            'Writes this line\u2019s text. A word that kept its slot keeps its times; added words take their time from the last word\u2019s own interval; dropped words hand theirs to the word kept before them. One undo step for the whole line.',
          )}
          className={BTN}
          onClick={applyPlan}
        >
          <Check size={11} /> {t('lyrics.editor.lineApply', 'Apply')}
        </HintButton>
        <HintButton
          label={t('lyrics.editor.lineCancel', 'Cancel')}
          info={t(
            'lyrics.editor.lineCancelInfo',
            'Leaves the line exactly as it is. Nothing was written while the diff was on screen.',
          )}
          className={BTN}
          onClick={cancelPlan}
        >
          <X size={11} /> {t('lyrics.editor.lineCancel', 'Cancel')}
        </HintButton>
      </div>
    );
  }

  return (
    <ParamLabel
      label={t('lyrics.editor.line', 'Line')}
      info={t(
        'lyrics.editor.lineInfo',
        'The whole line as it should read, in one box. Enter, or leaving the box, shows what changes \u2014 which words are renamed, which are added with a time taken from the last word, and which are dropped \u2014 and nothing is written until Apply. The word count may differ from what the aligner produced.',
      )}
    >
      <input
        ref={inputRef}
        type="text"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => review(draft)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') review(draft);
          if (e.key === 'Escape') {
            setDraft(text);
            e.currentTarget.blur();
          }
        }}
        disabled={!line}
        placeholder={t('lyrics.editor.lineEmpty', 'No line here')}
        className="w-72 rounded border border-zinc-300 bg-transparent px-1 py-0.5 font-semibold text-pink-400 dark:border-white/10"
        aria-label={t('lyrics.editor.line', 'Text for this line')}
      />
    </ParamLabel>
  );
};

