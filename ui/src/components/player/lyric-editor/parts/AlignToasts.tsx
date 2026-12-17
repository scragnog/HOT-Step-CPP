// AlignToasts.tsx — the two toast bodies an alignment run needs: the progress
// line with its Cancel, and an action line with one button (Overwrite, Apply
// anyway, or Align track).
//
// They live here rather than inline in the hook because the text is a sentence
// with a control in it, and a hook file that is mostly JSX is hard to follow
// for the state machine that is its actual job.
import React from 'react';

export interface AlignProgressToastProps {
  /** "Aligning the whole track" or "Repairing timings on line 6". */
  headline: string;
  /** The current stage, as `stageLabel` names it. */
  label: string;
  onCancel: () => void;
}

export const AlignProgressToast: React.FC<AlignProgressToastProps> = ({
  headline,
  label,
  onCancel,
}) => (
  <div className="flex items-center gap-3">
    <span>{`${headline}: ${label}`}</span>
    <button
      type="button"
      className="shrink-0 rounded-md border border-red-500 px-2 py-0.5 text-xs font-semibold text-red-500 hover:bg-red-500/10 dark:border-red-400/70 dark:text-red-400"
      onClick={onCancel}
    >
      Cancel
    </button>
  </div>
);

export interface ActionToastProps {
  message: React.ReactNode;
  actionLabel: string;
  /** The border and hover class for the action: amber for a conflict, pink for
   *  a repair run that has nothing to repair. */
  actionClass: string;
  onAction: () => void;
}

export const ActionToast: React.FC<ActionToastProps> = ({
  message,
  actionLabel,
  actionClass,
  onAction,
}) => (
  <div className="flex items-center gap-3">
    <span>{message}</span>
    <button
      type="button"
      className={`shrink-0 rounded-md border px-2 py-0.5 text-xs font-semibold ${actionClass}`}
      onClick={onAction}
    >
      {actionLabel}
    </button>
  </div>
);

/** The house amber for "this would overwrite hand-placed timings". */
export const AMBER_ACTION = 'border-amber-500 text-amber-500 hover:bg-amber-500/10';
/** The house pink for "the run that does place them is over there". */
export const PINK_ACTION = 'border-pink-400 text-pink-400 hover:bg-pink-500/10';
