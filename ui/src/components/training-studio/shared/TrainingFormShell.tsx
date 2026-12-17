// TrainingFormShell.tsx — the frame both trainer forms end in: the controls,
// then the one action that starts a run, or the folding stage the caller
// supplies to hold them.
//
// Split out of `TrainDitForm` and `TrainLmForm`, which each ended in the same
// `renderLayout ? renderLayout(controls, action) : <div>…</div>` pair. The
// contract has to be identical in both: a stage that folds the controls away
// still has to keep the start button reachable. The button itself stays with
// the form, because its disabled expression is that form's own validation.

import React from 'react';

export type TrainingFormShellProps = {
  controls: React.ReactNode;
  /** The start button, already carrying its own disabled expression. */
  action: React.ReactNode;
  /** Place the controls inside a folding stage while keeping the action
   *  visible. */
  renderLayout?: (controls: React.ReactNode, action: React.ReactNode) => React.ReactNode;
};

export const TrainingFormShell: React.FC<TrainingFormShellProps> = ({
  controls,
  action,
  renderLayout,
}) =>
  renderLayout ? (
    <>{renderLayout(controls, action)}</>
  ) : (
    <div className="flex flex-col gap-4">
      {controls}
      {action}
    </div>
  );
