// RefineToggleRow.tsx — a switch with its caption and hint, in one row.
//
// Five of the Refine panel's options are switches, and each one had the same
// row: a `Toggle`, a `ParamLabel` whose caption is a sentence rather than a
// field name, and a muted state while a run is in flight. The muted state is
// `opacity-50 pointer-events-none` on the wrapper, not `disabled` on the
// input: the hint must stay hoverable so the reason is still readable.

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';

export interface RefineToggleRowProps {
  id: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  info: string;
  onReset?: () => void;
  /** The run is in flight, or this switch depends on one that is off. */
  muted?: boolean;
}

export const RefineToggleRow: React.FC<RefineToggleRowProps> = ({
  id,
  checked,
  onChange,
  label,
  info,
  onReset,
  muted,
}) => (
  <div
    className={`flex items-center gap-2 self-center ${muted ? 'opacity-50 pointer-events-none' : ''}`}
  >
    {/* Emerald is what the settings primitive this row used to borrow drew;
        naming the accent keeps the ladder's switches the same colour. */}
    <Toggle id={id} checked={checked} onChange={onChange} accent="emerald" />
    <ParamLabel
      underline={false}
      className="text-xs normal-case tracking-normal font-normal text-zinc-700 dark:text-zinc-300"
      label={label}
      info={info}
      onReset={onReset}
    />
  </div>
);
