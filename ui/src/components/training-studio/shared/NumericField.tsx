// NumericField.tsx — one labelled numeric row: caption with its hint and
// reset, the number box, then the optional help and refusal lines.
//
// The training panels each grew their own version of this: `ParamLabel` plus
// an `<input type="number">` with a per-field clamp in the onChange. The clamp
// stays with the caller (it is the field's meaning — 0.05–1 for a learning
// rate, a step count for a budget), while the chrome is shared so two rows
// side by side cannot drift apart. The box is the standard `FIELD` recipe, so
// a numeric row and a select row beside it are the same height and gain the
// same focus and disabled states.
//
// `onChange` takes the raw string: the caller clamps, and an empty box stays
// empty instead of being coerced to 0 mid-typing.

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { FIELD } from '@/components/shared/layout/formField';

export interface NumericFieldProps {
  label: string;
  value: number | '';
  onChange: (raw: string) => void;
  meta?: string;
  info?: string;
  onReset?: () => void;
  min?: number;
  max?: number;
  step?: number | string;
  placeholder?: string;
  disabled?: boolean;
  /** One line under the box: what the number does, or what 0 means. */
  hint?: React.ReactNode;
  /** The value is refused but the row already explains why elsewhere. Draws
   *  the border only. */
  invalid?: boolean;
  /** A refused value, with the line to say so. Implies `invalid`. */
  error?: React.ReactNode;
  /** Width class for the column, e.g. `w-32`. */
  className?: string;
}

export const NumericField: React.FC<NumericFieldProps> = ({
  label,
  value,
  onChange,
  meta,
  info,
  onReset,
  min,
  max,
  step,
  placeholder,
  disabled,
  hint,
  invalid,
  error,
  className,
}) => (
  <label className={`flex flex-col gap-1.5 ${className ?? ''}`}>
    <ParamLabel label={label} meta={meta} info={info} onReset={onReset} />
    <input
      className={`${FIELD}${invalid || error ? ' border-red-500/60' : ''}`}
      type="number"
      min={min}
      max={max}
      step={step}
      value={value}
      placeholder={placeholder}
      disabled={disabled}
      onChange={(e) => onChange(e.target.value)}
    />
    {hint && <span className="text-[11px] text-zinc-500">{hint}</span>}
    {error && <span className="text-[11px] text-red-500">{error}</span>}
  </label>
);
