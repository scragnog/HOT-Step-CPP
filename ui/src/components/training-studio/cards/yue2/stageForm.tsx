// stageForm.tsx — the three fields every YuE2 AR stage form draws: a number, a
// text and a checkbox. They were local to Yue2ArTrainCard.tsx, which
// frontend-architecture.md §6 cuts into one file per stage; the fields move out
// first so each stage file imports them rather than copying them.
//
// The class recipes they share with the card body live in lib/yue2CardUi.ts.

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { INPUT, LABEL } from '@/components/training-studio/lib/yue2CardUi';

export const NumField: React.FC<{
  label: string;
  value: number;
  onChange: (v: number) => void;
  step?: number;
  hint?: string;
  meta?: string;
  disabled?: boolean;
  /** The server-default value to compare against; the icon calls onReset,
   *  not a write of this value. */
  defaultValue?: number;
  onReset?: () => void;
}> = ({ label, value, onChange, step = 1, hint, meta, disabled, defaultValue, onReset }) => (
  <label className={`flex flex-col gap-1${disabled ? ' opacity-50' : ''}`}>
    <ParamLabel
      label={label}
      info={hint}
      meta={meta}
      className={LABEL}
      onReset={
        defaultValue !== undefined && value !== defaultValue && !disabled ? onReset : undefined
      }
    />
    <input
      type="number"
      className={INPUT}
      value={value}
      step={step}
      disabled={disabled}
      onChange={(e) => onChange(Number(e.target.value))}
    />
  </label>
);

export const TextField: React.FC<{
  label: string;
  value: string;
  onChange: (v: string) => void;
  hint?: string;
  placeholder?: string;
  defaultValue?: string;
  onReset?: () => void;
}> = ({ label, value, onChange, hint, placeholder, defaultValue, onReset }) => (
  <label className="flex flex-col gap-1">
    <ParamLabel
      label={label}
      info={hint}
      className={LABEL}
      onReset={defaultValue !== undefined && value !== defaultValue ? onReset : undefined}
    />
    <input
      className={INPUT}
      value={value}
      placeholder={placeholder}
      onChange={(e) => onChange(e.target.value)}
    />
  </label>
);

export const CheckField: React.FC<{
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  hint?: string;
  className?: string;
  disabled?: boolean;
  defaultValue?: boolean;
  onReset?: () => void;
}> = ({ label, checked, onChange, hint, className, disabled, defaultValue, onReset }) => (
  <Toggle
    accent="amber"
    checked={checked}
    onChange={onChange}
    label={label}
    info={hint}
    className={className}
    disabled={disabled}
    defaultValue={defaultValue}
    onReset={onReset}
  />
);
