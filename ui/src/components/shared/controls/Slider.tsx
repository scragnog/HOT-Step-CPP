// Slider.tsx — THE slider. One body; `look` picks the chrome.
//
// `kit/Slider` is the token-styled export (`look="kit"`), the same arrangement
// as `StyledSelect`: the behaviour — label row, number box, reset icon, commit
// hooks, the `--pct` fill — exists once here.
//
// Pass `info` to explain the knob. The global param bar's dropdowns used to
// print that explanation as a paragraph under every slider, which was useful
// and enormous — five knobs of prose and the panel outgrew the screen. It now
// hangs off a "?" beside the label instead (see ParamLabel).

import React from 'react';
import { clamp } from '@/utils/format/clamp';
import { ParamLabel } from './ParamLabel';

type SliderLook = 'classic' | 'kit';

/** Every class string that differs between the looks. */
const CHROME: Record<
  SliderLook,
  {
    label: string;
    input: string;
    value: string;
    range: string;
  }
> = {
  classic: {
    label: 'text-xs font-medium text-zinc-500 uppercase tracking-wider',
    input:
      'w-16 px-2 py-0.5 text-xs text-right text-zinc-700 dark:text-zinc-300 bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 rounded-lg outline-none focus:border-pink-500/50 disabled:opacity-50',
    value: 'text-xs text-zinc-600 dark:text-zinc-400 font-mono',
    range: 'w-full disabled:opacity-50',
  },
  kit: {
    label: 'text-xs font-medium text-ink-muted uppercase tracking-wider',
    input:
      'kit-well kit-mono w-16 px-2 py-0.5 text-xs text-right text-ink rounded-ctl outline-none focus-visible:border-tint/50 disabled:opacity-50',
    value: 'text-xs text-ink-muted kit-mono',
    range: 'kit-range w-full disabled:opacity-50',
  },
};

export interface SliderProps {
  label: string;
  value: number;
  onChange: (value: number) => void;
  /** Fired once a change is finished: drag released, arrow key up, typed
   *  value blurred or confirmed with Enter, or reset. Optional. */
  onCommit?: () => void;
  min: number;
  max: number;
  step: number;
  suffix?: string;
  showInput?: boolean;
  /** Styling family. Default `classic`; `kit` is the token chrome. */
  look?: SliderLook;
  /** The value to restore when the reset icon is clicked. Set this to show the
   *  icon while `value` differs from it. */
  defaultValue?: number;
  /** What the knob does, shown in a hover card off a "?" beside the label. */
  info?: string;
  /** Optional one-liner above the explanation — default, range, units. */
  infoMeta?: string;
  /** Extra control pinned to the right of the header row, beside the value.
   *  For per-knob modes that aren't points on the scale — Duration's Auto,
   *  where the backend decides the number instead of the user. */
  headerRight?: React.ReactNode;
  /** Called instead of onChange(defaultValue) when the reset icon is
   *  clicked. For a server-default overlay form, resetting means deleting
   *  the edit key rather than writing a value — the caller supplies that. */
  onReset?: () => void;
  /** Classes for the row holding the range input (e.g. a fixed height to line
   *  up with a select beside it). */
  controlClassName?: string;
  /** Locks the range, the number box and the reset icon, e.g. while the
   *  previous commit is still saving and a new one would be dropped. */
  disabled?: boolean;
}

export const Slider: React.FC<SliderProps> = ({
  label,
  value,
  onChange,
  min,
  max,
  step,
  suffix = '',
  showInput = false,
  look = 'classic',
  headerRight,
  info,
  infoMeta,
  defaultValue,
  onReset,
  onCommit,
  controlClassName,
  disabled = false,
}) => {
  const c = CHROME[look];
  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-x-1.5 gap-y-1 min-h-6 mb-1.5">
        <ParamLabel
          label={label}
          info={info}
          meta={infoMeta}
          className={c.label}
          onReset={
            !disabled && defaultValue !== undefined && value !== defaultValue
              ? () => {
                  (onReset ?? (() => onChange(defaultValue)))();
                  onCommit?.();
                }
              : undefined
          }
        />
        <div className="flex items-center gap-1.5">
          {showInput ? (
            <input
              type="number"
              className={c.input}
              value={value}
              disabled={disabled}
              onChange={(e) => onChange(parseFloat(e.target.value) || min)}
              onBlur={onCommit}
              onKeyDown={(e) => {
                if (e.key === 'Enter') onCommit?.();
              }}
              min={min}
              max={max}
              step={step}
            />
          ) : (
            <span className={c.value}>
              {value}
              {suffix}
            </span>
          )}
          {headerRight}
        </div>
      </div>
      <div className={controlClassName}>
        <input
          type="range"
          value={value}
          onChange={(e) => onChange(parseFloat(e.target.value))}
          onPointerUp={onCommit}
          onKeyUp={onCommit}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          // One fill calculation for both looks: the kit track paints it,
          // the classic track ignores it until its skin reads the variable.
          style={
            {
              '--pct': `${max > min ? clamp(((value - min) / (max - min)) * 100, 0, 100) : 0}%`,
            } as React.CSSProperties
          }
          className={c.range}
        />
      </div>
    </div>
  );
};
