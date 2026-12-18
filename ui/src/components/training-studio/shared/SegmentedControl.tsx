// SegmentedControl.tsx — one row of mutually exclusive buttons.
//
// The two training forms each hand-rolled the same adapter-method row: the
// same wrapper, the same amber active chip, the same disabled handling. The
// method list differs (and so does its i18n namespace), but the row does not,
// so the row lives here and the forms pass their own options.
//
// A button row, not a radio group: the choices are first-class and the
// hover text off each one is where the measurement behind it is explained
// (docs/plans/adapter-parameterizations-roadmap.md). `title` carries it.

interface SegmentOption<T extends string> {
  value: T;
  /** Visible label — already translated by the caller. */
  label: string;
  /** Hover text: what this choice does and what it changes. */
  title?: string;
}

export interface SegmentedControlProps<T extends string> {
  value: T;
  onChange: (value: T) => void;
  options: ReadonlyArray<SegmentOption<T>>;
  disabled?: boolean;
  /** Names the group for screen readers; pass the field's own label. */
  'aria-label': string;
  className?: string;
}

export function SegmentedControl<T extends string>({
  value,
  onChange,
  options,
  disabled = false,
  'aria-label': ariaLabel,
  className = '',
}: SegmentedControlProps<T>) {
  return (
    <div
      role="group"
      aria-label={ariaLabel}
      className={`flex flex-wrap items-center gap-1.5 ${className}`}
    >
      {options.map((opt) => {
        const active = value === opt.value;
        return (
          <button
            key={opt.value}
            type="button"
            aria-pressed={active}
            disabled={disabled}
            onClick={() => onChange(opt.value)}
            data-tooltip={opt.title}
            className={`px-4 py-1.5 rounded-lg text-xs font-bold border transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
              active
                ? 'text-amber-500 bg-amber-500/10 border-amber-500/30'
                : 'text-zinc-500 border-zinc-300 dark:border-white/10 hover:text-zinc-700 dark:hover:text-zinc-300'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

