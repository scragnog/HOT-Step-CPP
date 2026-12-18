// StyledSelect.tsx — THE dropdown, for plain value lists. One body; `look`
// picks the styling.
//
// The global param bar's model pickers (ModelSelect) established the house
// dropdown style: a rounded trigger with a rotating chevron, and a floating
// panel with a check on the selected row. That component is model-specific —
// it hardcodes GGUF/SafeTensors format badges and a "Filter models…" box — so
// panels that just need a styled list (the Training Studio, mostly) were left
// on native <select>, which renders as an OS widget and looks nothing like the
// rest of the app. This is the same look, generalised.
//
// Two looks, one behaviour:
//
//   * `accent` — the classic chrome and a per-call `accent` highlight, because
//     the param bar is pink and the Training Studio is amber.
//   * `kit` — the token chrome (index.css): the tint is the highlight, and the
//     portalled panel carries the trigger's `data-tint` across, since the
//     portal lives on <body>, outside the tint scope.
//
// `kit/Select` is a thin export of `look="kit"`, exactly as `kit/Slider` and
// `kit/Toggle` wrap the control bodies. The portal, the flip and the follow-the-
// trigger behaviour are the `AnchoredPopover` primitive's; the filter box and
// the keyboard navigation exist once, here.
//
// Two differences from ModelSelect, both deliberate:
//
//   * The panel is a portalled `AnchoredPopover`, not an absolutely positioned
//     child of the trigger. Training forms live inside <details> drawers and
//     scrolling panes, and an absolute panel gets clipped by both. The popover
//     also flips above the trigger when there is no room below and follows it
//     on scroll; that behaviour is the primitive's, not a copy of it here.
//   * The list is keyboard-drivable even while closed: Down/Enter/Space open it.

import React, { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, Search } from 'lucide-react';
import { AnchoredPopover } from '@/components/shared/overlays/AnchoredPopover';

export interface SelectOption<T extends string | number> {
  value: T;
  label: string;
  /** Second line in the panel row. Never shown on the trigger. */
  hint?: string;
  disabled?: boolean;
}

export type SelectAccent =
  'pink' | 'amber' | 'sky' | 'emerald' | 'purple' | 'teal' | 'cyan' | 'violet';

/** The classic chrome's per-call highlight. The kit look uses `TINT` instead. */
const ACCENT: Record<SelectAccent, { focus: string; row: string; text: string; icon: string }> = {
  pink: {
    focus: 'focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20',
    row: 'bg-pink-500/10 dark:bg-pink-500/15',
    text: 'text-pink-400',
    icon: 'text-pink-400',
  },
  amber: {
    focus: 'focus:border-amber-500/50 focus:ring-1 focus:ring-amber-500/20',
    row: 'bg-amber-500/10 dark:bg-amber-500/15',
    text: 'text-amber-500',
    icon: 'text-amber-500',
  },
  sky: {
    focus: 'focus:border-sky-500/50 focus:ring-1 focus:ring-sky-500/20',
    row: 'bg-sky-500/10 dark:bg-sky-500/15',
    text: 'text-sky-500',
    icon: 'text-sky-500',
  },
  emerald: {
    focus: 'focus:border-emerald-500/50 focus:ring-1 focus:ring-emerald-500/20',
    row: 'bg-emerald-500/10 dark:bg-emerald-500/15',
    text: 'text-emerald-500',
    icon: 'text-emerald-500',
  },
  purple: {
    focus: 'focus:border-purple-500/50 focus:ring-1 focus:ring-purple-500/20',
    row: 'bg-purple-500/10 dark:bg-purple-500/15',
    text: 'text-purple-500',
    icon: 'text-purple-500',
  },
  teal: {
    focus: 'focus:border-teal-500/50 focus:ring-1 focus:ring-teal-500/20',
    row: 'bg-teal-500/10 dark:bg-teal-500/15',
    text: 'text-teal-500',
    icon: 'text-teal-500',
  },
  cyan: {
    focus: 'focus:border-cyan-500/50 focus:ring-1 focus:ring-cyan-500/20',
    row: 'bg-cyan-500/10 dark:bg-cyan-500/15',
    text: 'text-cyan-500',
    icon: 'text-cyan-500',
  },
  violet: {
    focus: 'focus:border-violet-500/50 focus:ring-1 focus:ring-violet-500/20',
    row: 'bg-violet-500/10 dark:bg-violet-500/15',
    text: 'text-violet-500',
    icon: 'text-violet-500',
  },
};

/** One look for every kit select: the tint (docs/dev/ui-design.md). */
const TINT = {
  focus: 'focus-visible:border-tint/50 focus-visible:ring-1 focus-visible:ring-tint/30',
  row: 'bg-tint/15',
  text: 'text-tint-ink',
  icon: 'text-tint-ink',
};

const SIZE = {
  sm: { trigger: 'px-2.5 py-1.5 text-xs', row: 'px-2.5 py-1.5 text-xs', chevron: 13 },
  md: { trigger: 'px-3 py-2 text-sm', row: 'px-3 py-2 text-sm', chevron: 14 },
} as const;

type SelectLook = 'accent' | 'kit';

/** Every class string that differs between the looks. The `${a.focus}` /
 *  width / `className` parts are appended at the call site. */
const CHROME: Record<
  SelectLook,
  {
    trigger: string;
    /** Layout only: the surface travels in `surface`. */
    panel: string;
    /** The panel's own chrome, replacing the popover shell's default. */
    surface: string;
    filterBar: string;
    searchIcon: string;
    filterInput: string;
    empty: string;
    option: string;
    hint: string;
    chevron: string;
    placeholder: string;
  }
> = {
  accent: {
    trigger:
      'flex items-center gap-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-800 dark:text-zinc-200 hover:border-zinc-400 dark:hover:border-white/20 outline-none transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed disabled:hover:border-zinc-300 dark:disabled:hover:border-white/10',
    panel: 'flex flex-col',
    surface:
      'rounded-xl bg-white dark:bg-zinc-800 border border-zinc-200 dark:border-white/10 shadow-lg shadow-black/20 overflow-hidden',
    filterBar: 'p-1.5 border-b border-zinc-200 dark:border-white/10',
    searchIcon: 'text-zinc-400',
    filterInput:
      'w-full pl-7 pr-2 py-1.5 rounded-lg bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder-zinc-400 outline-none',
    empty: 'px-3 py-2 text-sm text-zinc-400',
    option: 'text-zinc-700 dark:text-zinc-200',
    hint: 'block truncate text-[10px] text-zinc-500',
    chevron: 'shrink-0 text-zinc-400 transition-transform duration-150',
    placeholder: ' text-zinc-400',
  },
  kit: {
    trigger:
      'flex items-center gap-2 rounded-ctl kit-raised kit-lift text-ink kit-focus cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed',
    panel: 'flex flex-col',
    surface: 'kit-raised kit-root rounded-panel overflow-hidden',
    filterBar: 'p-1.5 border-b border-ink/10',
    searchIcon: 'text-ink-muted',
    filterInput:
      'w-full pl-7 pr-2 py-1.5 rounded-ctl bg-surface-well border border-ink/10 text-sm text-ink placeholder-ink-muted/70 outline-none',
    empty: 'px-3 py-2 text-sm text-ink-muted',
    option: 'text-ink',
    hint: 'block truncate text-[10px] text-ink-muted',
    chevron: 'shrink-0 text-ink-muted transition-transform duration-150',
    placeholder: ' text-ink-muted',
  },
};

export interface SelectProps<T extends string | number> {
  value: T;
  onChange: (value: T) => void;
  options: Array<SelectOption<T>>;
  disabled?: boolean;
  /** Shown when `value` matches no option (e.g. an empty selection). */
  placeholder?: string;
  /** Styling family. Default `accent` (the classic chrome). */
  look?: SelectLook;
  /** The classic look's highlight colour. Ignored by `look="kit"`, where the
   *  tint is the colour and a per-call accent would be a second design. */
  accent?: SelectAccent;
  size?: keyof typeof SIZE;
  /** Extra classes on the trigger button — width, alignment, error borders. */
  className?: string;
  /** Force the filter box on or off. Default: on from 8 options up. */
  searchable?: boolean;
  searchPlaceholder?: string;
  emptyLabel?: string;
  id?: string;
  title?: string;
  'aria-label'?: string;
  /** A fixed trigger label (e.g. "Presets") instead of the selected option;
   *  the trigger then sizes to its label rather than filling its row. */
  triggerLabel?: React.ReactNode;
  /** Minimum panel width in px, right-aligned to the trigger when wider. */
  panelWidth?: number;
}

/** The narrowest panel: a trigger can be smaller than a readable list. */
const MIN_PANEL_WIDTH = 140;

/** Tallest panel before it scrolls, even in a tall window. */
const MAX_PANEL_HEIGHT = 320;

export function StyledSelect<T extends string | number>({
  value,
  onChange,
  options,
  disabled,
  placeholder = '—',
  look = 'accent',
  accent = 'pink',
  size = 'md',
  className = '',
  searchable,
  searchPlaceholder = 'Filter…',
  emptyLabel = 'Nothing matches.',
  id,
  title,
  'aria-label': ariaLabel,
  triggerLabel,
  panelWidth,
}: SelectProps<T>) {
  const [open, setOpen] = useState(false);
  const [focusIdx, setFocusIdx] = useState(-1);
  const [query, setQuery] = useState('');

  const triggerRef = useRef<HTMLButtonElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const kit = look === 'kit';
  const a = kit ? TINT : ACCENT[accent];
  const c = CHROME[look];
  const s = SIZE[size];

  const withFilter = searchable ?? options.length >= 8;
  const q = query.trim().toLowerCase();
  const filtered = q
    ? options.filter(
        (o) => o.label.toLowerCase().includes(q) || String(o.value).toLowerCase().includes(q),
      )
    : options;

  const selected = options.find((o) => o.value === value);

  // Derived, not stored: `disabled` can flip to true from outside (a job
  // starts) while the panel is open, and a disabled control must never be left
  // showing one. Deriving it means there is no state to resynchronise.
  const panelOpen = open && !disabled;

  /** Open and close set the transient panel state together, in the event
   *  handler — the alternative (an effect keyed on `open`) is a cascading
   *  render for state that never comes from outside this component. */
  const openPanel = () => {
    setQuery('');
    setFocusIdx(
      Math.max(
        0,
        options.findIndex((o) => o.value === value),
      ),
    );
    setOpen(true);
  };
  const closePanel = () => {
    setOpen(false);
    setQuery('');
  };

  // Moving DOM focus into the filter box is a genuine external-system effect,
  // unlike the query/focus-row reset, which openPanel() does directly.
  useEffect(() => {
    if (!panelOpen || !withFilter) return;
    const t = setTimeout(() => inputRef.current?.focus(), 0);
    return () => clearTimeout(t);
  }, [panelOpen, withFilter]);

  useEffect(() => {
    if (!panelOpen || focusIdx < 0 || !listRef.current) return;
    (listRef.current.children[focusIdx] as HTMLElement | undefined)?.scrollIntoView({
      block: 'nearest',
    });
  }, [focusIdx, panelOpen]);

  const commit = (opt: SelectOption<T>) => {
    if (opt.disabled) return;
    onChange(opt.value);
    closePanel();
    triggerRef.current?.focus();
  };

  /** Shared by the trigger (when open, without a filter box) and the filter
   *  input, so arrow keys behave the same either way. */
  const navKeys = (e: React.KeyboardEvent) => {
    switch (e.key) {
      case 'ArrowDown':
        e.preventDefault();
        setFocusIdx((i) => Math.min(i + 1, filtered.length - 1));
        break;
      case 'ArrowUp':
        e.preventDefault();
        setFocusIdx((i) => Math.max(i - 1, 0));
        break;
      case 'Home':
        e.preventDefault();
        setFocusIdx(0);
        break;
      case 'End':
        e.preventDefault();
        setFocusIdx(filtered.length - 1);
        break;
      case 'Enter':
        e.preventDefault();
        if (focusIdx >= 0 && focusIdx < filtered.length) commit(filtered[focusIdx]);
        break;
      case 'Escape':
        e.preventDefault();
        closePanel();
        triggerRef.current?.focus();
        break;
      case 'Tab':
        closePanel();
        break;
    }
  };

  const onTriggerKeyDown = (e: React.KeyboardEvent) => {
    if (!panelOpen) {
      if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        openPanel();
      }
      return;
    }
    if (!withFilter) navKeys(e);
    else if (e.key === 'Escape') {
      e.preventDefault();
      closePanel();
    }
  };

  return (
    <>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-expanded={panelOpen}
        aria-haspopup="listbox"
        aria-label={ariaLabel}
        disabled={disabled}
        data-tooltip={title ?? selected?.label}
        onClick={() => (panelOpen ? closePanel() : openPanel())}
        onKeyDown={onTriggerKeyDown}
        className={`min-w-0 ${triggerLabel ? '' : 'w-full '}${c.trigger} ${s.trigger} ${a.focus} ${className}`}
      >
        {triggerLabel ? (
          <span className="truncate text-left">{triggerLabel}</span>
        ) : (
          <span className={`truncate flex-1 min-w-0 text-left${selected ? '' : c.placeholder}`}>
            {selected ? selected.label : placeholder}
          </span>
        )}
        <ChevronDown size={s.chevron} className={`${c.chevron} ${panelOpen ? 'rotate-180' : ''}`} />
      </button>

      <AnchoredPopover
        anchorRef={triggerRef}
        open={panelOpen}
        onClose={closePanel}
        capHeight
        maxHeight={MAX_PANEL_HEIGHT}
        panelWidth={Math.max(panelWidth ?? 0, MIN_PANEL_WIDTH)}
        // The kit's tint is a CSS variable set by a `data-tint` ancestor; the
        // panel is portalled past it, so the attribute travels with the panel.
        inheritTint={kit}
        surfaceClassName={c.surface}
        className={c.panel}
      >
        {withFilter && (
          <div className={`shrink-0 ${c.filterBar}`}>
            <div className="relative">
              <Search
                size={13}
                className={`absolute left-2 top-1/2 -translate-y-1/2 pointer-events-none ${c.searchIcon}`}
              />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setFocusIdx(0);
                }}
                onKeyDown={navKeys}
                placeholder={searchPlaceholder}
                className={`${c.filterInput} ${a.focus}`}
              />
            </div>
          </div>
        )}

        <div ref={listRef} role="listbox" className="min-h-0 flex-1 overflow-auto py-1">
          {filtered.length === 0 ? (
            <div className={c.empty}>{emptyLabel}</div>
          ) : (
            filtered.map((opt, i) => {
              const isSel = opt.value === value;
              const isFocus = i === focusIdx;
              return (
                <button
                  key={String(opt.value)}
                  type="button"
                  role="option"
                  aria-selected={isSel}
                  disabled={opt.disabled}
                  onClick={() => commit(opt)}
                  onMouseEnter={() => setFocusIdx(i)}
                  data-tooltip={opt.hint ?? opt.label}
                  className={`w-full flex items-start gap-2 text-left transition-colors ${s.row}
                      ${isFocus && !opt.disabled ? a.row : ''}
                      ${isSel ? a.text : c.option}
                      ${opt.disabled ? 'opacity-40 cursor-not-allowed' : ''}`}
                >
                  <span className="min-w-0 flex-1">
                    <span className="block truncate">{opt.label}</span>
                    {opt.hint && <span className={c.hint}>{opt.hint}</span>}
                  </span>
                  {isSel && <Check size={14} className={`shrink-0 mt-0.5 ${a.icon}`} />}
                </button>
              );
            })
          )}
        </div>
      </AnchoredPopover>
    </>
  );
}
