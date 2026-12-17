// accentStyles.ts — accent name to concrete Tailwind classes.
// Split out of BarSection.tsx so that file exports components only
// (react-refresh/only-export-components).

// ── Accent color lookup ────────────────────────────────────────────────────
// Tailwind JIT can't compile dynamic class names like `bg-${color}-500/10`,
// so we map accent names to concrete classes.

export const ACCENT_STYLES: Record<
  string,
  {
    bg: string; // resting background tint
    bgHover: string; // hover/active background tint (stronger)
    hoverBg: string; // full static hover: class so Tailwind emits it
    border: string; // active bottom border
    iconColor: string; // icon color when active
  }
> = {
  pink: {
    bg: 'bg-pink-500/5',
    bgHover: 'bg-pink-500/10',
    hoverBg: 'hover:bg-pink-500/10',
    border: 'border-pink-500',
    iconColor: 'text-pink-400',
  },
  emerald: {
    bg: 'bg-emerald-500/5',
    bgHover: 'bg-emerald-500/10',
    hoverBg: 'hover:bg-emerald-500/10',
    border: 'border-emerald-500',
    iconColor: 'text-emerald-400',
  },
  sky: {
    bg: 'bg-sky-500/5',
    bgHover: 'bg-sky-500/10',
    hoverBg: 'hover:bg-sky-500/10',
    border: 'border-sky-500',
    iconColor: 'text-sky-400',
  },
  purple: {
    bg: 'bg-purple-500/5',
    bgHover: 'bg-purple-500/10',
    hoverBg: 'hover:bg-purple-500/10',
    border: 'border-purple-500',
    iconColor: 'text-purple-400',
  },
  amber: {
    bg: 'bg-amber-500/5',
    bgHover: 'bg-amber-500/10',
    hoverBg: 'hover:bg-amber-500/10',
    border: 'border-amber-500',
    iconColor: 'text-amber-400',
  },
  violet: {
    bg: 'bg-violet-500/5',
    bgHover: 'bg-violet-500/10',
    hoverBg: 'hover:bg-violet-500/10',
    border: 'border-violet-500',
    iconColor: 'text-violet-400',
  },
};
