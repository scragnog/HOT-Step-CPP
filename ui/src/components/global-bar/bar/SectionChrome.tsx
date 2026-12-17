// SectionChrome.tsx — the bar's non-section chrome: the empty-placeholder pair,
// the inert spacer that keeps section widths stable, and the mobile sheet's
// accordion wrapper.
//
// Moved out of GlobalParamBar so the desktop bar and the mobile sheet
// share one definition. The comments on the spacer and the sheet wrapper explain
// why each exists.
import React from 'react';
import { ChevronDown } from 'lucide-react';
import { ACCENT_STYLES } from '../accentStyles';

/** Placeholder body for a cluster whose subsystem the ACTIVE backend doesn't
 *  have yet. The section stays in the bar (its absence reads as a bug) but says
 *  plainly that there is nothing to configure, rather than showing ACE's
 *  controls where they would do nothing. */
export const NotYetPanel: React.FC<{ feature: string }> = ({ feature }) => (
  <p className="text-[11px] text-zinc-500 leading-relaxed">
    {feature} isn’t supported by the active backend yet. This section will fill in as the capability
    lands.
  </p>
);

export const UnsupportedBadge: React.FC = () => (
  <span className="text-[10px] text-zinc-600 dark:text-zinc-500 italic truncate">
    not available
  </span>
);

/** Holds a hidden cluster's slot in the bar.
 *
 *  Every section is `flex-1`, so simply omitting one makes the survivors share
 *  the freed width and the whole bar re-flows — the tabs end up noticeably
 *  wider and in different places than in ACE mode. Rendering an inert slot of
 *  the same width keeps section size and position identical across backends,
 *  leaving a gap where the missing cluster would be. */
export const SectionSpacer: React.FC = () => <div className="flex-1 min-w-0" aria-hidden="true" />;

// ── SheetSection — accordion wrapper for the mobile settings sheet ─────────
// Renders inline (no absolute positioning) unlike BarSection. Shares the same
// accent palette so section identity is visually consistent.

export interface SheetSectionProps {
  label: string;
  icon: React.ReactNode;
  badge: React.ReactNode;
  accentColor?: string;
  children: React.ReactNode;
  isOpen: boolean;
  onToggle: () => void;
  headerToggle?: React.ReactNode;
}

export const SheetSection: React.FC<SheetSectionProps> = ({
  label,
  icon,
  badge,
  accentColor = 'pink',
  children,
  isOpen,
  onToggle,
  headerToggle,
}) => {
  const accent = ACCENT_STYLES[accentColor] || ACCENT_STYLES.pink;
  return (
    <div className="border border-zinc-200 dark:border-white/10 rounded-xl overflow-hidden">
      <div
        role="button"
        tabIndex={0}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onToggle();
          }
        }}
        className={`flex items-center gap-3 px-4 py-3 cursor-pointer transition-all duration-150 border-b-2
          ${isOpen ? `${accent.bgHover} ${accent.border}` : `${accent.bg} border-transparent ${accent.hoverBg}`}`}
      >
        <span
          className={`flex-shrink-0 transition-colors duration-150 ${isOpen ? accent.iconColor : 'text-zinc-500'}`}
        >
          {icon}
        </span>
        <span
          className={`text-[12px] font-semibold uppercase tracking-wider flex-shrink-0 transition-colors duration-150 ${
            isOpen ? 'text-zinc-800 dark:text-zinc-200' : 'text-zinc-600 dark:text-zinc-400'
          }`}
        >
          {label}
        </span>
        {headerToggle && (
          <div className="flex-shrink-0" onClick={(e) => e.stopPropagation()}>
            {headerToggle}
          </div>
        )}
        <div className="flex-1 min-w-0 flex justify-end items-center gap-2">
          <div className="min-w-0 flex-1 flex justify-end">{badge}</div>
          <ChevronDown
            size={14}
            className={`flex-shrink-0 text-zinc-500 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`}
          />
        </div>
      </div>
      {isOpen && <div className="p-4 space-y-3 bg-white dark:bg-zinc-900">{children}</div>}
    </div>
  );
};
