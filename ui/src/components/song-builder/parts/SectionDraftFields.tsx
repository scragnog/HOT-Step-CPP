// SectionDraftFields.tsx — the next section's heading, direction, label and lyrics.
//
// Append/prepend only exists once a section has been chosen (the studio passes
// `hasHead`), because a prepend needs something to prepend to. Everything here
// is draft state owned by `useSongBuilderDraft`.
//

import React from 'react';
import { ArrowLeftToLine, ArrowRightToLine } from 'lucide-react';
import type { BuilderDirection } from '@/services/api';
import { SECTION_PRESETS } from '../constants';

export interface SectionDraftFieldsProps {
  direction: BuilderDirection;
  /** Whether a chosen head exists — without one, append/prepend is unavailable. */
  hasHead: boolean;
  onDirection: (direction: BuilderDirection) => void;
  nextLabel: string;
  onNextLabel: (label: string) => void;
  nextLyrics: string;
  onNextLyrics: (lyrics: string) => void;
}

export const SectionDraftFields: React.FC<SectionDraftFieldsProps> = ({
  direction,
  hasHead,
  onDirection,
  nextLabel,
  onNextLabel,
  nextLyrics,
  onNextLyrics,
}) => (
  <>
    <h3 className="text-sm font-semibold text-white mb-3">
      {direction === 'first'
        ? 'Generate first section'
        : direction === 'prepend'
          ? 'Prepend a section'
          : 'Extend with next section'}
    </h3>

    {/* Direction */}
    {hasHead && (
      <div className="flex gap-2 mb-3">
        <DirBtn
          active={direction === 'append'}
          onClick={() => onDirection('append')}
          icon={<ArrowRightToLine size={13} />}
          label="Append"
        />
        <DirBtn
          active={direction === 'prepend'}
          onClick={() => onDirection('prepend')}
          icon={<ArrowLeftToLine size={13} />}
          label="Prepend"
          disabled={!hasHead}
        />
      </div>
    )}

    {/* Label presets */}
    <div className="flex flex-wrap gap-1.5 mb-3">
      {SECTION_PRESETS.map((p) => (
        <button
          key={p}
          onClick={() => onNextLabel(p)}
          className={`px-2.5 py-1 rounded-full text-[11px] ${nextLabel === p ? 'bg-pink-500 text-white' : 'bg-white/5 text-zinc-400 hover:text-white'}`}
        >
          {p}
        </button>
      ))}
    </div>

    <input
      value={nextLabel}
      onChange={(e) => onNextLabel(e.target.value)}
      placeholder="Section label (e.g. Chorus)"
      className="w-full px-3 py-2 mb-2 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
    />
    <textarea
      value={nextLyrics}
      onChange={(e) => onNextLyrics(e.target.value)}
      placeholder="Lyrics for this section (leave empty for instrumental)"
      rows={4}
      className="w-full px-3 py-2 mb-2 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500 resize-y"
    />
  </>
);

// ── Small presentational helpers ─────────────────────────────────────────────

const DirBtn: React.FC<{
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
  disabled?: boolean;
}> = ({ active, onClick, icon, label, disabled }) => (
  <button
    onClick={onClick}
    disabled={disabled}
    className={`flex-1 px-3 py-1.5 rounded-lg text-xs font-medium flex items-center justify-center gap-1.5 transition-colors disabled:opacity-40 ${active ? 'bg-pink-500 text-white' : 'bg-white/5 text-zinc-400 hover:text-white'}`}
  >
    {icon} {label}
  </button>
);
