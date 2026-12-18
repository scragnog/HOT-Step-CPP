// SeedPicker.tsx — bias the next section toward an earlier one's chords/feel.
//
// Only sections with a stored latent are selectable, so the option list is
// derived here from the section rows; the choice and its strength are the
// composer draft's.
//

import React from 'react';
import type { BuilderSection } from '@/services/api';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatDecimal } from '@/utils/format/format';

export interface SeedPickerProps {
  /** Chosen sections in musical order — the candidates to follow. */
  timeline: BuilderSection[];
  seedSectionId: string | null;
  onSeedSection: (id: string | null) => void;
  seedStrength: number;
  onSeedStrength: (value: number) => void;
  /** Bars/seconds label for a section, from the project's tempo. */
  sectionLenLabel: (section: BuilderSection) => string;
}

export const SeedPicker: React.FC<SeedPickerProps> = ({
  timeline,
  seedSectionId,
  onSeedSection,
  seedStrength,
  onSeedStrength,
  sectionLenLabel,
}) => (
  <div className="mb-3 rounded-lg border border-white/10 bg-black/20 p-2.5">
    <ParamLabel
      label="Match a section's feel (chords / structure)"
      className="block text-[11px] text-zinc-400 mb-1.5"
      meta="default 0.4 · range 0.1-0.9"
      info="Feeds an earlier chosen section's latent into this new section so it starts from that section's harmonic shape (chords, structure), then diverges once your lyrics take over. Off (None): free generation with no structural bias. Higher strength holds closer to the seed section's shape; match its bar count for the best alignment. Only sections with a stored latent are selectable. Experimental."
    />
    <StyledSelect
      accent="pink"
      value={seedSectionId ?? ''}
      onChange={(v) => onSeedSection(v || null)}
      options={[
        { value: '', label: 'None (free generation)' },
        ...timeline.map((s, i) => {
          // Either casing shows up in saved sections; the section type omits both.
          const chosen = s.chosen as { latentUrl?: string; latent_url?: string } | null | undefined;
          const hasLatent = !!(chosen?.latentUrl || chosen?.latent_url);
          return {
            value: s.id,
            label: `#${i + 1} ${s.label || 'Section'} (${sectionLenLabel(s)})${hasLatent ? '' : ' — no latent'}`,
            disabled: !hasLatent,
          };
        }),
      ]}
      className="w-full"
    />
    {seedSectionId && (
      <div className="flex items-center gap-3 mt-2">
        <span className="text-[11px] text-zinc-400 whitespace-nowrap">Strength</span>
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.05}
          value={seedStrength}
          onChange={(e) => onSeedStrength(Number(e.target.value))}
          className="flex-1 accent-pink-500"
        />
        <span className="text-[11px] text-pink-300 w-9 text-right">
          {formatDecimal(seedStrength, 2)}
        </span>
      </div>
    )}
  </div>
);
