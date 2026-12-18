// TrackCategoryGroup.tsx — one category's track toggles, shared by both stem
// selectors.
//
// `TrackSelector` rendered the same block twice (row 1: vocals/drums/other,
// row 2: instruments) with the palette duplicated beside it. The block now
// takes the category and the selection, so a new group is one map entry rather
// than a second copy of the JSX. The palettes and chip styles live in
// `trackListStyles.ts` so this file exports only the component (fast refresh).
import type React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { TRACK_LABELS } from '@/services/stemStudioApi';
import { CATEGORY_ACCENTS, CATEGORY_COLORS, trackListStyles } from './trackListStyles';

interface TrackCategoryGroupProps {
  category: string;
  tracks: string[];
  selectedTracks: string[];
  onToggle: (track: string) => void;
  /** The set a reset restores; a track outside it gets a reset affordance. */
  defaultTracks: readonly string[];
  /** What each track does, for the label's hover card. */
  trackInfo: Record<string, string>;
}

export const TrackCategoryGroup: React.FC<TrackCategoryGroupProps> = ({
  category,
  tracks,
  selectedTracks,
  onToggle,
  defaultTracks,
  trackInfo,
}) => (
  <div style={trackListStyles.categoryGroup}>
    <div style={{ ...trackListStyles.categoryLabel, color: CATEGORY_COLORS[category] }}>
      <span>●</span> {category.charAt(0).toUpperCase() + category.slice(1)}
    </div>
    <div style={trackListStyles.categoryTracks}>
      {tracks.map((track) => {
        const selected = selectedTracks.includes(track);
        return (
          <div key={track} style={trackListStyles.trackItem}>
            <Toggle
              size="sm"
              checked={selected}
              onChange={() => onToggle(track)}
              accent={CATEGORY_ACCENTS[category] ?? 'purple'}
            />
            <ParamLabel
              label={TRACK_LABELS[track] ?? track}
              info={trackInfo[track]}
              className={`text-[13px] font-medium ${selected ? 'text-[#d4d4d4]' : 'text-[#888]'}`}
              onReset={selected !== defaultTracks.includes(track) ? () => onToggle(track) : undefined}
            />
          </div>
        );
      })}
    </div>
  </div>
);
