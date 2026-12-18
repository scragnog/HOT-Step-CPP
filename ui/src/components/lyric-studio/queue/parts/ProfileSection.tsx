/**
 * ProfileSection.tsx — the "Build Profiles" mode in one block.
 *
 * Split out of `QueuePanel.tsx`: a mode's list, its controls
 * and its shared footer read as one section, so the panel renders five
 * one-line branches instead of five interleaved conditionals.
 */

import React from 'react';
import { ConcurrencyRow } from './ConcurrencyRow';
import { ProfileList } from './ProfileList';
import { SectionList } from './SectionList';
import type { LyricsSet, Profile } from '@/services/lireekApi';

export interface ProfileSectionProps {
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  selected: Set<number>;
  onToggle: (id: number) => void;
  concurrency: { value: number; onChange: (value: number) => void };
}

export const ProfileSection: React.FC<ProfileSectionProps> = ({
  lyricsSets,
  profiles,
  selected,
  onToggle,
  concurrency,
}) => (
  <>
    <SectionList>
      <ProfileList
        lyricsSets={lyricsSets}
        profiles={profiles}
        selected={selected}
        onToggle={onToggle}
      />
    </SectionList>
    <ConcurrencyRow value={concurrency.value} onChange={concurrency.onChange} />
  </>
);
