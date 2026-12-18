/**
 * GenerateSection.tsx — the "Generate Lyrics" mode in one block.
 *
 * Split out of `QueuePanel.tsx`: the profile list, the
 * count/fill/no-think strip and the concurrency footer. `useGenerateBulkQueue`
 * owns the settings; the panel owns the selection.
 */

import React from 'react';
import { ConcurrencyRow } from './ConcurrencyRow';
import { GenerateConfig } from './GenerateConfig';
import { GenerateList } from './GenerateList';
import { SectionList } from './SectionList';
import type { GenerateBulkQueueState } from '../useGenerateBulkQueue';
import type { LyricsSet, Profile } from '@/services/lireekApi';

export interface GenerateSectionProps {
  profiles: Profile[];
  lyricsSets: LyricsSet[];
  selected: Set<number>;
  onToggle: (id: number) => void;
  genCounts: Map<number, number>;
  countsLoading: boolean;
  settings: GenerateBulkQueueState;
  concurrency: { value: number; onChange: (value: number) => void };
}

export const GenerateSection: React.FC<GenerateSectionProps> = ({
  profiles,
  lyricsSets,
  selected,
  onToggle,
  genCounts,
  countsLoading,
  settings,
  concurrency,
}) => (
  <>
    <SectionList>
      <GenerateList
        profiles={profiles}
        lyricsSets={lyricsSets}
        selected={selected}
        onToggle={onToggle}
        genCounts={genCounts}
        fillMode={settings.fillMode}
        fillTarget={settings.fillTarget}
        threshold={settings.thresholdValue}
      />
    </SectionList>
    <GenerateConfig
      fillMode={settings.fillMode}
      onFillMode={settings.setFillMode}
      fillTarget={settings.fillTarget}
      onFillTarget={settings.setFillTarget}
      count={settings.count}
      onCount={settings.setCount}
      noThink={settings.noThink}
      onNoThink={settings.setNoThink}
      threshold={settings.threshold}
      onThreshold={settings.setThreshold}
      countsLoading={countsLoading}
    />
    <ConcurrencyRow value={concurrency.value} onChange={concurrency.onChange} />
  </>
);
