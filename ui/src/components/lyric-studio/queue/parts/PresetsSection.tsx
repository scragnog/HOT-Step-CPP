/**
 * PresetsSection.tsx — the "Assign Presets" mode in one block.
 *
 * Split out of `QueuePanel.tsx`: the adapter/reference scales,
 * the album list and the file picker that fills the two paths. The picker is a
 * portal, so it can sit inside the section it belongs to.
 */

import React from 'react';
import { FileBrowserModal } from '@/components/shared/overlays/FileBrowserModal';
import { PresetsConfig } from './PresetsConfig';
import { PresetsList } from './PresetsList';
import { SectionList } from './SectionList';
import { presetStatsFor } from '../queueSelectionModel';
import type { PresetBulkAssignState } from '../usePresetBulkAssign';
import type { AlbumPreset, LyricsSet } from '@/services/lireekApi';

export interface PresetsSectionProps {
  presets: PresetBulkAssignState;
  presetMap: Map<number, AlbumPreset>;
  loading: boolean;
  lyricsSets: LyricsSet[];
  lmAdapterList: Array<{ path: string; name: string }>;
  selected: Set<number>;
  onToggle: (lyricsSetId: number) => void;
}

const fileName = (path: string) => (path ? path.split(/[\\/]/).pop() || '' : '');

export const PresetsSection: React.FC<PresetsSectionProps> = ({
  presets,
  presetMap,
  loading,
  lyricsSets,
  lmAdapterList,
  selected,
  onToggle,
}) => (
  <>
    <PresetsConfig
      stats={presetStatsFor(lyricsSets, presetMap)}
      filter={presets.presetFilter}
      onFilter={presets.setPresetFilter}
      adapter={{ path: presets.adapterPath, name: fileName(presets.adapterPath) }}
      onAdapterPath={presets.setAdapterPath}
      reference={{ path: presets.matcheringPath, name: fileName(presets.matcheringPath) }}
      onReferencePath={presets.setMatcheringPath}
      onBrowse={presets.openBrowser}
      groupsExpanded={presets.groupsExpanded}
      onGroupsExpanded={presets.setGroupsExpanded}
      scales={{
        selfAttn: presets.selfAttn,
        setSelfAttn: presets.setSelfAttn,
        crossAttn: presets.crossAttn,
        setCrossAttn: presets.setCrossAttn,
        mlp: presets.mlp,
        setMlp: presets.setMlp,
        condEmbed: presets.condEmbed,
        setCondEmbed: presets.setCondEmbed,
      }}
      lmAdapterPath={presets.lmAdapterPath}
      onLmAdapterPath={presets.setLmAdapterPath}
      lmAdapterList={lmAdapterList}
    />
    <SectionList narrow>
      <PresetsList
        loading={loading}
        lyricsSets={lyricsSets}
        presets={presetMap}
        filter={presets.presetFilter}
        selected={selected}
        onToggle={onToggle}
      />
    </SectionList>
    <FileBrowserModal
      open={presets.browserOpen}
      onClose={presets.closeBrowser}
      onSelect={presets.pickBrowserPath}
      mode="file"
      filter={presets.browserTarget === 'matchering' ? 'audio' : 'adapters'}
      title={
        presets.browserTarget === 'matchering' ? 'Select Reference Audio' : 'Select Adapter File'
      }
    />
  </>
);
