/**
 * AudioSection.tsx — the "Generate Audio" mode in one block.
 *
 * Split out of `QueuePanel.tsx`: the per-album settings strip
 * and the album list, both driven by the one `useAudioBulkQueue` result.
 */

import React from 'react';
import { AudioConfig } from './AudioConfig';
import { AudioList } from './AudioList';
import { SectionList } from './SectionList';
import type { AudioBulkQueue } from '../useAudioBulkQueue';

export interface AudioSectionProps {
  audio: AudioBulkQueue;
  /** The written-songs query is still loading. */
  loading: boolean;
  selected: Set<number>;
  onToggle: (lyricsSetId: number) => void;
  /** Changing the skip filter can hide selected songs, so the selection resets. */
  onSkipChanged: () => void;
}

export const AudioSection: React.FC<AudioSectionProps> = ({
  audio,
  loading,
  selected,
  onToggle,
  onSkipChanged,
}) => (
  <>
    <AudioConfig
      filter={audio.audioFilter}
      onFilter={audio.setAudioFilter}
      allTracks={audio.audioAllTracks}
      onAllTracks={audio.setAudioAllTracks}
      count={audio.audioCount}
      onCount={audio.setAudioCount}
      order={audio.audioOrder}
      onOrder={audio.setAudioOrder}
      skip={audio.audioSkip}
      onSkip={audio.setAudioSkip}
      onSkipChanged={onSkipChanged}
      loading={loading}
      selection={{
        albums: selected.size,
        songs: audio.audioSelectedTotal,
        available: audio.audioAlbums.length,
      }}
    />
    <SectionList narrow>
      <AudioList
        loading={loading}
        albumCount={audio.audioAlbums.length}
        rows={audio.audioVisible}
        filter={audio.audioFilter}
        skip={audio.audioSkip}
        selected={selected}
        onToggle={onToggle}
        tracksFor={audio.audioTracksFor}
      />
    </SectionList>
  </>
);
