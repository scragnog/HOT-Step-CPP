/**
 * FetchSection.tsx — the "Fetch Lyrics" mode in one block.
 *
 * Split out of `QueuePanel.tsx`: the input editors and the
 * result list, both from the one `useFetchLyricsQueue` result.
 */

import React from 'react';
import { FetchConfig } from './FetchConfig';
import { FetchList } from './FetchList';
import { SectionList } from './SectionList';
import type { FetchLyricsQueueState } from '../useFetchLyricsQueue';

export interface FetchSectionProps {
  fetch: FetchLyricsQueueState;
}

export const FetchSection: React.FC<FetchSectionProps> = ({ fetch }) => (
  <>
    <FetchConfig
      inputMode={fetch.fetchInputMode}
      onInputMode={fetch.setFetchInputMode}
      maxSongs={fetch.fetchMaxSongs}
      onMaxSongs={fetch.setFetchMaxSongs}
      pasteText={fetch.pasteText}
      onPasteText={fetch.setPasteText}
      running={fetch.fetchRunning}
      parsedCount={fetch.parsedCount}
      rows={{
        items: fetch.structuredRows,
        onAdd: fetch.addStructuredRow,
        onRemove: fetch.removeStructuredRow,
        onUpdate: fetch.updateStructuredRow,
      }}
    />
    <SectionList>
      <FetchList items={fetch.fetchQueue} inputMode={fetch.fetchInputMode} />
    </SectionList>
  </>
);
