// CoverStudio.tsx — Main Cover Studio orchestrator
// Composes: SourcePanel, ArtistSettingsPanel

import React from 'react';
import { BackendCapabilityGate } from '@/components/shared/status/BackendCapabilityGate';
import { CoverResizeHandle } from './source/CoverResizeHandle';
import type { CoverStudioProps } from './hooks/useCoverStudio';
import { useCoverStudio } from './hooks/useCoverStudio';
import { CoverBuildTabs } from './parts/CoverBuildTabs';
import { CoverSourceColumn } from './parts/CoverSourceColumn';
import { CoverScoreColumn } from './parts/CoverScoreColumn';
import { CoverSettingsColumn } from './parts/CoverSettingsColumn';

export const CoverStudio: React.FC<CoverStudioProps> = ({ coverSource }) => {
  const studio = useCoverStudio(coverSource);
  const {
    yue2Mode,
    buildMode,
    renderBuildPage,
    audioOnly,
    sourceWidth,
    setSourceWidth,
    settingsWidth,
    setSettingsWidth,
    startResize,
  } = studio;

  return (
    <BackendCapabilityGate feature="cover">
      <div className="flex flex-col w-full h-full bg-zinc-50 dark:bg-suno overflow-hidden">
        <CoverBuildTabs sp={studio} />
        {yue2Mode && buildMode && renderBuildPage()}

        {/* Main workspace */}
        {/* Scrolls sideways when the three panels' minimum widths don't fit.
          Hidden, not unmounted, on the Build page, so the lead sheet keeps its state. */}
        <div
          className={`flex-1 flex overflow-x-auto overflow-y-hidden ${yue2Mode && buildMode ? 'hidden' : ''}`}
        >
          <CoverSourceColumn sp={studio} />

          {!audioOnly && (
            <CoverResizeHandle
              label="Resize source column"
              direction="horizontal"
              onMouseDown={(e) => startResize(e, sourceWidth, setSourceWidth, 240, 900)}
            />
          )}
          {!audioOnly && <CoverScoreColumn sp={studio} />}
          <CoverSettingsColumn sp={studio} />
          {yue2Mode && (
            <CoverResizeHandle
              label="Resize generation settings column"
              direction="horizontal"
              onMouseDown={(e) => startResize(e, settingsWidth, setSettingsWidth, 300, 900)}
            />
          )}
        </div>
      </div>
    </BackendCapabilityGate>
  );
};
