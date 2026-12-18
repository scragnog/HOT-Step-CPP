// StemMixer.tsx — Shared interactive stem mixer
//
// Controlled component: parent owns volume/mute state.
// Supports real-time preview via Web Audio API.
// Decoupled from any specific stem source — accepts audio URLs directly.
//
// The engine is `stem-mixer/useStemPlayback` (buffers, transport, the progress
// clock), the title bar and seek bar are `MasterStrip`, each channel is
// `ChannelStrip`, and the mute/solo and grouping rules live in
// `stem-mixer/model/mixGraph.ts`. What is left here is layout plus the one piece
// of state the parent does not own: which channels are soloed.

import React, { useMemo, useState } from 'react';

import { Z } from '@/constants/zLayers';
import { useBackdropDismiss } from '@/components/shared/overlays/useBackdropDismiss';
import { CATEGORY_COLORS, groupStemsByCategory, isStemMuted } from './stem-mixer/model/mixGraph';
import { styles } from './stem-mixer/stemMixerStyles';
import { useStemPlayback } from './stem-mixer/useStemPlayback';
import { ChannelStrip } from './stem-mixer/ChannelStrip';
import { MasterStrip } from './stem-mixer/MasterStrip';
import type { MixerStemInfo, StemControl } from './stem-mixer/types';

// The shapes are re-exported here so every existing
// `from '@/components/shared/StemMixer'` import keeps working.
export type { MixerStemInfo, StemControl } from './stem-mixer/types';

interface StemMixerProps {
  jobId: string;
  stems: MixerStemInfo[];
  controls: StemControl[];
  onControlsChange: (controls: StemControl[]) => void;
  onClose?: () => void;
  onDownloadStem?: (stem: MixerStemInfo) => void;
  onDownloadAll?: () => void;
}

export const StemMixer: React.FC<StemMixerProps> = ({
  jobId,
  stems,
  controls,
  onControlsChange,
  onClose,
  onDownloadStem,
  onDownloadAll,
}) => {
  const backdropDismiss = useBackdropDismiss(() => onClose?.());
  const [soloed, setSoloed] = useState<Set<number>>(new Set());
  const { isPlaying, loadingStems, currentTime, duration, togglePlayback, handleSeek } =
    useStemPlayback({ jobId, stems, controls, soloed });

  // Group stems by category
  const groupedStems = useMemo(() => groupStemsByCategory(stems), [stems]);

  const updateControl = (index: number, partial: Partial<StemControl>) => {
    onControlsChange(controls.map((c) => (c.index === index ? { ...c, ...partial } : c)));
  };

  const toggleMute = (index: number) => {
    onControlsChange(controls.map((c) => (c.index === index ? { ...c, muted: !c.muted } : c)));
  };

  const toggleSolo = (index: number) => {
    setSoloed((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
  };

  const content = (
    <div
      style={{
        ...styles.container,
        width: '100%',
        maxWidth: '600px',
        maxHeight: '90vh',
        display: 'flex',
        flexDirection: 'column',
        overflowX: 'auto',
      }}
    >
      <MasterStrip
        isPlaying={isPlaying}
        loading={loadingStems}
        currentTime={currentTime}
        duration={duration}
        onTogglePlayback={togglePlayback}
        onSeek={handleSeek}
        onClose={onClose}
        onDownloadAll={onDownloadAll}
      />

      <div style={{ ...styles.stemList, overflowY: 'auto', minWidth: 380 }}>
        {groupedStems.map(({ category, stems: catStems }) => (
          <div key={category} style={styles.categoryGroup}>
            <div
              style={{
                ...styles.categoryLabel,
                borderColor: CATEGORY_COLORS[category] || '#666',
              }}
            >
              <span style={{ color: CATEGORY_COLORS[category] }}>●</span>{' '}
              {category.charAt(0).toUpperCase() + category.slice(1)}
              <span style={styles.stemCount}>({catStems.length})</span>
            </div>

            {catStems.map((stem) => {
              const ctrl = controls.find((c) => c.index === stem.index)!;
              return (
                <ChannelStrip
                  key={stem.index}
                  stem={stem}
                  ctrl={ctrl}
                  soloed={soloed.has(stem.index)}
                  audible={!isStemMuted(ctrl, soloed, stem.index)}
                  onToggleMute={() => toggleMute(stem.index)}
                  onToggleSolo={() => toggleSolo(stem.index)}
                  onVolume={(volume) => updateControl(stem.index, { volume })}
                  onDownload={onDownloadStem ? () => onDownloadStem(stem) : undefined}
                />
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );

  if (!onClose) return content;

  return (
    <div
      className={`fixed inset-0 ${Z.overlay} flex items-center justify-center p-4`}
      style={{ background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(4px)' }}
      {...backdropDismiss}
    >
      {content}
    </div>
  );
};
