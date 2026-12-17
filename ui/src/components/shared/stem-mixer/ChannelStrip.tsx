// ChannelStrip.tsx — one stem's row: its name and stage badge, mute and solo,
// the volume slider and the per-stem download.
//
// Split out of `StemMixer.tsx`. The row had to recompute the mute/solo rule the
// gain-node effect also used; it now receives the decision, so the strip's
// dimming and the audio cannot disagree.

import React from 'react';
import { Download } from 'lucide-react';

import { formatPercent } from '@/utils/format/format';
import { styles } from './stemMixerStyles';
import type { MixerStemInfo, StemControl } from './types';

export type ChannelStripProps = {
  stem: MixerStemInfo;
  ctrl: StemControl;
  soloed: boolean;
  /** False when muted or soloed out: the row dims and its gain node is 0. */
  audible: boolean;
  onToggleMute: () => void;
  onToggleSolo: () => void;
  onVolume: (volume: number) => void;
  onDownload?: () => void;
};

export const ChannelStrip: React.FC<ChannelStripProps> = ({
  stem,
  ctrl,
  soloed,
  audible,
  onToggleMute,
  onToggleSolo,
  onVolume,
  onDownload,
}) => (
  <div style={{ ...styles.stemRow, opacity: audible ? 1 : 0.5 }}>
    <div style={styles.stemInfo}>
      <span style={styles.stemName}>{stem.name}</span>
      {stem.stage !== undefined && <span style={styles.stageBadge}>S{stem.stage}</span>}
    </div>

    <div style={styles.stemControls}>
      <button
        onClick={onToggleMute}
        style={{
          ...styles.tinyButton,
          background: ctrl.muted ? '#ef4444' : '#333',
        }}
        data-tooltip={ctrl.muted ? 'Unmute' : 'Mute'}
      >
        M
      </button>

      <button
        onClick={onToggleSolo}
        style={{
          ...styles.tinyButton,
          background: soloed ? '#eab308' : '#333',
          color: soloed ? '#000' : '#fff',
        }}
        data-tooltip={soloed ? 'Unsolo' : 'Solo'}
      >
        S
      </button>

      <input
        type="range"
        min="0"
        max="200"
        value={Math.round(ctrl.volume * 100)}
        onChange={(e) => onVolume(parseInt(e.target.value) / 100)}
        style={styles.slider}
      />
      <span style={styles.volumeLabel}>{formatPercent(ctrl.volume)}</span>

      {onDownload && (
        <button
          onClick={onDownload}
          style={{ ...styles.tinyButton, background: 'transparent', color: '#888' }}
          aria-label={`Download ${stem.name}`} data-tooltip={`Download ${stem.name}`}
        >
          <Download size={12} />
        </button>
      )}
    </div>
  </div>
);
