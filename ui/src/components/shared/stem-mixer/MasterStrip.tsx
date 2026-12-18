// MasterStrip.tsx — the mixer's title bar and its transport row: preview/stop,
// download-all and the seek bar with the elapsed and total times.
//
// Split out of `StemMixer.tsx`. It renders only: the audio clock and the
// transport live in `useStemPlayback`, so this strip can be read as markup.

import React from 'react';
import { Download } from 'lucide-react';

import { formatTrackDuration } from '@/utils/format/trackDuration';
import { styles } from './stemMixerStyles';

export type MasterStripProps = {
  isPlaying: boolean;
  loading: boolean;
  currentTime: number;
  duration: number;
  onTogglePlayback: () => void;
  onSeek: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onClose?: () => void;
  onDownloadAll?: () => void;
};

export const MasterStrip: React.FC<MasterStripProps> = ({
  isPlaying,
  loading,
  currentTime,
  duration,
  onTogglePlayback,
  onSeek,
  onClose,
  onDownloadAll,
}) => (
  <>
    <div style={styles.header}>
      <h3 style={styles.title}>🎛️ Stem Mixer</h3>
      {onClose && (
        <button
          onClick={onClose}
          className="text-zinc-600 dark:text-zinc-400 hover:text-white transition-colors"
          style={{ marginLeft: 'auto', marginRight: 16 }}
        >
          ✕
        </button>
      )}
      <div style={styles.headerButtons}>
        <button
          onClick={onTogglePlayback}
          disabled={loading}
          style={{ ...styles.button, ...(isPlaying ? styles.buttonActive : {}) }}
        >
          {loading ? '⏳ Loading...' : isPlaying ? '⏹ Stop' : '▶ Preview'}
        </button>
        {onDownloadAll && (
          <button
            onClick={onDownloadAll}
            style={{ ...styles.button, display: 'flex', alignItems: 'center', gap: 4 }}
            data-tooltip="Download all stems as ZIP"
          >
            <Download size={13} /> All
          </button>
        )}
      </div>
    </div>

    {duration > 0 && (
      <div
        style={{
          padding: '16px 0',
          borderBottom: '1px solid rgba(255,255,255,0.05)',
          marginBottom: 12,
          display: 'flex',
          alignItems: 'center',
          gap: 12,
        }}
      >
        <span
          style={{
            fontSize: 12,
            color: '#a3a3a3',
            fontFamily: 'monospace',
            width: 40,
            textAlign: 'right',
          }}
        >
          {formatTrackDuration(currentTime)}
        </span>
        <input
          type="range"
          min="0"
          max={duration}
          step="0.1"
          value={currentTime}
          onChange={onSeek}
          style={{ flex: 1, accentColor: '#ec4899', height: 4, cursor: 'pointer' }}
        />
        <span style={{ fontSize: 12, color: '#a3a3a3', fontFamily: 'monospace', width: 40 }}>
          {formatTrackDuration(duration)}
        </span>
      </div>
    )}
  </>
);
