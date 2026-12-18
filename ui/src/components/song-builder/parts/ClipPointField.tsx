// ClipPointField.tsx — where an extension attaches to the song so far.
//
// The point is captured by scrubbing the global play bar, so the control loads
// the head there and then takes the playhead. It only means something against
// the current head and direction; the draft hook drops it when either changes.
//

import React from 'react';
import { MapPin, Play } from 'lucide-react';
import type { BuilderDirection } from '@/services/api';
import { formatDecimal } from '@/utils/format/format';
import { clamp } from '@/utils/format/clamp';

export interface ClipPointFieldProps {
  /** Never 'first': the field only renders for an append or a prepend. */
  direction: Exclude<BuilderDirection, 'first'>;
  clipPoint: number | null;
  onClipPoint: (point: number | null) => void;
  /** The head's duration, trusting the play bar when the saved one is 0. */
  headDuration: number;
  playheadTime: number;
  playingTrackId: string | null;
  headSongId: string;
  /** Load the head song into the global play bar so it can be scrubbed. */
  onPlayHead: () => void;
}

export const ClipPointField: React.FC<ClipPointFieldProps> = ({
  direction,
  clipPoint,
  onClipPoint,
  headDuration,
  playheadTime,
  playingTrackId,
  headSongId,
  onPlayHead,
}) => (
  <div className="mb-3 rounded-lg border border-white/10 bg-black/20 p-2.5">
    <div className="flex items-center justify-between mb-2">
      <span className="text-[11px] text-zinc-400">
        {direction === 'prepend' ? 'Connect intro at' : 'Extend from'}:{' '}
        <span className="text-pink-300 font-mono">
          {(clipPoint ?? (direction === 'prepend' ? 0 : headDuration)).toFixed(1)}s
        </span>
        {clipPoint == null && (
          <span className="text-zinc-600">
            {' '}
            (default {direction === 'prepend' ? 'start' : 'end'})
          </span>
        )}
      </span>
      {clipPoint != null && (
        <button
          onClick={() => onClipPoint(null)}
          className="text-[11px] text-zinc-500 hover:text-zinc-300"
        >
          Reset
        </button>
      )}
    </div>
    <div className="flex items-center gap-2">
      <button
        onClick={onPlayHead}
        className="px-2.5 py-1 rounded-lg bg-white/5 hover:bg-white/10 text-[11px] text-white flex items-center gap-1.5"
      >
        <Play size={11} /> Load song so far
      </button>
      <button
        onClick={() => {
          const cap = headDuration > 0 ? headDuration : playheadTime;
          onClipPoint(clamp(playheadTime, 0, cap));
        }}
        disabled={playingTrackId !== headSongId}
        className="px-2.5 py-1 rounded-lg bg-pink-500/80 hover:bg-pink-400 disabled:opacity-40 text-[11px] text-white flex items-center gap-1.5"
        data-tooltip="Scrub the play bar below to the spot, then capture it here"
      >
        <MapPin size={11} /> Set to playhead
        {playingTrackId === headSongId ? ` (${formatDecimal(playheadTime, 1)}s)` : ''}
      </button>
    </div>
    <p className="text-[10px] text-zinc-600 mt-1.5">
      {direction === 'prepend'
        ? 'Scrub the bar to where the intro should meet the song — anything before it becomes lead-in.'
        : 'Scrub the bar to where the next section should start — anything after it is replaced.'}
    </p>
  </div>
);
