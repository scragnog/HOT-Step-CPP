// TimelineStrip.tsx — the committed sections, in musical order.
//
// Each block previews its chosen audio through the global play bar and offers
// the two section actions (edit the fed-forward lyrics, delete). Playback and
// deletion are the studio's, so they arrive as callbacks.
//

import React from 'react';
import { Pause, Pencil, Play, Trash2 } from 'lucide-react';
import type { Song } from '@/types';
import type { BuilderSection } from '@/services/api';

export interface TimelineStripProps {
  timeline: BuilderSection[];
  /** The chosen "song so far" — the block marked as the head. */
  headId: string | null;
  playingTrackId: string | null;
  isPlaying: boolean;
  /** Bars/seconds label for a section, from the project's tempo. */
  sectionLenLabel: (section: BuilderSection) => string;
  onPlay: (song: Song | null, list: (Song | null)[]) => void;
  onEditLyrics: (section: BuilderSection) => void;
  onDelete: (sectionId: string) => void;
}

export const TimelineStrip: React.FC<TimelineStripProps> = ({
  timeline,
  headId,
  playingTrackId,
  isPlaying,
  sectionLenLabel,
  onPlay,
  onEditLyrics,
  onDelete,
}) => (
  <div>
    <h3 className="text-xs font-semibold text-zinc-400 uppercase tracking-wide mb-2">Timeline</h3>
    {timeline.length === 0 ? (
      <p className="text-xs text-zinc-600 py-4">
        No sections yet. Generate your first section below.
      </p>
    ) : (
      <div className="flex items-stretch gap-2 overflow-x-auto pb-2">
        {timeline.map((s, i) => {
          const isHead = s.id === headId;
          const isThis = playingTrackId === s.chosen?.id;
          return (
            <div
              key={s.id}
              className={`flex-shrink-0 w-40 rounded-xl border p-3 ${isHead ? 'border-pink-500/50 bg-pink-500/10' : 'border-white/10 bg-white/[0.03]'}`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                  #{i + 1}
                  {isHead ? ' · head' : ''}
                </span>
                <div className="flex items-center gap-1.5">
                  <Pencil
                    size={11}
                    className="text-zinc-600 hover:text-pink-300 cursor-pointer"
                    onClick={() => onEditLyrics(s)}
                    aria-label="Edit lyrics fed forward"
                  />
                  <Trash2
                    size={12}
                    className="text-zinc-600 hover:text-red-400 cursor-pointer"
                    onClick={() => onDelete(s.id)}
                  />
                </div>
              </div>
              <div className="text-sm text-white font-medium truncate">{s.label || 'Section'}</div>
              <div
                className="text-[11px] text-zinc-500 mb-2"
                data-tooltip={`Section length · ${s.direction}`}
              >
                {sectionLenLabel(s)} · {s.direction}
              </div>
              <button
                onClick={() =>
                  onPlay(
                    s.chosen,
                    timeline.map((t) => t.chosen),
                  )
                }
                className="w-full px-2 py-1.5 rounded-lg bg-black/20 hover:bg-black/30 text-xs text-white flex items-center justify-center gap-1.5"
              >
                {isThis && isPlaying ? <Pause size={12} /> : <Play size={12} />}
                {isThis && isPlaying ? 'Pause' : 'Play'}
              </button>
            </div>
          );
        })}
      </div>
    )}
  </div>
);
