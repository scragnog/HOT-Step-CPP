// AuditionPanel.tsx — the variants of the section being generated, as they land.
//
// Renders nothing when no section is being generated or auditioned (the studio
// then shows the composer instead). Choosing, deleting and stopping are the
// studio's section operations; previews go through the global play bar.
//

import React from 'react';
import { Check, Loader2, Pause, Play, Sparkles } from 'lucide-react';
import type { Song } from '@/types';
import type { BuilderSection } from '@/services/api';

export interface AuditionPanelProps {
  /** The section being generated/auditioned; null hides the panel. */
  section: BuilderSection | null;
  /** The project's requested variant count, for the in-flight placeholders. */
  variantCount: number;
  /** Follow progress line while the section generates. */
  stage: string;
  playingTrackId: string | null;
  isPlaying: boolean;
  onPlay: (song: Song | null, list: (Song | null)[]) => void;
  onChoose: (sectionId: string, song: Song) => void;
  onDelete: (sectionId: string) => void;
  onStop: (sectionId: string) => void;
}

export const AuditionPanel: React.FC<AuditionPanelProps> = ({
  section,
  variantCount,
  stage,
  playingTrackId,
  isPlaying,
  onPlay,
  onChoose,
  onDelete,
  onStop,
}) => {
  if (!section) return null;

  return (
    <div className="rounded-2xl border border-pink-500/30 bg-pink-500/[0.06] p-4">
      <div className="flex items-center justify-between mb-1">
        <h3 className="text-sm font-semibold text-white flex items-center gap-2">
          <Sparkles size={15} className="text-pink-400" /> Pick a variant for “
          {section.label || 'section'}”
        </h3>
        {section.status === 'generating' && (
          <span className="text-[11px] text-pink-300 flex items-center gap-1.5">
            <Loader2 size={12} className="animate-spin" /> {stage || 'Generating…'}
          </span>
        )}
      </div>
      <p className="text-[11px] text-zinc-500 mb-3">
        Options appear as they finish — audition and pick as soon as your favourite lands. All share
        the same prior song and differ only in this new section.
      </p>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        {section.candidates.map((c, i) => {
          const isThis = playingTrackId === c.id;
          return (
            <div
              key={c.id}
              className="rounded-xl border border-white/10 bg-white/[0.03] p-3 flex items-center gap-3"
            >
              <button
                onClick={() => onPlay(c, section.candidates)}
                className="w-9 h-9 rounded-full bg-pink-500 hover:bg-pink-400 flex items-center justify-center flex-shrink-0"
                aria-label="Play in the bar below — scrub to audition" data-tooltip="Play in the bar below — scrub to audition"
              >
                {isThis && isPlaying ? (
                  <Pause size={15} className="text-white" />
                ) : (
                  <Play size={15} className="text-white" />
                )}
              </button>
              <div className="flex-1 min-w-0">
                <div className="text-sm text-white">Option {i + 1}</div>
                <div className="text-[11px] text-zinc-500">
                  {Math.round(Number(c.duration) || 0)}s
                </div>
              </div>
              <button
                onClick={() => onChoose(section.id, c)}
                className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium flex items-center gap-1.5"
              >
                <Check size={13} /> Use
              </button>
            </div>
          );
        })}
        {/* Placeholder slots for variants still in flight */}
        {section.status === 'generating' &&
          Array.from({
            length: Math.max(0, variantCount - section.candidates.length),
          }).map((_, k) => (
            <div
              key={`ph-${k}`}
              className="rounded-xl border border-dashed border-white/10 bg-white/[0.02] p-3 flex items-center gap-3 text-zinc-600"
            >
              <Loader2 size={15} className="animate-spin flex-shrink-0" />
              <span className="text-xs">
                Generating option {section.candidates.length + k + 1}…
              </span>
            </div>
          ))}
      </div>
      <div className="flex items-center gap-4 mt-3">
        <button
          onClick={() => onDelete(section.id)}
          className="text-[11px] text-zinc-500 hover:text-red-400"
        >
          Discard{section.status === 'generating' ? ' & stop' : ' these variants'}
        </button>
        {section.status === 'generating' && (
          <button
            onClick={() => onStop(section.id)}
            className="text-[11px] text-zinc-500 hover:text-amber-400"
          >
            Stop &amp; keep what's done
          </button>
        )}
      </div>
    </div>
  );
};
