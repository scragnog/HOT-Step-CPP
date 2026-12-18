// GenerateFooter.tsx — the generate button, its follow progress, and the lyric
// sheet preview that is sent with the request.
//
// The progress is the section job being followed (the studio's), so this part
// only renders it; cancelling is the same stop the audition panel offers.
//

import React from 'react';
import { Sparkles } from 'lucide-react';
import type { BuilderDirection } from '@/services/api';
import { plural } from '@/utils/format/plural';

export interface GenerateFooterProps {
  direction: BuilderDirection;
  /** The project's requested variant count, for the button label. */
  variantCount: number;
  isGenerating: boolean;
  /** 0–100. */
  progress: number;
  stage: string;
  /** The full lyric sheet the request will carry. */
  cumulativeLyrics: string;
  onGenerate: () => void;
  onCancel: () => void;
}

export const GenerateFooter: React.FC<GenerateFooterProps> = ({
  direction,
  variantCount,
  isGenerating,
  progress,
  stage,
  cumulativeLyrics,
  onGenerate,
  onCancel,
}) => (
  <>
    {isGenerating ? (
      <div className="space-y-2">
        <div className="h-2 rounded-full bg-black/30 overflow-hidden">
          <div className="h-full bg-pink-500 transition-all" style={{ width: `${progress}%` }} />
        </div>
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-zinc-500">{stage || 'Generating…'}</span>
          <button onClick={onCancel} className="text-[11px] text-zinc-500 hover:text-red-400">
            Cancel
          </button>
        </div>
      </div>
    ) : (
      <button
        onClick={onGenerate}
        className="w-full px-3 py-2.5 rounded-lg bg-pink-500 hover:bg-pink-400 text-white text-sm font-medium flex items-center justify-center gap-2 transition-colors"
      >
        <Sparkles size={16} /> Generate {variantCount} {plural(variantCount, 'variant')}
      </button>
    )}

    {/* Cumulative lyric preview */}
    {direction !== 'first' && (
      <details className="mt-3">
        <summary className="text-[11px] text-zinc-500 cursor-pointer hover:text-zinc-300">
          Preview cumulative lyrics sent to the model
        </summary>
        <pre className="mt-2 p-2 rounded-lg bg-black/30 text-[11px] text-zinc-400 whitespace-pre-wrap max-h-40 overflow-y-auto">
          {cumulativeLyrics}
        </pre>
      </details>
    )}
  </>
);
