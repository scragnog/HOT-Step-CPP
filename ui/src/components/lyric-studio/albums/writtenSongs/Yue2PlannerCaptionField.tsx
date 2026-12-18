// Yue2PlannerCaptionField.tsx — the YuE2 PLANNER caption: one sentence, fixed
// order. Plain editable text — no source control here, because a song that HAS
// one no longer borrows a dataset track's caption (captionForBackend prefers it
// over the source pick in Yue2CaptionField).

import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import type { Generation } from '@/services/lireekApi';

export const Yue2PlannerCaptionField: React.FC<{
  gen: Generation;
  onSave: (value: string) => void;
}> = ({ gen, onSave }) => (
  <div className="px-3 py-2 rounded-lg bg-white/5 border border-zinc-200 dark:border-white/5">
    <ParamLabel
      label="YuE2 Caption — one sentence: language → genre → vocal → instruments → mood → production → BPM"
      info="YuE2's own one-sentence planner caption, in that fixed field order. When present it is what a YuE2 render is prompted with, taking priority over the ACE-Step caption's dataset-track source pick above. Blank falls back to a dataset-track caption instead."
      className="text-[10px] text-zinc-500 uppercase tracking-wider"
      rootClassName="block mb-1"
    />
    <textarea
      key={`yue2-${gen.id}`}
      className="w-full bg-transparent text-xs font-mono text-zinc-700 dark:text-zinc-300 focus:outline-none border-b border-transparent hover:border-white/20 focus:border-cyan-500/50 transition-colors resize-y"
      rows={gen.caption_yue2 ? 3 : 2}
      placeholder="None — written before this field existed, or the YuE2 caption call failed. A YuE2 render falls back to a dataset-track caption."
      defaultValue={gen.caption_yue2 || ''}
      onBlur={(e) => {
        if (e.target.value !== (gen.caption_yue2 || '')) onSave(e.target.value);
      }}
    />
  </div>
);
