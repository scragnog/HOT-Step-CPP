// LyricModeSelector.tsx — Instrumental / Lyrics / Lyrics + AI, as a segmented
// control.
//
// Split out of `InstaGenPanel.tsx` so the panel reads as one labelled control
// per line rather than a hundred lines of button classes in the middle.

import React from 'react';
import { Bot, Mic, MicOff } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import type { LyricMode } from '../hooks/useInstaPreview';

const MODES = [
  { value: 'instrumental' as LyricMode, label: 'Instrumental', icon: MicOff },
  { value: 'lyrics' as LyricMode, label: 'Lyrics', icon: Mic },
  { value: 'lyrics-ai' as LyricMode, label: 'Lyrics + AI', icon: Bot },
];

export type LyricModeSelectorProps = {
  value: LyricMode;
  onChange: (mode: LyricMode) => void;
};

export const LyricModeSelector: React.FC<LyricModeSelectorProps> = ({ value, onChange }) => (
  <div>
    <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
      <ParamLabel
        label="Vocal Mode"
        info="How the song gets its lyrics. Instrumental: no lyrics at all. Lyrics: the built-in LM writes lyrics on its own, on a random topic. Lyrics + AI: an external LLM writes lyrics from a subject you give it, using the provider and model chosen below."
        onReset={value !== 'lyrics' ? () => onChange('lyrics') : undefined}
      />
    </label>
    <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
      {MODES.map(({ value: mode, label, icon: Icon }) => (
        <button
          key={mode}
          onClick={() => onChange(mode)}
          className={`
            flex-1 flex items-center justify-center gap-1.5 py-2 text-xs font-medium transition-all duration-200
            ${
              value === mode
                ? 'bg-gradient-to-r from-pink-500 to-rose-500 text-white shadow-inner'
                : 'bg-zinc-50 dark:bg-white/5 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-white/10'
            }
          `}
        >
          <Icon size={13} />
          {label}
        </button>
      ))}
    </div>
  </div>
);
