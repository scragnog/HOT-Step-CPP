/**
 * ModeTabs.tsx — the five-way mode switch at the top of the queue panel.
 *
 * Split out of `QueuePanel.tsx`. A press reports the mode
 * only; the panel clears the selection and refreshes the mode's data, because
 * which cache a mode reads is the panel's business.
 */

import React from 'react';
import { Music, Search, Settings2, Sparkles, Wand2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { QueueMode } from '../queueSelectionModel';

interface Tab {
  mode: QueueMode;
  icon: React.ReactNode;
  label: string;
  /** Set when `label` is an i18n key rather than display text. */
  labelKey?: boolean;
  active: string;
}

const TABS: Tab[] = [
  { mode: 'profile', icon: <Sparkles className="w-3.5 h-3.5" />, label: 'Build Profiles', active: 'bg-amber-500/20 text-amber-300' },
  { mode: 'generate', icon: <Wand2 className="w-3.5 h-3.5" />, label: 'Generate Lyrics', active: 'bg-green-500/20 text-green-300' },
  { mode: 'audio', icon: <Music className="w-3.5 h-3.5" />, label: 'lyric.generateAudio', labelKey: true, active: 'bg-purple-500/20 text-purple-300' },
  { mode: 'presets', icon: <Settings2 className="w-3.5 h-3.5" />, label: 'Assign Presets', active: 'bg-pink-500/20 text-pink-300' },
  { mode: 'fetch-lyrics', icon: <Search className="w-3.5 h-3.5" />, label: 'Fetch Lyrics', active: 'bg-cyan-500/20 text-cyan-300' },
];

const INACTIVE =
  'text-zinc-600 dark:text-zinc-400 hover:text-zinc-800 dark:text-zinc-200 hover:bg-white/5';

export interface ModeTabsProps {
  mode: QueueMode;
  onMode: (mode: QueueMode) => void;
}

export const ModeTabs: React.FC<ModeTabsProps> = ({ mode, onMode }) => {
  const { t } = useTranslation();
  return (
    <div className="flex items-center gap-2 px-6 pt-4">
      {TABS.map((tab) => (
        <button
          key={tab.mode}
          onClick={() => onMode(tab.mode)}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition-colors ${mode === tab.mode ? tab.active : INACTIVE}`}
        >
          {tab.icon} {tab.labelKey ? t(tab.label) : tab.label}
        </button>
      ))}
    </div>
  );
};
