// AbToggle.tsx — the two controls that only exist during an A/B comparison:
// switch sides, and leave the comparison.
import React from 'react';
import { X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { HintButton } from '@/components/shared/controls/HintButton';

export interface AbToggleProps {
  abActiveLabel: 'A' | 'B';
  onToggleAB: () => void;
  onExitABMode: () => void;
}

export const AbToggle: React.FC<AbToggleProps> = ({ abActiveLabel, onToggleAB, onExitABMode }) => {
  const { t } = useTranslation();
  return (
    <>
      <HintButton
        label={t('player.abSwitch', 'Switch A/B')}
        info={t(
          'player.abSwitchInfo',
          'Switches between the two comparison tracks without leaving the player. The label shows which one is playing.',
        )}
        onClick={onToggleAB}
        className={`px-2 py-1 rounded-lg text-xs font-bold transition-all ${
          abActiveLabel === 'A'
            ? 'bg-blue-500/15 text-blue-400 border border-blue-500/25 shadow-[0_0_8px_rgba(59,130,246,0.15)]'
            : 'bg-orange-500/15 text-orange-400 border border-orange-500/25 shadow-[0_0_8px_rgba(249,115,22,0.15)]'
        }`}
        ariaLabel={t('player.abSwitch', 'Switch A/B')}
      >
        {abActiveLabel}
      </HintButton>
      <HintButton
        label={t('player.exitAB', 'Exit A/B')}
        info={t(
          'player.exitABInfo',
          'Leaves A/B comparison and returns the player to the normal single-track controls.',
        )}
        onClick={onExitABMode}
        className="p-1 rounded-lg text-zinc-600 hover:text-red-400 hover:bg-red-500/10 transition-colors"
        ariaLabel={t('player.exitAB', 'Exit A/B')}
      >
        <X size={14} />
      </HintButton>
    </>
  );
};

