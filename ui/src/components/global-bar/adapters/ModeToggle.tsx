// ModeToggle.tsx — Simple vs Advanced, the switch that decides whether the
// single adapter or the whole stack is sent.
//
// It resets like any other parameter; the paths and stack the hidden mode owns
// stay stored.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { paramReset } from '@/stores/globalParamsStore';

export interface ModeToggleProps {
  advanced: boolean;
  onChange: (advanced: boolean) => void;
}

export const ModeToggle: React.FC<ModeToggleProps> = ({ advanced, onChange }) => {
  const { t } = useTranslation();

  return (
    <>
      <ParamLabel
        label={t('adapter.adapterMode', 'Adapter mode')}
        rootClassName="flex"
        className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider"
        info={t(
          'adapter.adapterModeInfo',
          'Simple sends one adapter and its scale. Advanced sends the whole adapter stack, with per-adapter strengths and timestep windows.',
        )}
        onReset={paramReset('advancedAdapters')}
      />
      <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10">
        <button
          onClick={() => onChange(false)}
          className={`flex-1 px-3 py-1.5 text-xs font-medium transition-colors ${
            !advanced
              ? 'bg-zinc-200 dark:bg-zinc-700 text-white'
              : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
          }`}
        >
          {t('common.simple')}
        </button>
        <button
          onClick={() => onChange(true)}
          className={`flex-1 px-3 py-1.5 text-xs font-medium transition-colors ${
            advanced
              ? 'bg-zinc-200 dark:bg-zinc-700 text-white'
              : 'bg-white dark:bg-zinc-900 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
          }`}
        >
          {t('common.advanced')}
        </button>
      </div>
    </>
  );
};
