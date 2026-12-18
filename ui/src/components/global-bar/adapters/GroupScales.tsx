// GroupScales.tsx — per-layer-class scaling, collapsed behind one row.
//
// The dot marks a non-default set, because the scales are invisible when the
// panel is closed and a stale one would otherwise silently change the sound.
//
import React from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { Slider } from '@/components/shared/controls/Slider';
import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import { GROUP_INFO } from './adapterCatalog';
import type { GlobalParamsState } from '@/stores/globalParamsStore';

export interface GroupScalesProps {
  open: boolean;
  onToggleOpen: () => void;
  /** True when every group still sits at its default (no dot). */
  allDefault: boolean;
  scales: GlobalParamsState['adapterGroupScales'];
  onChange: (key: keyof GlobalParamsState['adapterGroupScales'], value: number) => void;
  onReset: () => void;
}

export const GroupScales: React.FC<GroupScalesProps> = ({
  open,
  onToggleOpen,
  allDefault,
  scales,
  onChange,
  onReset,
}) => {
  const { t } = useTranslation();

  return (
    <>
      <button
        onClick={onToggleOpen}
        className="flex items-center gap-2 text-xs text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
      >
        <ChevronDown
          size={12}
          className={`transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
        />
        {t('adapter.groupScales')}
        {!allDefault && (
          <span className="w-1.5 h-1.5 rounded-full bg-pink-500" data-tooltip="Group scales modified" />
        )}
      </button>

      {open && (
        <div className="rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 p-3 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-semibold text-zinc-600 dark:text-zinc-400 uppercase tracking-wider">
              {t('adapter.layerScales')}
            </span>
            <button
              type="button"
              onClick={onReset}
              className="flex items-center gap-1 text-[10px] text-zinc-600 dark:text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
            >
              <RotateCcw size={10} /> Reset
            </button>
          </div>
          {GROUP_INFO.map(({ key, label, help }) => (
            <div key={key}>
              <Slider
                label={label}
                info={help}
                value={scales[key]}
                onChange={(v) => onChange(key, v)}
                min={0}
                max={4}
                step={0.05}
                showInput
                defaultValue={GLOBAL_PARAM_DEFAULTS.adapterGroupScales[key]}
              />
            </div>
          ))}
        </div>
      )}
    </>
  );
};
