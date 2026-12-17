// PerfSection.tsx — the three speed-for-quality knobs, in one accordion.
//
// Split out of GenerationDropdown (items 6 and 72). The accordion owns its own
// open state: it is one of five, and the parent no longer needs to know which
// are expanded to render them.
import React from 'react';
import { ChevronDown, RotateCcw, Zap } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { formatPercent } from '@/utils/format/format';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';

const PERF_KEYS = [
  'cfgCutoffRatio',
  'lmCfgCutoffRatio',
  'cacheRatio',
  'setCfgCutoffRatio',
  'setLmCfgCutoffRatio',
  'setCacheRatio',
] as const;

export const PerfSection: React.FC = () => {
  const gp = useGlobalParamsSlice(PERF_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-perf', false);
  const active = gp.cfgCutoffRatio < 1 || gp.lmCfgCutoffRatio < 1 || gp.cacheRatio > 0;

  return (
    <div
      className={`rounded-xl border transition-all overflow-hidden ${
        active
          ? 'border-amber-500/20 bg-amber-500/5'
          : 'border-zinc-200 dark:border-white/10 bg-zinc-100/30 dark:bg-zinc-800/30'
      }`}
    >
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-amber-500/5 transition-colors"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-amber-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <Zap size={14} className={active ? 'text-amber-400' : 'text-zinc-500'} />
          <ParamLabel
            label="Performance"
            underline={false}
            className="text-[10px] font-semibold text-amber-400 uppercase tracking-wider"
            info="Three ways to buy speed with quality. All three are off by default, and all three are safe to leave alone."
          />
        </div>
        {active && (
          <span className="text-[10px] text-amber-400/60 font-mono">
            {gp.cfgCutoffRatio < 1 ? `CFG ${formatPercent(gp.cfgCutoffRatio)}` : ''}
            {gp.cfgCutoffRatio < 1 && gp.lmCfgCutoffRatio < 1 ? ' · ' : ''}
            {gp.lmCfgCutoffRatio < 1 ? `LM ${formatPercent(gp.lmCfgCutoffRatio)}` : ''}
            {(gp.cfgCutoffRatio < 1 || gp.lmCfgCutoffRatio < 1) && gp.cacheRatio > 0 ? ' · ' : ''}
            {gp.cacheRatio > 0 ? `Cache ${formatPercent(gp.cacheRatio)}` : ''}
          </span>
        )}
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-3 border-t border-zinc-200 dark:border-white/5">
          <ParamSlider descriptor={GEN_PARAMS.cfgCutoffRatio} />
          <ParamSlider descriptor={GEN_PARAMS.lmCfgCutoffRatio} />
          <ParamSlider descriptor={GEN_PARAMS.cacheRatio} />
          <button
            type="button"
            onClick={() => {
              gp.setCfgCutoffRatio(1);
              gp.setLmCfgCutoffRatio(1);
              gp.setCacheRatio(0);
            }}
            className="flex items-center gap-1 text-[10px] text-amber-400 hover:text-amber-300 transition-colors"
          >
            <RotateCcw size={10} /> Reset to defaults
          </button>
        </div>
      )}
    </div>
  );
};
