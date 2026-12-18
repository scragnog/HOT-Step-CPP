// AutoTrimSection.tsx — render a buffer past the requested duration, then cut at
// the natural ending.
//
// The fade-out is stored in milliseconds and shown in seconds, which the
// descriptor's `scale` handles, so the row, the reset value and the store agree.
// Split out of GenerationDropdown (items 6 and 72).
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { accordionHeader } from '../accordionHeader';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';

const AUTO_TRIM_KEYS = [
  'autoTrimEnabled',
  'setAutoTrimEnabled',
  'setDurationBuffer',
  'setAutoTrimFadeMs',
] as const;

export const AutoTrimSection: React.FC = () => {
  const gp = useGlobalParamsSlice(AUTO_TRIM_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-autotrim', false);

  return (
    <div className="rounded-xl border border-amber-500/20 bg-amber-500/5 transition-all overflow-hidden">
      <div
        {...accordionHeader(open, () => setOpen(!open))}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-amber-500/5 transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-amber-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
            <Toggle checked={gp.autoTrimEnabled} onChange={gp.setAutoTrimEnabled} accent="amber" />
            <ParamLabel
              label="Auto-Trim Endings"
              underline={false}
              className="text-[10px] font-semibold text-amber-400 uppercase tracking-wider"
              info="Generates extra audio beyond the requested duration, then trims at the natural song ending. The fade-out only applies when no clean ending is found and the trim is forced at the original duration."
              onReset={paramReset('autoTrimEnabled')}
            />
          </div>
        </div>
        {gp.autoTrimEnabled && (
          <span
            onClick={(e) => {
              e.stopPropagation();
              gp.setDurationBuffer(15);
              gp.setAutoTrimFadeMs(2000);
            }}
            className="flex items-center gap-1 text-[10px] text-amber-400 hover:text-amber-300 transition-colors cursor-pointer"
          >
            <RotateCcw size={10} /> Reset
          </span>
        )}
      </div>
      {open && gp.autoTrimEnabled && (
        <div className="px-3 pb-3 space-y-3">
          <ParamSlider descriptor={GEN_PARAMS.durationBuffer} />
          <ParamSlider descriptor={GEN_PARAMS.autoTrimFadeMs} />
        </div>
      )}
    </div>
  );
};
