// LatentSection.tsx — latent shift/rescale and the custom timestep schedule.
//
// The custom schedule is a CSV string, so it is a text field rather than a
// descriptor row; the two knobs are descriptors. Split out of GenerationDropdown
// (items 6 and 72).
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { usePersistedState } from '@/hooks/usePersistedState';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';
import { inputClasses } from '../fieldStyles';

const LATENT_KEYS = [
  'customTimesteps',
  'setCustomTimesteps',
  'setLatentShift',
  'setLatentRescale',
] as const;

export const LatentSection: React.FC = () => {
  const gp = useGlobalParamsSlice(LATENT_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-latent', false);

  return (
    <div className="rounded-xl border border-indigo-500/20 bg-indigo-500/5 transition-all overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-indigo-500/5 transition-colors"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-indigo-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <span className="text-[10px] font-semibold text-indigo-400 uppercase tracking-wider">
            Latent Post-Processing
          </span>
        </div>
        <span
          onClick={(e) => {
            e.stopPropagation();
            gp.setLatentShift(0);
            gp.setLatentRescale(1);
            gp.setCustomTimesteps('');
          }}
          className="flex items-center gap-1 text-[10px] text-indigo-400 hover:text-indigo-300 transition-colors cursor-pointer"
        >
          <RotateCcw size={10} /> Reset
        </span>
      </button>
      {open && (
        <div className="px-3 pb-3 space-y-3">
          <ParamSlider descriptor={GEN_PARAMS.latentShift} />
          <ParamSlider descriptor={GEN_PARAMS.latentRescale} />
          <div>
            <ParamLabel
              label="Custom Timesteps"
              className="text-[10px] text-indigo-400"
              rootClassName="flex mb-1"
              info="CSV of descending floats. Overrides the schedule and the step count when set."
              onReset={paramReset('customTimesteps')}
            />
            <input
              className={inputClasses}
              value={gp.customTimesteps}
              onChange={(e) => gp.setCustomTimesteps(e.target.value)}
              placeholder="0.97,0.76,0.615,0.5,0.395,0.28,0.18,0.085,0"
            />
          </div>
        </div>
      )}
    </div>
  );
};
