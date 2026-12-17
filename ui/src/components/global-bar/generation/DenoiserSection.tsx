// DenoiserSection.tsx — the post-VAE spectral gate.
//
// The stage has no boolean field: a strength above zero is what turns it on, so
// the header switch writes 0.5 and 0. Split out of GenerationDropdown (items 6
// and 72).
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { accordionHeader } from '../accordionHeader';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';

const DENOISER_KEYS = [
  'denoiseStrength',
  'setDenoiseStrength',
  'setDenoiseSmoothing',
  'setDenoiseMix',
] as const;

export const DenoiserSection: React.FC = () => {
  const gp = useGlobalParamsSlice(DENOISER_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-denoiser', false);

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
            <Toggle
              checked={gp.denoiseStrength > 0}
              onChange={(on) => gp.setDenoiseStrength(on ? 0.5 : 0)}
              accent="amber"
            />
            <ParamLabel
              label="Denoiser"
              underline={false}
              className="text-[10px] font-semibold text-amber-400 uppercase tracking-wider"
              info="Spectral gate that removes VAE fuzz after decode. Higher strength = more aggressive noise suppression."
              onReset={paramReset('denoiseStrength')}
            />
          </div>
        </div>
        {gp.denoiseStrength > 0 && (
          <span
            onClick={(e) => {
              e.stopPropagation();
              gp.setDenoiseStrength(0.0);
              gp.setDenoiseSmoothing(0.7);
              gp.setDenoiseMix(0.25);
            }}
            className="flex items-center gap-1 text-[10px] text-amber-400 hover:text-amber-300 transition-colors cursor-pointer"
          >
            <RotateCcw size={10} /> Reset
          </span>
        )}
      </div>
      {open && gp.denoiseStrength > 0 && (
        <div className="px-3 pb-3 space-y-3">
          <ParamSlider descriptor={GEN_PARAMS.denoiseStrength} />
          <ParamSlider descriptor={GEN_PARAMS.denoiseSmoothing} />
          <ParamSlider descriptor={GEN_PARAMS.denoiseMix} />
        </div>
      )}
    </div>
  );
};
