// LssSection.tsx — the latent spectral suppressor (MDMAchine).
//
// Like the denoiser, the stage is on when its strength is above zero; the header
// switch writes 0.65 and 0. Split out of GenerationDropdown (items 6 and 72).
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { GLOBAL_PARAM_DEFAULTS, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { accordionHeader } from '../accordionHeader';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';

const LSS_KEYS = [
  'lssStrength',
  'setLssStrength',
  'lssDcRemove',
  'setLssDcRemove',
  'setLssVarThresh',
] as const;

export const LssSection: React.FC = () => {
  const gp = useGlobalParamsSlice(LSS_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-lss', false);

  return (
    <div className="rounded-xl border border-teal-500/20 bg-teal-500/5 transition-all overflow-hidden">
      <div
        {...accordionHeader(open, () => setOpen(!open))}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-teal-500/5 transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-teal-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
            <Toggle
              checked={gp.lssStrength > 0}
              onChange={(on) => gp.setLssStrength(on ? 0.65 : 0)}
              accent="teal"
            />
            <ParamLabel
              label="LSS"
              underline={false}
              className="text-[10px] font-semibold text-teal-400 uppercase tracking-wider"
              info="Latent Spectral Suppressor (MDMAchine): gates quiet latent channels before VAE decode. Channels below the variance threshold are attenuated toward 1 minus strength."
              onReset={
                gp.lssStrength !== GLOBAL_PARAM_DEFAULTS.lssStrength
                  ? () => gp.setLssStrength(GLOBAL_PARAM_DEFAULTS.lssStrength)
                  : undefined
              }
            />
          </div>
        </div>
        {gp.lssStrength > 0 && (
          <span
            onClick={(e) => {
              e.stopPropagation();
              gp.setLssStrength(0.0);
              gp.setLssVarThresh(0.15);
              gp.setLssDcRemove(true);
            }}
            className="flex items-center gap-1 text-[10px] text-teal-400 hover:text-teal-300 transition-colors cursor-pointer"
          >
            <RotateCcw size={10} /> Reset
          </span>
        )}
      </div>
      {open && gp.lssStrength > 0 && (
        <div className="px-3 pb-3 space-y-3">
          <ParamSlider descriptor={GEN_PARAMS.lssStrength} />
          <ParamSlider descriptor={GEN_PARAMS.lssVarThresh} />
          <div className="flex items-center justify-between">
            <ParamLabel
              label="DC Remove"
              className="text-xs text-zinc-500"
              rootClassName="flex"
              info="Removes each latent channel's DC offset (constant bias) in addition to the variance gating above. On by default."
              onReset={
                gp.lssDcRemove !== GLOBAL_PARAM_DEFAULTS.lssDcRemove
                  ? () => gp.setLssDcRemove(GLOBAL_PARAM_DEFAULTS.lssDcRemove)
                  : undefined
              }
            />
            <Toggle checked={gp.lssDcRemove} onChange={gp.setLssDcRemove} accent="teal" />
          </div>
        </div>
      )}
    </div>
  );
};
