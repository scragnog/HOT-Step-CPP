// DcwSection.tsx — wavelet-domain SNR-t bias correction, with the switch in the
// accordion header and one or two band scalers depending on the mode.
//
// Split out of GenerationDropdown (items 6 and 72). The two scalers share a
// descriptor each; only the label changes with the mode, because "Low-Freq
// Scaler" is redundant when it is the band's only one.
import React from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { accordionHeader } from '../accordionHeader';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';
import { selectClasses } from '../fieldStyles';

const DCW_KEYS = [
  'dcwEnabled',
  'setDcwEnabled',
  'dcwMode',
  'setDcwMode',
  'dcwLowScaler',
  'setDcwLowScaler',
  'dcwHighScaler',
  'setDcwHighScaler',
] as const;

// The four DCW modes differ enough that one blurb cannot cover them all, so
// this hover card follows the selection.
const DCW_MODE_INFO: Record<string, string> = {
  low: 'Corrects low-frequency wavelet bands - tightens bass, kick and rhythm without touching treble.',
  high: 'Corrects high-frequency wavelet bands - sharpens hi-hats, vocals and presence.',
  double: 'Independent correction on both low and high bands, with separate scalers for each.',
  pix: 'Applies correction directly in latent space, bypassing wavelet decomposition. More uniform but less targeted.',
};

export const DcwSection: React.FC = () => {
  const gp = useGlobalParamsSlice(DCW_KEYS);
  const [open, setOpen] = usePersistedState('hs-genAccordion-dcw', false);

  return (
    <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 transition-all overflow-hidden">
      <div
        {...accordionHeader(open, () => setOpen(!open))}
        className="w-full flex items-center justify-between px-3 py-2 hover:bg-emerald-500/5 transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2">
          <ChevronDown
            size={12}
            className={`text-emerald-400 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
          <div className="flex items-center gap-1.5" onClick={(e) => e.stopPropagation()}>
            <Toggle checked={gp.dcwEnabled} onChange={gp.setDcwEnabled} accent="emerald" />
            <ParamLabel
              label="DCW Correction"
              underline={false}
              className="text-[10px] font-semibold text-emerald-400 uppercase tracking-wider"
              info="Wavelet-domain SNR-t bias correction (CVPR 2026). The scaler is dynamically modulated by timestep."
              onReset={paramReset('dcwEnabled')}
            />
          </div>
        </div>
        {gp.dcwEnabled && (
          <span
            onClick={(e) => {
              e.stopPropagation();
              gp.setDcwMode('double');
              gp.setDcwLowScaler(0.2);
              gp.setDcwHighScaler(0.2);
            }}
            className="flex items-center gap-1 text-[10px] text-emerald-400 hover:text-emerald-300 transition-colors cursor-pointer"
          >
            <RotateCcw size={10} /> Reset
          </span>
        )}
      </div>
      {open && gp.dcwEnabled && (
        <div className="px-3 pb-3 space-y-3">
          <div>
            <ParamLabel
              label="Correction Mode"
              info={DCW_MODE_INFO[gp.dcwMode]}
              className="text-[10px] text-emerald-400"
              rootClassName="flex mb-1"
              onReset={paramReset('dcwMode')}
            />
            <StyledSelect
              accent="emerald"
              className={selectClasses}
              value={gp.dcwMode}
              onChange={gp.setDcwMode}
              options={[
                { value: 'low', label: 'Low-Frequency' },
                { value: 'high', label: 'High-Frequency' },
                { value: 'double', label: 'Both (Low + High)' },
                { value: 'pix', label: 'Pixel-Space (No Wavelets)' },
              ]}
            />
          </div>
          {(gp.dcwMode === 'low' || gp.dcwMode === 'double' || gp.dcwMode === 'pix') && (
            <ParamSlider
              descriptor={GEN_PARAMS.dcwLowScaler}
              label={gp.dcwMode === 'double' ? undefined : 'Scaler'}
            />
          )}
          {(gp.dcwMode === 'high' || gp.dcwMode === 'double') && (
            <ParamSlider
              descriptor={GEN_PARAMS.dcwHighScaler}
              label={gp.dcwMode === 'double' ? undefined : 'Scaler'}
            />
          )}
        </div>
      )}
    </div>
  );
};
