// SpectralLifterSection.tsx — the native C++ shimmer/noise cleanup stage.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { RotateCcw, Zap } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { HintButton } from '@/components/shared/controls/HintButton';
import { Accordion } from '../AccordionSection';
import { SPECTRAL_LIFTER_KEYS } from './keys';

export const SpectralLifterSection: React.FC<{ aceCoupledOk: boolean }> = ({ aceCoupledOk }) => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(SPECTRAL_LIFTER_KEYS);
  return (
    <>
      {/* 1. Spectral Lifter — ACE-VAE coupled, hidden on other backends */}
      {aceCoupledOk && (
        <Accordion
          icon={<Zap size={14} />}
          label={t('pp.spectralLifter')}
          info="Removes AI shimmer artifacts, reduces spectral noise and extends high-frequency content. Native C++ — runs in the engine's post-VAE pipeline."
          accentColor="cyan"
          persistKey="hs-ppAccordion-sl"
          toggle={{ checked: gp.spectralLifterEnabled, onChange: gp.setSpectralLifterEnabled }}
          onReset={paramReset('spectralLifterEnabled')}
        >
          <div className="space-y-3 mt-2">
            {gp.spectralLifterEnabled && (
              <div className="space-y-2 pt-1">
                <div className="flex justify-end">
                  <HintButton
                    label={t('pp.resetSpectral', 'Reset Spectral Lifter parameters to defaults')}
                    info={t(
                      'pp.resetSpectralInfo',
                      'Restores denoise strength, noise floor, HF mix, transient boost and shimmer reduction to their defaults.',
                    )}
                    ariaLabel={t('pp.resetSpectralShort', 'Reset')}
                    onClick={() => {
                      gp.setSlDenoiseStrength(0.3);
                      gp.setSlNoiseFloor(0.1);
                      gp.setSlHfMix(0.0);
                      gp.setSlTransientBoost(0.0);
                      gp.setSlShimmerReduction(6.0);
                    }}
                    className="flex items-center gap-1 text-[10px] text-zinc-500 hover:text-cyan-400 transition-colors"
                  >
                    <RotateCcw size={11} />
                    Reset
                  </HintButton>
                </div>
                <EditableSlider
                  label="Denoise Strength"
                  value={gp.slDenoiseStrength}
                  min={0}
                  max={1.0}
                  step={0.01}
                  onChange={gp.setSlDenoiseStrength}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.slDenoiseStrength}
                  formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                  tooltip="Spectral gate aggressiveness. Higher = more noise removal. 0 = skip denoising entirely."
                />
                <EditableSlider
                  label="Noise Floor"
                  value={gp.slNoiseFloor}
                  min={0.01}
                  max={0.5}
                  step={0.01}
                  onChange={gp.setSlNoiseFloor}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.slNoiseFloor}
                  formatDisplay={(v) => (v * 100).toFixed(0) + '%'}
                  tooltip="Minimum signal that passes through the gate. Higher = gentler, less musical noise artifacts."
                />
                <EditableSlider
                  label="HF Extension"
                  value={gp.slHfMix}
                  min={0}
                  max={0.5}
                  step={0.01}
                  onChange={gp.setSlHfMix}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.slHfMix}
                  formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                  tooltip="Blend amount for synthesized high-frequency content above 16kHz via spectral mirroring."
                />
                <EditableSlider
                  label="Transient Boost"
                  value={gp.slTransientBoost}
                  min={0}
                  max={1.0}
                  step={0.01}
                  onChange={gp.setSlTransientBoost}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.slTransientBoost}
                  formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                  tooltip="Percussive enhancement via harmonic-percussive separation. Adds punch to drums and transients."
                />
                <EditableSlider
                  label="Shimmer Reduction"
                  value={gp.slShimmerReduction}
                  min={0}
                  max={12}
                  step={0.5}
                  onChange={gp.setSlShimmerReduction}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.slShimmerReduction}
                  formatDisplay={(v) => (v === 0 ? 'Off' : v.toFixed(1) + ' dB')}
                  tooltip="dB reduction applied to the 10–14kHz shimmer band. Higher = more aggressive shimmer suppression."
                />
              </div>
            )}
          </div>
        </Accordion>
      )}
    </>
  );
};
