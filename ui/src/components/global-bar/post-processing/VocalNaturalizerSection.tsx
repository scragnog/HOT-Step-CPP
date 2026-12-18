// VocalNaturalizerSection.tsx — the five-stage DSP humanisation pass.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { Mic2, RotateCcw } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { HintButton } from '@/components/shared/controls/HintButton';
import { Accordion } from '../AccordionSection';
import { NATURALIZER_KEYS } from './keys';

export const VocalNaturalizerSection: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(NATURALIZER_KEYS);
  return (
    <>
      {/* 2. Vocal Naturalizer */}
      <Accordion
        icon={<Mic2 size={14} />}
        label={t('pp.vocalNaturalizer')}
        info="Five-stage DSP humanisation that pulls back robotic and auto-tune artifacts. It processes the full mix through frequency-band-targeted filters that land mostly on vocal content."
        accentColor="pink"
        persistKey="hs-ppAccordion-naturalizer"
        toggle={{ checked: gp.vocalNaturalizerEnabled, onChange: gp.setVocalNaturalizerEnabled }}
        onReset={paramReset('vocalNaturalizerEnabled')}
      >
        <div className="space-y-2 mt-2">
          {gp.vocalNaturalizerEnabled && (
            <div className="flex items-start gap-2 px-2.5 py-2 rounded-lg bg-amber-500/10 border border-amber-500/20">
              <span className="text-amber-400 text-xs mt-px">⚠</span>
              <p className="text-[10px] text-amber-300/80 leading-relaxed">
                <strong>Experimental.</strong> This feature may subtly degrade audio quality and
                interfere with downstream VST/mastering processing. A/B test with it disabled to
                verify it&apos;s improving your output.
              </p>
            </div>
          )}
          {gp.vocalNaturalizerEnabled && (
            <div className="space-y-2 pt-1">
              <div className="flex justify-end">
                <HintButton
                  label={t('pp.resetVocal', 'Reset Vocal Naturalizer parameters to defaults')}
                  info={t(
                    'pp.resetVocalInfo',
                    'Restores amount, vibrato, formant, metallic reduction, quantization mask and transition smoothing to their defaults.',
                  )}
                  ariaLabel={t('pp.resetVocalShort', 'Reset')}
                  onClick={() => {
                    gp.setNaturalizeAmount(0.5);
                    gp.setNatVibratoRate(4.5);
                    gp.setNatVibratoDepth(1.0);
                    gp.setNatFormantStrength(1.0);
                    gp.setNatMetallicReduction(1.0);
                    gp.setNatQuantizationMask(0.0);
                    gp.setNatTransitionSmooth(1.0);
                  }}
                  className="flex items-center gap-1 text-[10px] text-zinc-500 hover:text-pink-400 transition-colors"
                >
                  <RotateCcw size={11} />
                  Reset
                </HintButton>
              </div>
              <EditableSlider
                label="Amount"
                value={gp.naturalizeAmount}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNaturalizeAmount}
                defaultValue={GLOBAL_PARAM_DEFAULTS.naturalizeAmount}
                formatDisplay={(v) =>
                  v === 0
                    ? 'Off'
                    : v <= 0.3
                      ? 'Subtle'
                      : v <= 0.6
                        ? 'Moderate'
                        : v <= 0.8
                          ? 'Strong'
                          : 'Maximum'
                }
                tooltip="Master intensity — scales all 5 naturalisation stages proportionally."
              />
              <EditableSlider
                label="Vibrato Rate"
                value={gp.natVibratoRate}
                min={3.0}
                max={7.0}
                step={0.1}
                onChange={gp.setNatVibratoRate}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natVibratoRate}
                formatDisplay={(v) => v.toFixed(1) + ' Hz'}
                tooltip="Vibrato speed for pitch variation. Natural human vibrato is ~4–6 Hz."
              />
              <EditableSlider
                label="Vibrato Depth"
                value={gp.natVibratoDepth}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNatVibratoDepth}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natVibratoDepth}
                formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                tooltip="Pitch variation intensity. Breaks rigid pitch quantization from auto-tune."
              />
              <EditableSlider
                label="Formant Humanize"
                value={gp.natFormantStrength}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNatFormantStrength}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natFormantStrength}
                formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                tooltip="Adds subtle variation to the 200–3000 Hz formant band to humanize locked timbre."
              />
              <EditableSlider
                label="Metallic Cut"
                value={gp.natMetallicReduction}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNatMetallicReduction}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natMetallicReduction}
                formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                tooltip="Reduces harsh digital artifacts in the 6–10 kHz range."
              />
              <EditableSlider
                label="Quantization Mask"
                value={gp.natQuantizationMask}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNatQuantizationMask}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natQuantizationMask}
                formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                tooltip="Shaped noise (1–4 kHz) to mask pitch 'stair-stepping' from quantization."
              />
              <EditableSlider
                label="Transition Smooth"
                value={gp.natTransitionSmooth}
                min={0}
                max={1.0}
                step={0.01}
                onChange={gp.setNatTransitionSmooth}
                defaultValue={GLOBAL_PARAM_DEFAULTS.natTransitionSmooth}
                formatDisplay={(v) => (v === 0 ? 'Off' : (v * 100).toFixed(0) + '%')}
                tooltip="Smooths abrupt pitch transitions into natural glides between notes."
              />
            </div>
          )}
        </div>
      </Accordion>
    </>
  );
};
