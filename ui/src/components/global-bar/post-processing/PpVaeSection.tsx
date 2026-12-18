// PpVaeSection.tsx — the neural re-encode pass, shown only when the PP-VAE
// model is installed and the backend uses ACE's own VAE.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { useQuery } from '@tanstack/react-query';
import { AudioWaveform } from 'lucide-react';
import { ppVaeOptions } from '@/queries/global-models/options';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { Accordion } from '../AccordionSection';
import { PP_VAE_KEYS } from './keys';

export const PpVaeSection: React.FC<{ aceCoupledOk: boolean }> = ({ aceCoupledOk }) => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(PP_VAE_KEYS);
  const ppVae = useQuery(ppVaeOptions());
  const ppVaeAvailable = !!ppVae.data?.available;
  return (
    <>
      {/* 1. PP-VAE Re-encode (only visible when PP-VAE model is available) */}
      {ppVae.isError && aceCoupledOk && (
        <QueryError error={ppVae.error} onRetry={() => void ppVae.refetch()} compact />
      )}
      {ppVaeAvailable && aceCoupledOk && (
        <Accordion
          icon={<AudioWaveform size={14} />}
          label={t('pp.ppVaeReencode')}
          info="Neural VAE re-encode pass. Runs the decoded audio through a higher-fidelity autoencoder to clean up spectral artifacts, fizz and high-frequency noise left by the primary VAE. Adds roughly 1-2s."
          accentColor="emerald"
          persistKey="hs-ppAccordion-ppvae"
          toggle={{ checked: gp.ppVaeReencode, onChange: gp.setPpVaeReencode }}
          onReset={paramReset('ppVaeReencode')}
        >
          <div className="space-y-2 mt-2">
            {gp.ppVaeReencode && (
              <div className="space-y-2 pt-1">
                <EditableSlider
                  label="Original Blend"
                  value={gp.ppVaeBlend}
                  min={0}
                  max={1.0}
                  step={0.01}
                  onChange={gp.setPpVaeBlend}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.ppVaeBlend}
                  formatDisplay={(v) =>
                    v === 0
                      ? 'Full PP-VAE'
                      : v >= 1
                        ? 'Original'
                        : (v * 100).toFixed(0) + '% original'
                  }
                  tooltip="Blend original audio back into the PP-VAE output. 0% = fully processed, 100% = fully original."
                />
              </div>
            )}
          </div>
        </Accordion>
      )}
    </>
  );
};
