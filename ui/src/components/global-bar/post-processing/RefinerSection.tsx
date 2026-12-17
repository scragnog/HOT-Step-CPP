// RefinerSection.tsx — optional deterministic cleanup of the whole render
// through the MiniMax-Music3 latent refiner. Works on any backend; the pack
// must be completely installed before the stage can be enabled.
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Sparkles } from 'lucide-react';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { formatPercent } from '@/utils/format/format';
import { Accordion } from '../AccordionSection';
import { useMm3RefinerAvailability } from './useMm3RefinerAvailability';

const REFINER_KEYS = [
  'mm3RefinerEnabled',
  'setMm3RefinerEnabled',
  'mm3RefinerSteps',
  'setMm3RefinerSteps',
  'mm3RefinerWindowSeconds',
  'setMm3RefinerWindowSeconds',
  'mm3RefinerOverlapSeconds',
  'setMm3RefinerOverlapSeconds',
  'mm3RefinerMix',
  'setMm3RefinerMix',
] as const;

export const RefinerSection: React.FC = () => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(REFINER_KEYS);
  const { modelRegistry, refinerPack, refinerAvailable } = useMm3RefinerAvailability();
  const [refinerWindowDraft, setRefinerWindowDraft] = useState<string | null>(null);
  return (
    <>
      <Accordion
        icon={<Sparkles size={14} />}
        label={t('pp.mm3Refiner', 'MM3 Latent Refiner')}
        info={t(
          'pp.mm3RefinerInfo',
          'Optional deterministic cleanup of the whole render before vocal separation, StableStep and mastering. Works on any backend; quality outside MiniMax-Music3 is untested. Requires the complete refiner model pack.',
        )}
        accentColor="sky"
        persistKey="hs-ppAccordion-mm3Refiner"
        toggle={
          refinerAvailable || gp.mm3RefinerEnabled
            ? {
                checked: gp.mm3RefinerEnabled,
                onChange: (v) => {
                  if (refinerAvailable || !v) gp.setMm3RefinerEnabled(v);
                },
              }
            : undefined
        }
        onReset={paramReset('mm3RefinerEnabled')}
        badge={
          !refinerAvailable ? (
            <span className="text-[10px] text-zinc-500">
              {t('pp.mm3RefinerMissingBadge', 'models not installed')}
            </span>
          ) : undefined
        }
      >
        <div className="space-y-2 mt-2">
          {modelRegistry.isError && (
            <QueryError
              error={modelRegistry.error}
              onRetry={() => void modelRegistry.refetch()}
              compact
            />
          )}
          {!refinerAvailable && !modelRegistry.isError && (
            <p className="text-xs text-zinc-500">
              {t('pp.mm3RefinerMissing', 'Refiner models not installed.')}
              {refinerPack && (
                <>
                  {' '}
                  {t(
                    'pp.mm3RefinerInstall',
                    'Install the complete MiniMax-Music3 Latent Refiner pack in Model Manager.',
                  )}
                </>
              )}
            </p>
          )}
          {refinerAvailable && gp.mm3RefinerEnabled && (
            <>
              <EditableSlider
                label={t('pp.mm3RefinerSteps', 'Steps')}
                tooltip={t(
                  'pp.mm3RefinerStepsInfo',
                  'Number of deterministic refinement steps. More steps take longer; the same input and settings reproduce the same result. No seed is used.',
                )}
                value={gp.mm3RefinerSteps}
                min={1}
                max={64}
                step={1}
                onChange={gp.setMm3RefinerSteps}
                defaultValue={GLOBAL_PARAM_DEFAULTS.mm3RefinerSteps}
              />
              <label className="flex flex-col gap-1">
                <ParamLabel
                  label={t('pp.mm3RefinerWindow', 'Window seconds')}
                  info={t(
                    'pp.mm3RefinerWindowInfo',
                    'Audio duration processed per window. Default 30 seconds. Set 0 for direct mode, which processes the whole clip as one dense sequence.',
                  )}
                  onReset={paramReset('mm3RefinerWindowSeconds')}
                />
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={refinerWindowDraft ?? gp.mm3RefinerWindowSeconds}
                  onChange={(e) => setRefinerWindowDraft(e.target.value)}
                  onBlur={(e) => {
                    if (e.target.value !== '')
                      gp.setMm3RefinerWindowSeconds(e.target.valueAsNumber);
                    setRefinerWindowDraft(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      e.currentTarget.blur();
                    }
                  }}
                  className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-zinc-100 dark:bg-zinc-800 px-2 py-1 text-sm"
                />
              </label>
              {gp.mm3RefinerWindowSeconds === 0 && (
                <p role="alert" className="text-xs text-amber-600 dark:text-amber-400">
                  {t(
                    'pp.mm3RefinerDirectWarning',
                    'Direct mode uses memory that grows quadratically with clip length. Long clips can exceed the engine memory limit; use 30-second windows for lower memory use.',
                  )}
                </p>
              )}
              <label className="flex flex-col gap-1">
                <ParamLabel
                  label={t('pp.mm3RefinerOverlap', 'Overlap seconds')}
                  info={t(
                    'pp.mm3RefinerOverlapInfo',
                    'Crossfade between adjacent windows. Default 2 seconds. Must be shorter than the window; reducing the window also reduces overlap when needed. Ignored in direct mode.',
                  )}
                  onReset={paramReset('mm3RefinerOverlapSeconds')}
                />
                <input
                  type="number"
                  min={0}
                  step={0.1}
                  value={gp.mm3RefinerOverlapSeconds}
                  disabled={gp.mm3RefinerWindowSeconds === 0}
                  max={
                    gp.mm3RefinerWindowSeconds > 0
                      ? Math.max(0, gp.mm3RefinerWindowSeconds - 0.1)
                      : undefined
                  }
                  onChange={(e) => {
                    if (e.target.value !== '')
                      gp.setMm3RefinerOverlapSeconds(e.target.valueAsNumber);
                  }}
                  className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-zinc-100 dark:bg-zinc-800 px-2 py-1 text-sm disabled:opacity-50"
                />
              </label>
              <EditableSlider
                label={t('pp.mm3RefinerMix', 'Refined mix')}
                tooltip={t(
                  'pp.mm3RefinerMixInfo',
                  'Blend the decoded refiner output with the original audio. 0% bypasses the stage without loading models; 100% uses the full refined output.',
                )}
                value={gp.mm3RefinerMix}
                min={0}
                max={1}
                step={0.01}
                onChange={gp.setMm3RefinerMix}
                defaultValue={GLOBAL_PARAM_DEFAULTS.mm3RefinerMix}
                formatDisplay={formatPercent}
              />
            </>
          )}
        </div>
      </Accordion>
    </>
  );
};
