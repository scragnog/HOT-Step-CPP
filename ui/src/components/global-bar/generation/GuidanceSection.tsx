// GuidanceSection.tsx — the guidance mode, its interval, the retake knobs and
// the APG parameters.
//
// APG is always shown for its mode (it is the native C++ path); every other mode
// renders the knobs its Lua plugin declares, through PluginControls. Split out of
// GenerationDropdown (items 6 and 72).
import React from 'react';
import { useTranslation } from 'react-i18next';
import { RotateCcw } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { usePluginRegistry } from '@/hooks/usePluginRegistry';
import { paramReset, useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { GEN_PARAMS } from '../params/descriptors';
import { ParamSlider } from '../params/ParamSlider';
import { PluginControls } from '../PluginControls';
import { selectClasses } from '../fieldStyles';

const GUIDANCE_KEYS = [
  'guidanceMode',
  'setGuidanceMode',
  'retakeSeed',
  'setRetakeSeed',
  'apgMomentum',
  'setApgMomentum',
  'apgNormThreshold',
  'setApgNormThreshold',
  'pluginParams',
  'setPluginParam',
  'resetPluginParams',
] as const;

export const GuidanceSection: React.FC = () => {
  const gp = useGlobalParamsSlice(GUIDANCE_KEYS);
  const { t } = useTranslation();
  const { registry, findGuidance } = usePluginRegistry();

  // Hoisted because a plugin's own description is the picker label's hover card.
  const guideMeta = findGuidance(gp.guidanceMode);

  return (
    <>
      {/* Guidance Mode */}
      <div>
        <ParamLabel
          label={t('gen.guidance')}
          info={guideMeta?.description}
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          rootClassName="flex mb-1.5"
          onReset={paramReset('guidanceMode')}
        />
        <StyledSelect
          accent="sky"
          className={selectClasses}
          value={gp.guidanceMode}
          onChange={gp.setGuidanceMode}
          options={
            registry.guidance.length > 0
              ? registry.guidance.map((g) => ({ value: g.name, label: g.display }))
              : [
                  { value: 'apg', label: 'APG (Default)' },
                  { value: 'adg', label: 'ADG' },
                  { value: 'cfg_pp', label: 'CFG++' },
                  { value: 'dynamic_cfg', label: 'Dynamic CFG' },
                  { value: 'rescaled_cfg', label: 'Rescaled CFG' },
                ]
          }
        />
      </div>

      <div className="space-y-3">
        <ParamSlider descriptor={GEN_PARAMS.cfgIntervalStart} />
        <ParamSlider descriptor={GEN_PARAMS.cfgIntervalEnd} />
        <ParamSlider descriptor={GEN_PARAMS.retakeVariance} />
        <label className="flex flex-col gap-1">
          <ParamLabel
            label="Retake seed"
            meta="default -1 · -1 = random"
            info="Seed for the second noise draw. A fixed value makes retakes reproducible. Minus one chooses a fresh seed, which is saved with the generation. Ignored when retake variance is zero."
          />
          <input
            type="number"
            min={-1}
            max={4294967295}
            step={1}
            value={gp.retakeSeed}
            className={selectClasses}
            onChange={(e) => gp.setRetakeSeed(Number(e.target.value))}
          />
        </label>
      </div>

      {/* ── APG Sub-Controls (native C++ path — always show for APG) ── */}
      {gp.guidanceMode === 'apg' && (
        <div className="rounded-xl border border-blue-500/20 bg-blue-500/5 p-3 space-y-3 transition-all">
          <div className="flex items-center justify-between">
            <ParamLabel
              label="APG Parameters"
              underline={false}
              className="text-[10px] font-semibold text-blue-400 uppercase tracking-wider"
              info="Momentum smooths guidance across steps. Norm threshold clips gradient magnitude per channel."
            />
            <button
              type="button"
              onClick={() => {
                gp.setApgMomentum(0.75);
                gp.setApgNormThreshold(2.5);
              }}
              className="flex items-center gap-1 text-[10px] text-blue-400 hover:text-blue-300 transition-colors"
            >
              <RotateCcw size={10} /> Reset
            </button>
          </div>
          <ParamSlider descriptor={GEN_PARAMS.apgMomentum} />
          <ParamSlider descriptor={GEN_PARAMS.apgNormThreshold} />
        </div>
      )}

      {/* ── Dynamic Guidance Controls (non-APG) ── */}
      {gp.guidanceMode !== 'apg' &&
        (() => {
          const guide = findGuidance(gp.guidanceMode);
          if (!guide || guide.params.length === 0) return null;
          return (
            <PluginControls
              pluginName={guide.name}
              displayName={guide.display}
              accent={guide.accent}
              params={guide.params}
              values={gp.pluginParams}
              onChange={gp.setPluginParam}
              onReset={() => gp.resetPluginParams(guide.name)}
            />
          );
        })()}
    </>
  );
};
