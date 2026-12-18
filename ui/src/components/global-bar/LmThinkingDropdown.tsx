// LmThinkingDropdown.tsx — LM / Thinking settings for the global param bar
//
// The on/off toggle is in the bar header (ToggleSwitch).
// This dropdown only shows the detailed LM parameters when LM is enabled.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Save } from 'lucide-react';
import { useGlobalParamsSlice, paramReset } from '@/stores/globalParamsStore';
import { Slider } from '@/components/shared/controls/Slider';
import { ParamSlider } from './params/ParamSlider';
import { LM_PARAMS } from './params/lmDescriptors';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { HintButton } from '@/components/shared/controls/HintButton';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { SeedManagerDrawer } from './SeedManagerDrawer';
import { GLOBAL_PARAM_DEFAULTS } from '@/stores/globalParamsStore';
import type { LmRepMode } from '@/types';
import { formatDecimal } from '@/utils/format/format';

/** One line each on what the mode costs you, since the audible trade-off is
 *  the whole point of the choice. */
const REP_MODE_HELP: Record<LmRepMode, string> = {
  presence:
    'Penalises every distinct code in the window once, however often it recurred. Cannot tell a stuck loop from ordinary musical restatement, so strengths that break loops also flatten structure.',
  frequency:
    'Penalty rises with how often each code recurred (capped at 8). Same as Presence for one-off codes, so a loop is hit far harder than the section around it — try a much lower penalty here.',
  dry:
    'Penalises only codes that would extend a verbatim recent cycle, growing exponentially with match length. Leaves non-verbatim restatement alone. Raise Min Match if sustained textures get chewed up.',
};

const inputClasses ="w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors";

/** Seed input with local string buffer — prevents parseInt("-") snap-back */
const SeedInput: React.FC<{ value: number; onChange: (v: number) => void; className: string }> = ({ value, onChange, className }) => {
  const [local, setLocal] = useState(String(value));
  // Adjust the buffer when the committed value changes elsewhere (reset, seed
  // manager): render-time sync, no effect and no cascading commit.
  const [syncedValue, setSyncedValue] = useState(value);
  if (value !== syncedValue) {
    setSyncedValue(value);
    setLocal(String(value));
  }
  const commit = () => { onChange(parseInt(local) || 42); };
  return (
    <input type="number" className={className} value={local}
      onChange={e => setLocal(e.target.value)}
      onBlur={commit}
      onKeyDown={e => { if (e.key === 'Enter') commit(); }}
    />
  );
};

// The numeric rows read their value and setter through `LM_PARAMS` and
// `ParamSlider`, so only the non-numeric knobs (toggles, the rep-mode select,
// the seed buffer) and the two values a row's *label* interpolates stay in this
// slice. A def-change no longer re-renders the panel and vice versa.
const LM_KEYS = [
  'skipLm', 'useCotCaption', 'lmCfgLogprob', 'lmRepMode', 'lmRepPenalty',
  'lmRepWindow', 'lmDryMinLen', 'lmNegativePrompt', 'lmCodesMode', 'lmCodesSteps',
  'lmSeed', 'lmSeedFollowsDit', 'inferenceSteps',
  'setUseCotCaption', 'setLmCfgLogprob', 'setLmRepMode', 'setLmNegativePrompt', 'setLmCodesMode',
  'setLmCodesSteps', 'setLmSeed', 'setLmSeedFollowsDit',
] as const;

const LM_BADGE_KEYS = [
  'skipLm', 'useCotCaption', 'lmTemperature', 'lmCfgScale', 'lmCodesStrength',
  'lmCodesMode', 'lmCodesSteps', 'inferenceSteps', 'lmSeedFollowsDit',
] as const;

export const LmThinkingDropdown: React.FC = () => {
  const gp = useGlobalParamsSlice(LM_KEYS);
  const { t } = useTranslation();
  const [seedDrawerOpen, setSeedDrawerOpen] = useState(false);

  if (gp.skipLm) {
    return (
      <div className="text-xs text-zinc-500 italic text-center py-2">
        {t('lm.disabled')}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {/* CoT Caption */}
      <div className="flex items-center justify-between">
        <ParamLabel
          label={t('lm.cotCaption')}
          className="text-sm text-zinc-600 dark:text-zinc-400"
          info={t('lm.cotCaptionInfo', 'Rewrites your caption into a fuller style description before generation. Off: your caption is sent to the LM exactly as typed.')}
          onReset={paramReset('useCotCaption')}
        />
        <Toggle checked={gp.useCotCaption} onChange={gp.setUseCotCaption} accent="pink" size="sm" />
      </div>

      <ParamSlider descriptor={LM_PARAMS.lmTemperature} />

      <ParamSlider descriptor={LM_PARAMS.lmCfgScale} />

      <ParamSlider descriptor={LM_PARAMS.lmTopK} />

      <ParamSlider descriptor={LM_PARAMS.lmTopP} />

      <ParamSlider descriptor={LM_PARAMS.lmMinP} />

      <ParamSlider descriptor={LM_PARAMS.lmCfgMinP} />

      <ParamSlider descriptor={LM_PARAMS.lmCfgRescale} />

      <div className="flex items-center justify-between">
        <ParamLabel
          label="CFG in Log-Probabilities"
          className="text-sm text-zinc-600 dark:text-zinc-400"
          info="Blends the conditioned and unconditioned passes after normalising each to log-probabilities instead of on raw logits. Off is the standard blend."
          onReset={paramReset('lmCfgLogprob')}
        />
        <Toggle checked={gp.lmCfgLogprob} onChange={gp.setLmCfgLogprob} accent="pink" size="sm" />
      </div>

      {/* Anti-loop: windowed repetition penalty on audio-code sampling.
          1.0 = off. Breaks the stuck-loop failure mode (planner adapters
          sharpen the code distribution into repetition attractors). */}
      <ParamSlider descriptor={LM_PARAMS.lmRepPenalty} />
      {gp.lmRepPenalty > 1.0 && (
        <>
          <div>
            <ParamLabel
              label="Rep. Mode"
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              rootClassName="block mb-1.5"
              info="Which recently-used codes the repetition penalty counts against, and how it scores them. Shown only while Repetition Penalty is above 1.0; each mode's trade-off is explained below once picked."
              onReset={paramReset('lmRepMode')}
            />
            <StyledSelect
              accent="pink"
              className={inputClasses}
              value={gp.lmRepMode}
              onChange={(v) => gp.setLmRepMode(v as LmRepMode)}
              options={[
                { value: 'presence', label: 'Presence (legacy)', hint: 'Flat penalty per distinct repeated code' },
                { value: 'frequency', label: 'Frequency (count-scaled)', hint: 'Penalty rises with how often a code recurred' },
                { value: 'dry', label: 'DRY (verbatim-loop breaker)', hint: 'Penalises only verbatim repeats, growing with match length' },
              ]}
            />
            <p className="mt-1.5 text-[11px] leading-snug text-zinc-500">{REP_MODE_HELP[gp.lmRepMode as LmRepMode] ?? REP_MODE_HELP.presence}</p>
          </div>

          <ParamSlider
            descriptor={LM_PARAMS.lmRepWindow}
            label={`Rep. Window (codes) — ${formatDecimal((gp.lmRepWindow / 5), 1)}s`}
          />

          {gp.lmRepMode === 'dry' && (
            <>
              <ParamSlider descriptor={LM_PARAMS.lmDryBase} />
              <ParamSlider
                descriptor={LM_PARAMS.lmDryMinLen}
                label={`DRY Min Match — ${formatDecimal((gp.lmDryMinLen / 5), 1)}s`}
              />
            </>
          )}
        </>
      )}

      <div>
        <ParamLabel
          label={t('lm.negativePrompt')}
          className="block text-xs font-medium text-zinc-500 uppercase tracking-wider mb-1.5"
          info="Text describing what the LM should steer audio-code generation away from. Leave it as the default to apply no negative conditioning; replace it to push generation away from specific qualities."
          onReset={paramReset('lmNegativePrompt')}
        />
        <input className={inputClasses} value={gp.lmNegativePrompt}
          onChange={e => gp.setLmNegativePrompt(e.target.value)}
          placeholder="NO USER INPUT" />
      </div>

      {/* LM codes window: how far into the DiT schedule the codes condition
          generation. Ratio = fraction of the step budget; Step Count = an
          absolute number of steps that stays fixed when the budget changes.
          Both are sent as audio_cover_strength (steps convert at build). */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <ParamLabel
            label="LM Codes"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
            info="How far into the DiT schedule the LM's audio codes condition generation. Strength mode sets it as a fraction of the step budget; Step Count sets an absolute number of steps that stays fixed when you change Inference Steps."
          />
          <div className="flex items-center gap-1.5">
            <ParamLabel
              label="Step Count"
              className="text-xs text-zinc-500"
              info="On: pick an absolute number of conditioning steps (Codes Steps), unaffected by the Inference Steps setting. Off: set a fraction of the step budget instead (Strength)."
              onReset={paramReset('lmCodesMode')}
            />
            <Toggle checked={gp.lmCodesMode === 'steps'}
              onChange={v => gp.setLmCodesMode(v ? 'steps' : 'ratio')} accent="sky" size="sm" />
          </div>
        </div>
        {gp.lmCodesMode === 'steps' ? (
          // Not a descriptor: its maximum is the live `inferenceSteps`, not a
          // constant, so the bounds cannot live in the table.
          <Slider label={`Codes Steps — first ${Math.min(gp.lmCodesSteps, gp.inferenceSteps)} of ${gp.inferenceSteps}`}
            value={gp.lmCodesSteps} onChange={gp.setLmCodesSteps}
            min={0} max={gp.inferenceSteps} step={1} showInput
            defaultValue={GLOBAL_PARAM_DEFAULTS.lmCodesSteps}
            infoMeta="default 6 steps"
            info="Codes condition exactly this many steps, regardless of the Steps setting. Raising it lets the LM's audio codes steer more of the DiT schedule; at the maximum they apply to every step." />
        ) : (
          <ParamSlider descriptor={LM_PARAMS.lmCodesStrength} />
        )}
      </div>

      {/* LM Seed — independent from the Generation (DiT) seed by default,
          unless "Use DiT Seed" is on, which ties lm_seed to the DiT seed
          (the original engine behavior: locked seed -> both deterministic,
          random -> both random). */}
      <div className="relative">
        <div className="flex items-center justify-between mb-1.5">
          <div className="flex items-center gap-1.5">
            <ParamLabel
              label="LM Seed"
              className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
              info="The random seed for caption rewriting, lyric handling and audio-code sampling. A fixed value with Use DiT Seed off reproduces the same LM output across runs; leave Use DiT Seed on to tie it to the Generation seed instead."
              onReset={!gp.lmSeedFollowsDit && gp.lmSeed !== GLOBAL_PARAM_DEFAULTS.lmSeed ? () => gp.setLmSeed(GLOBAL_PARAM_DEFAULTS.lmSeed) : undefined}
            />
            <HintButton onClick={() => setSeedDrawerOpen(true)}
              label={t('seed.manager', 'Seed Manager')}
              info={t('seed.managerLmInfo', 'Save the current LM seed or load a saved one. Saved seeds are shared by every generator.')}
              ariaLabel={t('seed.manager', 'Seed Manager')}
              className="text-zinc-500 hover:text-amber-400 transition-colors">
              <Save size={12} />
            </HintButton>
          </div>
          <div className="flex items-center gap-1.5">
            <ParamLabel label="Use DiT Seed" className="text-xs text-zinc-500"
              info={gp.lmSeedFollowsDit
                ? 'Tied to the Generation seed — a locked seed makes both deterministic, a random one makes both random.'
                : 'Drives caption, lyric and audio-code sampling independently of the Generation seed.'}
              onReset={paramReset('lmSeedFollowsDit')} />
            <Toggle checked={gp.lmSeedFollowsDit} onChange={gp.setLmSeedFollowsDit} accent="sky" size="sm" />
          </div>
        </div>
        {!gp.lmSeedFollowsDit && (
          <SeedInput value={gp.lmSeed} onChange={gp.setLmSeed} className={inputClasses} />
        )}
        <SeedManagerDrawer
          isOpen={seedDrawerOpen}
          onClose={() => setSeedDrawerOpen(false)}
          currentSeed={gp.lmSeed}
          onLoad={(seed) => { gp.setLmSeed(seed); gp.setLmSeedFollowsDit(false); setSeedDrawerOpen(false); }}
          onLoadRandom={(seed) => { gp.setLmSeed(seed); gp.setLmSeedFollowsDit(false); }}
        />
      </div>
    </div>
  );
};

/** Summary badge for the LM / Thinking section */
export const LmThinkingBadge: React.FC = () => {
  const { skipLm, useCotCaption, lmTemperature, lmCfgScale, lmCodesStrength, lmCodesMode, lmCodesSteps, inferenceSteps, lmSeedFollowsDit } = useGlobalParamsSlice(LM_BADGE_KEYS);

  if (skipLm) return null;

  const seedLabel = lmSeedFollowsDit ? 'DiT' : 'Fix';
  const csLabel = lmCodesMode === 'steps'
    ? (lmCodesSteps < inferenceSteps ? ` · CS ${lmCodesSteps}st` : '')
    : (lmCodesStrength < 1.0 ? ` · CS ${formatDecimal(lmCodesStrength, 2)}` : '');

  return (
    <span className="text-[10px] text-zinc-500 font-mono truncate">
      {useCotCaption ? 'CoT · ' : ''}T{formatDecimal(lmTemperature, 2)} · CFG {formatDecimal(lmCfgScale, 1)}{csLabel} · Seed {seedLabel}
    </span>
  );
};
