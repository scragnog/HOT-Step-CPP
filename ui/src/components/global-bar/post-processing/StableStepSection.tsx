// StableStepSection.tsx — the SA3 refine stage: model probes, adapter table,
// blend geometry and sampler routing. Model-agnostic: SA3 has its own rate.
import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { ChevronDown, Sparkles } from 'lucide-react';
import { stableStepAdaptersOptions, stableStepOptions } from '@/queries/global-models/options';
import {
  useGlobalParamsSlice,
  paramReset,
  GLOBAL_PARAM_DEFAULTS,
} from '@/stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { formatDecimal } from '@/utils/format/format';
import { Accordion } from '../AccordionSection';
import { Sa3AdapterRows } from '../Sa3AdapterRows';
import { Sa3SamplerControls } from '../Sa3SamplerControls';
import { STABLE_STEP_KEYS } from './keys';

export const StableStepSection: React.FC<{ stableStepOk: boolean }> = ({ stableStepOk }) => {
  const { t } = useTranslation();
  const gp = useGlobalParamsSlice(STABLE_STEP_KEYS);
  const stableStep = useQuery(stableStepOptions());
  const stableStepAvailable = !!stableStep.data?.available;
  const stableStepBackends = { gguf: !!stableStep.data?.backends?.gguf };
  const stableStepParts = {
    tokenizer: stableStep.data?.tokenizer ?? true,
    ggufWeights: stableStep.data?.ggufWeights ?? true,
  };
  const sa3Adapters = useQuery(stableStepAdaptersOptions());
  const stableStepAdapterList = sa3Adapters.data?.adapters ?? [];
  const [ssAdaptersOpen, setSsAdaptersOpen] = usePersistedState('hs-ssAdaptersOpen', false);
  const ssActiveAdapterCount = (gp.stableStepAdapters ?? []).filter(
    (a) => a.enabled && a.scale !== 0 && stableStepAdapterList.some((l) => l.name === a.name),
  ).length;
  return (
    <>
      {/* 1.5. StableStep — SA3 refine. Model-agnostic: SA3 is natively
          44.1 kHz and its whole-mix path passes the input rate straight
          through, so it is not tied to ACE's 48 kHz output. */}
      {stableStepOk && (
        <Accordion
          icon={<Sparkles size={14} />}
          label="StableStep"
          info="Re-renders the instrumental through Stable Audio 3 to replace VAE fizz with real detail; vocals are split out, cleaned with PP-VAE, and remixed. Powered by Stability AI."
          accentColor="sky"
          persistKey="hs-ppAccordion-stablestep"
          toggle={
            stableStepAvailable
              ? { checked: gp.stableStepOn, onChange: gp.setStableStepOn }
              : undefined
          }
          onReset={
            stableStepAvailable && gp.stableStepOn !== GLOBAL_PARAM_DEFAULTS.stableStepOn
              ? () => gp.setStableStepOn(GLOBAL_PARAM_DEFAULTS.stableStepOn)
              : undefined
          }
          badge={
            !stableStepAvailable ? (
              <span className="text-[10px] text-zinc-500 font-mono">{t('globalBar.notInstalled', 'not installed')}</span>
            ) : undefined
          }
        >
          <div className="space-y-2 mt-2">
            {stableStep.isError && (
              <QueryError
                error={stableStep.error}
                onRetry={() => void stableStep.refetch()}
                compact
              />
            )}
            {!stableStepAvailable && !stableStep.isError && (
              <div className="flex items-start gap-2 px-2.5 py-2 rounded-lg bg-sky-500/10 border border-sky-500/20">
                <span className="text-sky-400 text-xs mt-px">ⓘ</span>
                <p className="text-[10px] text-sky-300/80 leading-relaxed">
                  {stableStepParts.ggufWeights && !stableStepParts.tokenizer
                    ? 'The StableStep weights are installed but the T5Gemma tokenizer is missing. ' +
                      'Download tokenizer.json, tokenizer_config.json and ' +
                      'special_tokens_map.json in the Model Manager (StableStep tab, ~34 MB) to ' +
                      're-enable this feature.'
                    : 'StableStep models are not installed — download the GGML weights (~5.8 GB) in the ' +
                      'Model Manager (StableStep tab) to ' +
                      'enable this feature.'}
                </p>
              </div>
            )}
            {stableStepAvailable && gp.stableStepOn && (
              <div className="space-y-2 pt-1">
                <EditableSlider
                  label="Refine strength"
                  value={gp.stableStepStrength}
                  min={0.1}
                  max={0.6}
                  step={0.05}
                  onChange={gp.setStableStepStrength}
                  defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepStrength}
                  formatDisplay={(v) => (v * 100).toFixed(0) + '%'}
                  tooltip="How much of the instrumental is re-rendered. Higher values re-interpret the instrumentation more; lower values stay closer to the original. 30% is a good balance between cleanup and faithfulness."
                />
                {/* Backend selector: Auto / GGML */}
                <div>
                  <ParamLabel
                    label="Backend"
                    rootClassName="flex mb-1"
                    className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                    info={
                      gp.stableStepBackend === 'gguf'
                        ? 'GGML backend — runs on CUDA, Vulkan or CPU. Fastest option on NVIDIA in current testing.'
                        : 'Auto uses the GGML backend.'
                    }
                    onReset={paramReset('stableStepBackend')}
                  />
                  <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10 bg-zinc-100 dark:bg-zinc-800">
                    {[
                      { value: 'auto' as const, label: 'Auto', installed: true },
                      { value: 'gguf' as const, label: 'GGML', installed: stableStepBackends.gguf },
                    ].map((opt, idx) => {
                      const selected = gp.stableStepBackend === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          disabled={!opt.installed}
                          onClick={() => gp.setStableStepBackend(opt.value)}
                          data-tooltip={
                            !opt.installed
                              ? `${opt.label} models not installed — download in Model Manager (StableStep tab)`
                              : opt.value === 'auto'
                                ? 'Use the GGML backend'
                                : 'GGML backend — CUDA, Vulkan or CPU'
                          }
                          className={`flex-1 px-2 py-1.5 text-xs transition-colors ${idx > 0 ? 'border-l border-zinc-300 dark:border-white/10' : ''} ${
                            selected
                              ? 'bg-sky-500/20 text-sky-600 dark:text-sky-300 font-medium'
                              : opt.installed
                                ? 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 cursor-pointer'
                                : 'text-zinc-400 dark:text-zinc-600 cursor-not-allowed'
                          }`}
                        >
                          {opt.label}
                          {!opt.installed && (
                            <span className="block text-[9px] font-normal text-zinc-400 dark:text-zinc-600">
                              {t('globalBar.notInstalled', 'not installed')}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* StableStep adapters: per-adapter enable + strength (collapsed by default) */}
                <div>
                  <button
                    type="button"
                    onClick={() => setSsAdaptersOpen((o) => !o)}
                    className="w-full flex items-center gap-1.5 text-xs font-medium text-zinc-500 uppercase tracking-wider mb-1"
                  >
                    <ChevronDown
                      size={12}
                      className={`transition-transform ${ssAdaptersOpen ? 'rotate-180' : ''}`}
                    />
                    <span>
                      Adapters{ssActiveAdapterCount > 0 ? ` (${ssActiveAdapterCount} active)` : ''}
                    </span>
                  </button>
                  {ssAdaptersOpen && (
                    <>
                      {sa3Adapters.isError ? (
                        <QueryError
                          error={sa3Adapters.error}
                          onRetry={() => void sa3Adapters.refetch()}
                          compact
                        />
                      ) : stableStepAdapterList.length === 0 ? (
                        <p className="text-[10px] text-zinc-500 leading-relaxed">
                          No StableStep adapters installed — drop adapter .gguf files in
                          <span className="font-mono"> models/sa3-adapters/</span> and reopen this
                          panel.
                        </p>
                      ) : (
                        <div className="space-y-1.5">
                          <Sa3AdapterRows
                            catalogue={stableStepAdapterList}
                            selection={gp.stableStepAdapters ?? []}
                            onChange={gp.setStableStepAdapters}
                          />
                          {ssActiveAdapterCount > 0 && (
                            <p className="text-[10px] text-amber-500/90 leading-relaxed">
                              Adapters run on the GGML backend — the engine switches to it
                              automatically while any adapter is active.
                            </p>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>

                {/* Preserve source dynamics: envelope match to the pre-refine audio */}
                <Toggle
                  accent="sky"
                  checked={gp.stableStepPreserveDynamics !== false}
                  onChange={gp.setStableStepPreserveDynamics}
                  label="Preserve source dynamics"
                  info="The refined audio follows the original's loudness envelope — timbre from the refine, dynamics from your generation. On (default): prevents adapters trained on mastered material from producing brickwalled waveforms. Off: the refine's own dynamics are used instead."
                  defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepPreserveDynamics}
                />

                {/* Vocal stem handling: leave the AS1.5 vocals alone, or smooth
                  them through the PP-VAE at the cost of high-end detail */}
                <Toggle
                  accent="sky"
                  checked={gp.stableStepVocalPpVae === true}
                  onChange={gp.setStableStepVocalPpVae}
                  label="Re-encode vocals through PP-VAE"
                  info="Smooths fizzy or mechanical AS1.5 vocals, but the round trip is lossy — it costs about 5 dB of air above 10 kHz and resynthesises the top octaves rather than reproducing them. Off (default): the original vocal stem is recombined with the SA3 instrumental untouched."
                  defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepVocalPpVae}
                />

                {/* Vocal level. The server already restores the source mix's own
                  vocal-to-bed ratio after the refine; this is taste on top. */}
                <div>
                  <EditableSlider
                    label="Vocal level"
                    value={gp.stableStepVocalTrimDb ?? 0}
                    min={-6}
                    max={6}
                    step={0.5}
                    onChange={gp.setStableStepVocalTrimDb}
                    defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepVocalTrimDb}
                    formatDisplay={(v) =>
                      v === 0
                        ? '0 dB (source balance)'
                        : `${v > 0 ? '+' : ''}${formatDecimal(v, 1)} dB`
                    }
                    tooltip="Trim the vocal against the refined instrumental. 0 keeps the balance your generation had before separation."
                  />
                  <span className="block text-[10px] text-zinc-500 leading-relaxed mt-1">
                    StableStep splits the track, refines only the instrumental, and mixes the vocal
                    back in at the ratio the source had. Nudge here if the refined bed still crowds
                    the vocal.
                  </span>
                </div>

                {/* Source blend: crossover splice or full-band mix with the AS1.5 source */}
                <div>
                  <ParamLabel
                    label="Source blend"
                    rootClassName="mb-1"
                    className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                    info="How the SA3 refine and the original AS1.5 render are combined. Off (default) uses the full SA3 refine. Crossover keeps the original below a frequency and the refine above it. Mix blends the two full-band by amount."
                    onReset={
                      (gp.stableStepBlendMode ?? 'off') !==
                      GLOBAL_PARAM_DEFAULTS.stableStepBlendMode
                        ? () => gp.setStableStepBlendMode(GLOBAL_PARAM_DEFAULTS.stableStepBlendMode)
                        : undefined
                    }
                  />
                  <div className="flex rounded-xl overflow-hidden border border-zinc-300 dark:border-white/10 bg-zinc-100 dark:bg-zinc-800">
                    {[
                      {
                        value: 'off' as const,
                        label: 'Off',
                        tip: 'Full SA3 refine output (no source blending)',
                      },
                      {
                        value: 'crossover' as const,
                        label: 'Crossover',
                        tip: 'Keep the source below the crossover, SA3 above — AS1.5 lows + SA3 mids/highs',
                      },
                      {
                        value: 'mix' as const,
                        label: 'Mix',
                        tip: 'Full-band wet/dry blend between source and SA3',
                      },
                    ].map((opt, idx) => {
                      const selected = (gp.stableStepBlendMode ?? 'off') === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          data-tooltip={opt.tip}
                          onClick={() => gp.setStableStepBlendMode(opt.value)}
                          className={`flex-1 px-2 py-1.5 text-xs transition-colors ${idx > 0 ? 'border-l border-zinc-300 dark:border-white/10' : ''} ${
                            selected
                              ? 'bg-sky-500/20 text-sky-600 dark:text-sky-300 font-medium'
                              : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 cursor-pointer'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                  {gp.stableStepBlendMode === 'crossover' && (
                    <div className="space-y-1.5 mt-2">
                      <EditableSlider
                        label="Crossover frequency"
                        value={gp.stableStepCrossoverHz}
                        min={60}
                        max={8000}
                        step={10}
                        onChange={gp.setStableStepCrossoverHz}
                        defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepCrossoverHz}
                        formatDisplay={(v) =>
                          v >= 1000 ? (v / 1000).toFixed(1) + ' kHz' : v.toFixed(0) + ' Hz'
                        }
                        tooltip="Below this: AS1.5 source. Above: SA3 refine. ~250 Hz keeps kick/bass fundamentals from the source."
                      />
                      <EditableSlider
                        label="Crossover width"
                        value={gp.stableStepCrossoverWidthHz}
                        min={20}
                        max={1000}
                        step={10}
                        onChange={gp.setStableStepCrossoverWidthHz}
                        defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepCrossoverWidthHz}
                        formatDisplay={(v) => v.toFixed(0) + ' Hz'}
                        tooltip="Width of the transition band. Wider = smoother, softer seam; narrower = more surgical split."
                      />
                    </div>
                  )}
                  {gp.stableStepBlendMode === 'mix' && (
                    <div className="mt-2">
                      <EditableSlider
                        label="SA3 amount"
                        value={gp.stableStepMix}
                        min={0}
                        max={1}
                        step={0.05}
                        onChange={gp.setStableStepMix}
                        defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepMix}
                        formatDisplay={(v) => (v * 100).toFixed(0) + '%'}
                        tooltip="0% = pure AS1.5 source, 100% = pure SA3 refine, in between = blend."
                      />
                    </div>
                  )}
                </div>

                {/* Refine seed: follows the generation seed unless overridden */}
                <div>
                  <Toggle
                    accent="sky"
                    checked={gp.stableStepSeedFollowsDit !== false}
                    onChange={gp.setStableStepSeedFollowsDit}
                    label="Follow generation seed"
                    info="The refine uses the song's resolved generation seed — regenerating with the same seed reproduces the same refine. On is the default. Off: set a fixed seed for the refine that stays the same even when the generation seed changes."
                    defaultValue={GLOBAL_PARAM_DEFAULTS.stableStepSeedFollowsDit}
                  />
                  {gp.stableStepSeedFollowsDit === false && (
                    <>
                      <ParamLabel
                        label={t('pp.refineSeed', 'Refine seed')}
                        info={t(
                          'pp.refineSeedInfo',
                          'Fixed SA3 refine seed. Used only while Follow generation seed is off.',
                        )}
                        rootClassName="mt-1.5 mb-1"
                        className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
                        onReset={paramReset('stableStepSeed')}
                      />
                      <input
                        type="number"
                        value={gp.stableStepSeed}
                        onChange={(e) => gp.setStableStepSeed(parseInt(e.target.value, 10) || 0)}
                        aria-label={t('pp.refineSeed', 'Refine seed')}
                        className="w-full px-3 py-1.5 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-sky-500/50"
                      />
                    </>
                  )}
                </div>

                {/* Sampler routing — steps + Lua solver/scheduler/guidance.
                  Collapsed behind its own summary: the defaults are the tested
                  path and most users never need to open this. */}
                <details className="pt-1 group">
                  <summary className="cursor-pointer text-xs font-medium text-zinc-500 uppercase tracking-wider hover:text-zinc-400 select-none">
                    Sampler (advanced)
                  </summary>
                  <Sa3SamplerControls />
                </details>
              </div>
            )}
          </div>
        </Accordion>
      )}
    </>
  );
};
