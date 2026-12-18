import React from 'react';
import { Toggle } from '@/components/shared/controls/Toggle';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { CHECK_LABEL, FIELD } from '@/components/shared/layout/formField';
import { SegmentedControl } from '../../shared/SegmentedControl';
import { AdvancedSection } from '../../shared/AdvancedSection';
import { useLmForm } from './lmFormContext';
import { ALL_STAGES, BATCH_CHOICES, LM_METHODS, METHOD_KEYS, STAGE_INFO } from './model';

export const LmAdvancedFields: React.FC = () => {
  const { P, N, value, onChange, lock, D, onReset, toggleStage, t, num, method, pickMethod, defaultForSize, lmModels } = useLmForm();
  return (
    <>
      {/* ── Advanced ──────────────────────────────────────────────────── */}
      <AdvancedSection heading={t('trainingStudio.train.advanced')}>
        <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div className="flex flex-col gap-1.5 sm:col-span-2">
            {P('lmModel')}
            <StyledSelect
              accent="amber"
              value={value.lmModel}
              disabled={lock}
              onChange={(v) => onChange({ lmModel: v })}
              options={[
                { value: '', label: defaultForSize || '—' },
                ...lmModels.map((n) => ({ value: n, label: n })),
              ]}
              searchPlaceholder="Filter bases…"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            {P('lm.optimizer', 'Default AdamW · Prodigy (auto step size) and Muon supported', {
              onReset: onReset('optimizer'),
            })}
            <StyledSelect
              accent="amber"
              value={value.optimizer}
              disabled={lock}
              onChange={(v) => onChange({ optimizer: v })}
              options={[
                { value: 'prodigy' as const, label: t('trainingStudio.train.lm.optimizerProdigy') },
                { value: 'muon' as const, label: t('trainingStudio.train.lm.optimizerMuon') },
                { value: 'adamw' as const, label: t('trainingStudio.train.lm.optimizerAdamw') },
              ]}
            />
            <span className="text-[11px] text-zinc-500">
              {t('trainingStudio.train.lm.optimizerHint')}
            </span>
          </div>

          {value.optimizer === 'muon' &&
            N('lm.muonLrScale', {
              meta: 'Default 20 · multiplies the LR for Muon params only',
              onReset: onReset('muonLrScale'),
              min: 0.001,
              max: 1000,
              step: 1,
              value: value.muonLrScale,
              disabled: lock,
              onChange: (raw) => onChange({ muonLrScale: num(raw, 20) }),
            })}

          <div className="flex flex-col gap-1.5">
            {P('lm.adapterType', 'Default LoRA', {
              onReset: method !== 'lora' && !lock ? () => pickMethod('lora') : undefined,
            })}
            <SegmentedControl
              aria-label={t('trainingStudio.train.lm.adapterType')}
              value={method}
              onChange={pickMethod}
              disabled={lock}
              options={LM_METHODS.map((m) => ({
                value: m,
                label: t(`trainingStudio.train.lm.${METHOD_KEYS[m].label}`),
                title: t(`trainingStudio.train.lm.${METHOD_KEYS[m].info}`),
              }))}
            />
            <span className="text-[11px] text-zinc-500">
              {t('trainingStudio.train.lm.adapterTypeHint')}
            </span>
          </div>

          {/* LoRA-family options next to the type they modify (moved out of the
              soft-prompt group, 2026-09-05; DoRA/HiRA/LoHa/HRA joined the row
              above the same day, porting train-dit's method row here — see
              LmMethod). */}
          {value.adapterType === 'lora' && (
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2">
              <Toggle
                accent="amber"
                checked={value.pissa && value.hotPizza}
                disabled={lock || method !== 'lora'}
                onChange={(v) =>
                  onChange(v ? { hotPizza: true, pissa: true } : { hotPizza: false })
                }
                label={t('trainingStudio.train.lm.hotPizza')}
                info={t('trainingStudio.train.lm.hotPizzaInfo')}
                meta={method === 'lora' ? 'MM3 default; unheard here' : 'Plain LoRA only'}
                defaultValue={D.hotPizza}
              />
              <Toggle
                accent="amber"
                checked={value.pissa}
                disabled={lock || method !== 'lora'}
                onChange={(v) => onChange(v ? { pissa: true } : { pissa: false, hotPizza: false })}
                label={t('trainingStudio.train.lm.pissa')}
                info={t('trainingStudio.train.lm.pissaInfo')}
                meta={method === 'lora' ? 'Default off' : 'Plain LoRA only'}
                defaultValue={D.pissa}
              />
              <Toggle
                accent="amber"
                checked={value.rslora}
                disabled={lock || method === 'hra'}
                onChange={(v) => onChange({ rslora: v })}
                label={t('trainingStudio.train.rslora')}
                info={t('trainingStudio.train.rsloraInfo')}
                meta={method === 'hra' ? 'Not with HRA' : 'Default off'}
                defaultValue={D.rslora}
              />
              <label className="flex items-center gap-2 text-xs text-zinc-700 dark:text-zinc-300">
                {P('loraPlusRatio', 'Default 1 = off · paper 16 · AdamW/Prodigy only', {
                  className: CHECK_LABEL,
                  onReset: onReset('loraPlusRatio'),
                })}
                <input
                  type="number"
                  min={1}
                  max={64}
                  step={1}
                  value={value.loraPlusRatio}
                  disabled={lock}
                  onChange={(e) => onChange({ loraPlusRatio: Math.max(1, num(e.target.value, 1)) })}
                  className={`${FIELD} w-20`}
                />
              </label>
            </div>
          )}

          {value.adapterType === 'lokr' &&
            N('lm.lokrDim', {
              meta: 'Default 128 · 4–4096 · keep alpha equal to it',
              onReset: onReset('lokrDim'),
              min: 4,
              max: 4096,
              step: 1,
              value: value.lokrDim,
              disabled: lock,
              onChange: (raw) => onChange({ lokrDim: num(raw, 128) }),
            })}
          {value.adapterType === 'lokr' &&
            N('lm.lokrFactor', {
              meta: 'Default 6 · -1 or 2–64',
              onReset: onReset('lokrFactor'),
              min: -1,
              max: 64,
              step: 1,
              value: value.lokrFactor,
              disabled: lock,
              onChange: (raw) => onChange({ lokrFactor: num(raw, 6) }),
            })}

          {value.adapterType === 'lora' &&
            N('rank', {
              meta: 'Default 16 · 1–256',
              onReset: onReset('rank'),
              min: 1,
              max: 256,
              step: 1,
              value: value.rank,
              disabled: lock,
              onChange: (raw) => onChange({ rank: num(raw, 16) }),
            })}

          {value.adapterType === 'lora' &&
            N('alpha', {
              meta: 'Default 32 · 1–1024',
              onReset: onReset('alpha'),
              min: 1,
              max: 1024,
              step: 1,
              value: value.alpha,
              disabled: lock,
              onChange: (raw) => onChange({ alpha: num(raw, 32) }),
            })}

          {N('learningRate', {
            meta:
              value.optimizer === 'prodigy'
                ? 'Ignored under Prodigy (auto step size)'
                : 'Default 1e-4',
            onReset: onReset('learningRate'),
            min: 0,
            max: 1,
            step: 0.00001,
            value: value.learningRate,
            disabled: lock,
            onChange: (raw) => onChange({ learningRate: num(raw, 0.0001) }),
          })}

          {N('gradAccum', {
            meta: 'Default 2 · 1–64',
            onReset: onReset('gradAccum'),
            min: 1,
            max: 64,
            step: 1,
            value: value.gradAccum,
            disabled: lock,
            onChange: (raw) => onChange({ gradAccum: num(raw, 2) }),
          })}

          {N('gradClip', {
            meta: 'Default 1.0 · 0 = off',
            onReset: onReset('gradClip'),
            min: 0,
            max: 100,
            step: 0.1,
            value: value.gradClip,
            disabled: lock,
            onChange: (raw) => onChange({ gradClip: num(raw, 1) }),
          })}

          {N('warmupRatio', {
            meta: 'Default 0.05 · 0–0.5',
            onReset: onReset('warmupRatio'),
            min: 0,
            max: 0.5,
            step: 0.01,
            value: value.warmupRatio,
            disabled: lock,
            onChange: (raw) => onChange({ warmupRatio: num(raw, 0.05) }),
          })}

          {N('weightDecay', {
            meta: 'Default 0.01 · 0–1',
            onReset: onReset('weightDecay'),
            min: 0,
            max: 1,
            step: 0.005,
            value: value.weightDecay,
            disabled: lock,
            onChange: (raw) => onChange({ weightDecay: num(raw, 0.01) }),
          })}

          {N('maxLen', {
            meta: 'Default 0 (auto) · 0–16384 tokens',
            onReset: onReset('maxLen'),
            min: 0,
            max: 16384,
            step: 64,
            value: value.maxLen,
            disabled: lock,
            onChange: (raw) => onChange({ maxLen: num(raw, 0) }),
            hint: t('trainingStudio.train.maxLenAuto'),
          })}

          {/* ── Speed levers (2026-07-28 plan §1.4) ───────────────────────
              Both ship at their default value, and the server omits the CLI
              flag entirely at that value, so leaving these alone reproduces
              today's run exactly. */}
          <div className="flex flex-col gap-1.5">
            {P('weights', undefined, { onReset: onReset('weights') })}
            <StyledSelect
              accent="amber"
              value={value.weights}
              disabled={lock}
              onChange={(v) => onChange({ weights: v })}
              options={[
                { value: 'f32-window' as const, label: 'f32-window' },
                { value: 'bf16' as const, label: 'bf16' },
              ]}
            />
            <span className="text-[11px] text-zinc-500">
              {t('trainingStudio.train.weightsHint')}
            </span>
          </div>

          <div className="flex flex-col gap-1.5">
            {P('bwd', 'Default outprod (LM)', { onReset: onReset('bwd') })}
            <StyledSelect
              accent="amber"
              value={value.bwd}
              disabled={lock}
              onChange={(v) => onChange({ bwd: v })}
              options={[
                { value: 'mm' as const, label: t('trainingStudio.train.bwdMm') },
                { value: 'outprod' as const, label: t('trainingStudio.train.bwdOutprod') },
              ]}
            />
            <span className="text-[11px] text-zinc-500">{t('trainingStudio.train.bwdHintLm')}</span>
          </div>

          <div className="flex flex-col gap-1.5">
            {P('batch', 'Fixed at 1')}
            <StyledSelect
              accent="amber"
              value={String(value.batch)}
              disabled
              onChange={(v) => onChange({ batch: v === 'auto' ? 'auto' : Number(v) })}
              options={BATCH_CHOICES.map((b) => ({ value: String(b), label: String(b) }))}
            />
            <span className="text-[11px] text-zinc-500">{t('trainingStudio.train.batchHint')}</span>
          </div>

          {N('seed', {
            meta: 'Default 42',
            onReset: onReset('seed'),
            min: 0,
            step: 1,
            value: value.seed,
            disabled: lock,
            onChange: (raw) => onChange({ seed: num(raw, 42) }),
          })}

          <div className="flex flex-col gap-1.5">
            {P('order', 'Default shuffle', { onReset: onReset('order') })}
            <StyledSelect
              accent="amber"
              value={value.order}
              disabled={lock}
              onChange={(v) => onChange({ order: v })}
              options={[
                { value: 'shuffle' as const, label: 'shuffle' },
                { value: 'fixed' as const, label: 'fixed' },
              ]}
            />
          </div>

          {N('milestoneStep', {
            meta: 'Default 0 (off) · the best adapter is kept regardless',
            onReset: onReset('milestoneStep'),
            min: 0,
            max: 5,
            step: 0.05,
            value: value.milestoneStep,
            disabled: lock,
            onChange: (raw) => onChange({ milestoneStep: num(raw, 0) }),
          })}

          {N('milestoneKeep', {
            meta: 'Default 6 · 0–64',
            onReset: onReset('milestoneKeep'),
            min: 0,
            max: 64,
            step: 1,
            value: value.milestoneKeep,
            disabled: lock,
            onChange: (raw) => onChange({ milestoneKeep: num(raw, 6) }),
          })}
        </div>

        <div className="mt-3 flex flex-col gap-2">
          {P('stages')}
          <div className="flex items-center gap-4 flex-wrap">
            {ALL_STAGES.map((stage) => (
              <Toggle
                key={stage}
                size="sm"
                accent="amber"
                checked={value.stages.includes(stage)}
                disabled={lock}
                onChange={(v) => toggleStage(stage, v)}
                label={stage}
                info={STAGE_INFO[stage]}
                defaultValue={D.stages.includes(stage)}
              />
            ))}
          </div>

          <Toggle
            accent="amber"
            checked={value.lossOnCot}
            disabled={lock}
            onChange={(v) => onChange({ lossOnCot: v })}
            label={t('trainingStudio.train.lossOnCot')}
            info={t('trainingStudio.train.lossOnCotInfo')}
            meta="Default on"
            defaultValue={D.lossOnCot}
          />

          <Toggle
            accent="amber"
            checked={value.overwrite}
            disabled={lock}
            onChange={(v) => onChange({ overwrite: v })}
            label={t('trainingStudio.train.reextract')}
            info={t('trainingStudio.train.reextractInfo')}
            meta="Default off"
            defaultValue={D.overwrite}
          />

          <Toggle
            accent="amber"
            checked={value.stopEngine}
            disabled={lock}
            onChange={(v) => onChange({ stopEngine: v })}
            label={t('trainingStudio.train.stopEngine')}
            info={t('trainingStudio.train.stopEngineInfo')}
            meta="Default on"
            defaultValue={D.stopEngine}
          />
          <span className="text-[11px] text-zinc-500 pl-6">
            {t('trainingStudio.preprocess.stopEngineHelp')}
          </span>
        </div>
      </AdvancedSection>
    </>
  );
};
