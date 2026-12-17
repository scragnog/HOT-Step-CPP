import React from 'react';
import { Lock } from 'lucide-react';
import { CHECK_LABEL, FIELD } from '@/components/shared/layout/formField';
import { Toggle } from '@/components/shared/controls/Toggle';
import { SegmentedControl } from '../../shared/SegmentedControl';
import { ResumeCalibrationBox } from '../../shared/ResumeCalibrationBox';
import { DIT_METHODS, METHOD_KEYS, QUALITIES } from './model';
import type { DitFormContext } from './context';

export function TrainDitBasicFields({ ctx }: { ctx: DitFormContext }): React.ReactElement {
  const {
    value,
    onChange,
    lock,
    t,
    P,
    N,
    onReset,
    D,
    isLokr,
    method,
    pickQuality,
    pickMethod,
    trimmed,
    adapterNameOk,
    num,
    schedule,
    ditModel,
  } = ctx;
  return (
    <>
      {/* ── Adapter type / method (K1: LoKR is the default) ──────────────
          One row for everything the trainer can build. LoKR is its own type;
          DoRA, HiRA, LoHa and HRA are LoRA + one parameterization flag (see
          DitMethod). PiSSA, rsLoRA and LoRA+ modify a LoRA-family method and
          sit underneath. Measurements behind each hover text:
          docs/plans/adapter-parameterizations-roadmap.md. */}
      <div className="flex flex-col gap-1.5">
        {P('adapterType', 'Default LoKR', {
          onReset: method !== 'lokr' && !lock ? () => pickMethod('lokr') : undefined,
        })}
        <SegmentedControl
          aria-label={t('trainingStudio.train.dit.adapterType')}
          value={method}
          onChange={pickMethod}
          disabled={lock}
          options={DIT_METHODS.map((m) => ({
            value: m,
            label: t(`trainingStudio.train.dit.${METHOD_KEYS[m].label}`),
            title: t(`trainingStudio.train.dit.${METHOD_KEYS[m].info}`),
          }))}
        />
        <span className="text-[11px] text-zinc-500">
          {t('trainingStudio.train.dit.adapterTypeHelp')}
        </span>
        {!isLokr && (
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2 mt-1">
            <Toggle
              accent="amber"
              checked={value.pissa}
              disabled={lock || method !== 'lora'}
              onChange={(v) => onChange({ pissa: v })}
              label={t('trainingStudio.train.dit.pissa')}
              info={t('trainingStudio.train.dit.pissaInfo')}
              meta={method === 'lora' ? 'Default off' : 'Plain LoRA only'}
              defaultValue={D.pissa}
            />
            <Toggle
              accent="amber"
              checked={value.rslora}
              disabled={lock || method === 'hra'}
              onChange={(v) => onChange({ rslora: v })}
              label={t('trainingStudio.train.dit.rslora')}
              info={t('trainingStudio.train.dit.rsloraInfo')}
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
            <span className="basis-full text-[11px] text-zinc-500">
              {t('trainingStudio.train.dit.paramGroupHelp')}
            </span>
          </div>
        )}
      </div>

      {/* ── Base model (read-only) ────────────────────────────────────── */}
      <div className="flex flex-col gap-1.5">
        {P('baseModel', 'Read-only · set by the preprocess variant')}
        <div className="flex items-center gap-2 px-3 py-2 rounded-lg border border-zinc-300 dark:border-white/10 bg-zinc-200/50 dark:bg-white/5">
          <Lock size={12} className="text-zinc-500 flex-shrink-0" />
          <code
            className="min-w-0 truncate font-mono text-[11px] text-zinc-700 dark:text-zinc-300"
            data-tooltip={ditModel}
          >
            {ditModel || '—'}
          </code>
        </div>
        <span className="text-[11px] text-zinc-500">
          {t('trainingStudio.train.dit.baseModelHelp')}
        </span>
      </div>

      {/* ── Quality dial ──────────────────────────────────────────────── */}
      <div className="flex flex-col gap-1.5">
        {P('quality', 'Default Balanced', {
          onReset:
            value.quality !== 'balanced' && !lock ? () => pickQuality('balanced') : undefined,
        })}
        <SegmentedControl
          aria-label={t('trainingStudio.train.dit.quality')}
          value={value.quality}
          onChange={pickQuality}
          disabled={lock}
          options={QUALITIES.map((q) => ({
            value: q,
            label:
              q === 'fast'
                ? t('trainingStudio.train.dit.qualityFast')
                : q === 'balanced'
                  ? t('trainingStudio.train.dit.qualityBalanced')
                  : t('trainingStudio.train.dit.qualityThorough'),
          }))}
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {/* ── Adapter name ────────────────────────────────────────────── */}
        <label className="flex flex-col gap-1.5">
          {P('adapterName')}
          <input
            type="text"
            value={value.adapterName}
            disabled={lock}
            spellCheck={false}
            onChange={(e) => onChange({ adapterName: e.target.value })}
            className={`${FIELD}${trimmed && !adapterNameOk ? ' border-red-500/50' : ''}`}
          />
          {trimmed && !adapterNameOk && (
            <span className="text-[11px] text-red-500 dark:text-red-400">
              {t('trainingStudio.train.adapterNameInvalid')}
            </span>
          )}
        </label>

        {/* ── Target loss ─────────────────────────────────────────────── */}
        {N('targetLoss', {
          meta: 'Default 0.3 · 0 = no auto-stop',
          onReset: onReset('targetLoss'),
          min: 0,
          max: 20,
          step: 0.05,
          value: value.targetLoss,
          disabled: lock,
          onChange: (raw) => onChange({ targetLoss: num(raw, 0.1) }),
        })}
      </div>

      <span className="text-[11px] text-zinc-500 -mt-2">
        {t('trainingStudio.train.dit.targetLossHelp')}
      </span>

      {/* ── Max epochs ────────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {N('maxEpochs', {
          meta: 'Default 500 · 1–2000',
          onReset: onReset('epochs'),
          min: 1,
          max: 2000,
          step: 1,
          value: value.epochs,
          disabled: lock,
          onChange: (raw) => onChange({ epochs: num(raw, 500) }),
          hint: t(
            value.resumeFromLatest
              ? 'trainingStudio.train.maxEpochsResumeHelp'
              : 'trainingStudio.train.maxEpochsHelp',
          ),
        })}
      </div>

      {schedule && (
        <span className="text-[11px] text-zinc-500 -mt-2">
          {t('trainingStudio.train.dit.scheduleSummary', {
            steps: schedule.steps,
            effectiveBatch: schedule.effectiveBatch,
            warmup: schedule.warmup,
          })}
        </span>
      )}

      {/* ── Resume + calibration (2026-08-11) ─────────────────────────── */}
      <ResumeCalibrationBox
        resumeFromLatest={value.resumeFromLatest}
        calibrate={value.calibrate}
        calibrateRepoint={value.calibrateRepoint}
        defaults={D}
        disabled={lock}
        onChange={onChange}
        keyPrefix="trainingStudio.train.dit."
      />
    </>
  );
}
