import React from 'react';
import { SegmentedControl } from '../../shared/SegmentedControl';
import { ResumeCalibrationBox } from '../../shared/ResumeCalibrationBox';
import { FIELD } from '@/components/shared/layout/formField';
import { useLmForm } from './lmFormContext';

export const LmBasicsFields: React.FC = () => {
  const { P, N, value, onChange, lock, D, onReset, t, adapterNameOk, sizes, vram, num } = useLmForm();
  return (
    <>
      {/* ── Base size ─────────────────────────────────────────────────── */}
      <div className="flex flex-col gap-1.5">
        {P('baseSize', 'Default 4B · 0.6B / 1.7B / 4B', {
          onReset:
            !lock && value.lmSize !== D.lmSize
              ? () => onChange({ lmSize: D.lmSize, lmModel: '' })
              : undefined,
        })}
        <SegmentedControl
          aria-label={t('trainingStudio.train.lm.baseSize')}
          value={value.lmSize}
          onChange={(size) => onChange({ lmSize: size, lmModel: '' })}
          disabled={lock}
          options={sizes.map((size) => ({ value: size, label: size }))}
        />
        {value.lmSize === '4B' && (
          <span className="text-[11px] text-zinc-500">
            {t('trainingStudio.train.lmSizeHint4B')}
          </span>
        )}
        {/* §1.3: the measured line, once the engine has reported. Replaces
            nothing — the static hint above is what a user sees before a run. */}
        {vram && (
          <span className="text-[11px] text-zinc-500">
            {vram.mode === 'lowvram'
              ? t('trainingStudio.train.lmVramHintLow', {
                  est: vram.estMb,
                  free: vram.freeMb,
                  maxLen: vram.maxLen,
                  base: vram.baseMb,
                  ckpt: vram.ckptMb,
                  seg: vram.segPeakMb,
                })
              : t('trainingStudio.train.lmVramHintNaive', {
                  est: vram.estMb,
                  free: vram.freeMb,
                  maxLen: vram.maxLen,
                })}
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {/* ── Adapter name ────────────────────────────────────────────── */}
        <label className="flex flex-col gap-1.5">
          {P('adapterName')}
          <div className="flex items-stretch">
            <input
              type="text"
              value={value.adapterName}
              disabled={lock}
              spellCheck={false}
              onChange={(e) => onChange({ adapterName: e.target.value })}
              className={`${FIELD} flex-1 min-w-0 rounded-r-none border-r-0${
                value.adapterName.trim() && !adapterNameOk ? ' border-red-500/50' : ''
              }`}
            />
            {/* Per-base layout: the size lives in the parent folder, not a
                name suffix — show where the adapter will land. */}
            <span className="flex items-center px-2.5 rounded-r-lg border border-l-0 border-zinc-300 dark:border-white/10 bg-zinc-200/60 dark:bg-white/5 text-[11px] font-mono font-semibold text-zinc-500 whitespace-nowrap">
              → lm-{value.lmSize.toLowerCase().replace('.', '')}/
            </span>
          </div>
          {value.adapterName.trim() && !adapterNameOk && (
            <span className="text-[11px] text-red-500 dark:text-red-400">
              {t('trainingStudio.train.adapterNameInvalid')}
            </span>
          )}
        </label>

        {/* ── Target loss ─────────────────────────────────────────────── */}
        {N('targetLoss', {
          meta: 'Default 4.0 with the soft prompt (arm 05) · 1.5 for LoRA-only · lower rungs loop · 0 = no auto-stop',
          onReset: onReset('targetLoss'),
          min: 0,
          max: 20,
          step: 0.05,
          value: value.targetLoss,
          disabled: lock,
          onChange: (raw) => onChange({ targetLoss: num(raw, 1.5) }),
        })}
      </div>

      <span className="text-[11px] text-zinc-500 -mt-2">
        {t('trainingStudio.train.targetLossHelp')}
      </span>

      {/* ── Max epochs ────────────────────────────────────────────────── */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {N('maxEpochs', {
          meta: 'Default 150 · 1–200',
          onReset: onReset('epochs'),
          min: 1,
          max: 200,
          step: 1,
          value: value.epochs,
          disabled: lock,
          onChange: (raw) => onChange({ epochs: num(raw, 150) }),
          hint: t(
            value.resumeFromLatest
              ? 'trainingStudio.train.maxEpochsResumeHelp'
              : 'trainingStudio.train.maxEpochsHelp',
          ),
        })}
      </div>

      {/* ── Resume + calibration (2026-08-10) ─────────────────────────── */}
      <ResumeCalibrationBox
        resumeFromLatest={value.resumeFromLatest}
        calibrate={value.calibrate}
        calibrateRepoint={value.calibrateRepoint}
        defaults={D}
        disabled={lock}
        onChange={onChange}
        keyPrefix="trainingStudio.train."
      />

    </>
  );
};
