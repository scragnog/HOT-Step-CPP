import React from 'react';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { FIELD } from '@/components/shared/layout/formField';
import { Toggle } from '@/components/shared/controls/Toggle';
import type { DitFormContext } from './context';

export function TrainDitAdvancedFieldsA({ ctx }: { ctx: DitFormContext }): React.ReactElement {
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
    cropMode,
    cropShown,
    pickCropMode,
    setCropValue,
    num,
    cropRangeOk,
    lokrFactorOk,
    cropOk,
  } = ctx;
  return (
    <>
      {isLokr ? (
        <>
          {N('lokrDim', {
            meta: 'Default 512 · 4–4096',
            onReset: onReset('lokrDim'),
            min: 4,
            max: 4096,
            step: 1,
            value: value.lokrDim,
            disabled: lock,
            onChange: (raw) => onChange({ lokrDim: num(raw, 512) }),
          })}

          {N('lokrAlpha', {
            meta: 'Default 512 (= dim, 1×) · 0–8192',
            onReset: onReset('lokrAlpha'),
            min: 0,
            max: 8192,
            step: 1,
            value: value.lokrAlpha,
            disabled: lock,
            onChange: (raw) => onChange({ lokrAlpha: num(raw, 512) }),
          })}

          {N('lokrFactor', {
            meta: 'Default 6 · -1 or 2–64',
            onReset: onReset('lokrFactor'),
            min: -1,
            max: 64,
            step: 1,
            value: value.lokrFactor,
            disabled: lock,
            onChange: (raw) => onChange({ lokrFactor: num(raw, 6) }),
            hint: t('trainingStudio.train.dit.lokrFactorHelp'),
            error: lokrFactorOk ? undefined : t('trainingStudio.train.dit.lokrFactorInvalid'),
          })}

          <div className="sm:col-span-2">
            <Toggle
              accent="amber"
              checked={value.lokrDecomposeBoth}
              disabled={lock}
              onChange={(v) => onChange({ lokrDecomposeBoth: v })}
              label={t('trainingStudio.train.dit.lokrDecomposeBoth')}
              info={t('trainingStudio.train.dit.lokrDecomposeBothInfo')}
              meta="Default on"
              defaultValue={D.lokrDecomposeBoth}
            />
          </div>
        </>
      ) : (
        <>
          {N('rank', {
            meta: method === 'hra' ? 'Reflections · even · 2–256' : 'Default 128 · 1–256',
            onReset: onReset('rank'),
            min: 1,
            max: 256,
            step: 1,
            value: value.rank,
            disabled: lock,
            onChange: (raw) => onChange({ rank: num(raw, 128) }),
          })}

          {N('alpha', {
            meta: 'Default 256 (2× at rank 128) · 1–1024',
            onReset: onReset('alpha'),
            min: 1,
            max: 1024,
            step: 1,
            value: value.alpha,
            disabled: lock,
            onChange: (raw) => onChange({ alpha: num(raw, 256) }),
          })}
        </>
      )}

      {N('layers', {
        meta: 'Default 0 (auto) · 0–64',
        onReset: onReset('layers'),
        min: 0,
        max: 64,
        step: 1,
        value: value.layers,
        disabled: lock,
        onChange: (raw) => onChange({ layers: num(raw, 0) }),
        hint: (
          <>
            <span className="block">{t('trainingStudio.train.dit.layersAuto')}</span>
            <span className="block">{t('trainingStudio.train.dit.layersHelp')}</span>
          </>
        ),
      })}

      <div className="flex flex-col gap-1.5">
        {P('crop', 'Default Auto · 128–8192 frames when pinned', { onReset: onReset('crop') })}
        <div className="flex items-center gap-1.5">
          {/* Fixed width lives on a wrapper, not on the trigger: the
              trigger already carries w-full, and two conflicting width
              utilities resolve by stylesheet order, not class order. */}
          <div className="w-28 shrink-0">
            <StyledSelect
              accent="amber"
              value={cropMode}
              disabled={lock}
              onChange={(v) => pickCropMode(v)}
              options={[
                { value: 'auto' as const, label: t('trainingStudio.train.dit.cropModeAuto') },
                {
                  value: 'seconds' as const,
                  label: t('trainingStudio.train.dit.cropModeSeconds'),
                },
                {
                  value: 'frames' as const,
                  label: t('trainingStudio.train.dit.cropModeFrames'),
                },
              ]}
            />
          </div>
          {cropMode !== 'auto' && (
            <input
              type="number"
              min={cropMode === 'seconds' ? 5 : 0}
              max={cropMode === 'seconds' ? 320 : 8192}
              step={cropMode === 'seconds' ? 1 : 2}
              value={cropShown}
              disabled={lock}
              onChange={(e) => setCropValue(e.target.value)}
              className={`${FIELD} w-full min-w-0${cropOk ? '' : ' border-red-500/60'}`}
            />
          )}
        </div>
        <span className="text-[11px] text-zinc-500">
          {cropMode === 'auto'
            ? t('trainingStudio.train.dit.cropAuto')
            : cropMode === 'seconds'
              ? t('trainingStudio.train.dit.cropSecondsHelp')
              : t('trainingStudio.train.dit.cropFramesHelp')}
        </span>
        {!cropOk && (
          <span className="text-[11px] text-red-500">
            {t('trainingStudio.train.dit.cropHelp')}
          </span>
        )}
      </div>

      {N('cropMin', {
        meta: 'Default 375 frames (≈15 s) · 128–8192',
        onReset: onReset('cropMin'),
        min: 128,
        max: 8192,
        step: 1,
        value: value.cropMin,
        disabled: lock,
        onChange: (raw) => onChange({ cropMin: num(raw, 375) }),
      })}

      {N('cropMax', {
        meta:
          value.attnBackend === 'flash'
            ? '0 = auto — lifts to the dataset’s longest track · set a number to pin'
            : 'Default 1250 frames (≈50 s) · 128–8192',
        onReset: onReset('cropMax'),
        min: 0,
        max: 8192,
        step: 1,
        value: value.cropMax,
        disabled: lock,
        onChange: (raw) => onChange({ cropMax: num(raw, 0) }),
        invalid: !cropRangeOk,
      })}

      <span className="text-[11px] text-zinc-500 sm:col-span-2 -mt-1">
        {t('trainingStudio.train.dit.cropHelp')}
      </span>
    </>
  );
}
