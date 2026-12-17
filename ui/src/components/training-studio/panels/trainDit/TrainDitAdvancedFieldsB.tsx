import React from 'react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { FIELD, LABEL } from '@/components/shared/layout/formField';
import { Toggle } from '@/components/shared/controls/Toggle';
import type { DitFormContext } from './context';

export function TrainDitAdvancedFieldsB({ ctx }: { ctx: DitFormContext }): React.ReactElement {
  const { value, onChange, lock, t, P, N, onReset, D, isLokr, num, tWindowOk } = ctx;
  return (
    <>
      {N('learningRate', {
        meta:
          value.optimizer === 'prodigy'
            ? 'Ignored under Prodigy (auto step size)'
            : isLokr
              ? 'LoKR default 2e-3'
              : 'LoRA default 5e-4',
        onReset: onReset('learningRate'),
        min: 0.00001,
        max: 1,
        step: 0.00001,
        value: value.learningRate,
        disabled: lock,
        onChange: (raw) => onChange({ learningRate: num(raw, isLokr ? 0.01 : 0.0005) }),
      })}

      {N('gradAccum', {
        meta: isLokr
          ? 'LoKR default 4 micro-batches · 1–64'
          : 'LoRA default 4 micro-batches · 1–64',
        onReset: onReset('gradAccum'),
        min: 1,
        max: 64,
        step: 1,
        value: value.gradAccum,
        disabled: lock,
        onChange: (raw) => onChange({ gradAccum: num(raw, isLokr ? 20 : 4) }),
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
        meta: isLokr ? 'LoKR default 0.001 · 0–1' : 'LoRA default 0.01 · 0–1',
        onReset: onReset('weightDecay'),
        min: 0,
        max: 1,
        step: 0.005,
        value: value.weightDecay,
        disabled: lock,
        onChange: (raw) => onChange({ weightDecay: num(raw, isLokr ? 0.001 : 0.01) }),
      })}

      <div className="flex flex-col gap-1.5">
        {P('lossWeighting', isLokr ? 'LoKR default none' : 'LoRA default flow_snr', {
          onReset: onReset('lossWeighting'),
        })}
        <StyledSelect
          accent="amber"
          value={value.lossWeighting}
          disabled={lock}
          onChange={(v) => onChange({ lossWeighting: v })}
          options={[
            { value: 'flow_snr' as const, label: 'flow_snr' },
            { value: 'none' as const, label: 'none' },
          ]}
        />
      </div>

      {N('snrGamma', {
        meta: 'Default 5.0 · 1–100 · flow_snr only',
        onReset: onReset('snrGamma'),
        min: 1,
        max: 100,
        step: 0.5,
        value: value.snrGamma,
        disabled: lock,
        onChange: (raw) => onChange({ snrGamma: num(raw, 5) }),
      })}

      {N('tBias', {
        meta: 'Default 0.5 · 0–4 · flow_snr only',
        onReset: onReset('tBias'),
        min: 0,
        max: 4,
        step: 0.05,
        value: value.tBias,
        disabled: lock,
        onChange: (raw) => onChange({ tBias: num(raw, 0.5) }),
      })}

      {N('timestepMu', {
        meta: 'Default -0.4 · -4 to 4',
        onReset: onReset('timestepMu'),
        min: -4,
        max: 4,
        step: 0.05,
        value: value.timestepMu,
        disabled: lock,
        onChange: (raw) => onChange({ timestepMu: num(raw, -0.4) }),
      })}

      {N('timestepSigma', {
        meta: 'Default 1.0 · 0.01–4',
        onReset: onReset('timestepSigma'),
        min: 0.01,
        max: 4,
        step: 0.05,
        value: value.timestepSigma,
        disabled: lock,
        onChange: (raw) => onChange({ timestepSigma: num(raw, 1) }),
      })}

      <div className="flex flex-col gap-1.5 sm:col-span-2">
        {P('tWindow', 'Default 0 → 1 (whole schedule)')}
        <div className="flex items-center gap-2">
          <div className="flex-1 min-w-0 flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.train.dit.tMin')}
              info={t('trainingStudio.train.dit.tMinInfo')}
              className="text-[10px] text-zinc-500"
              onReset={onReset('tMin')}
            />
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={value.tMin}
              disabled={lock}
              onChange={(e) => onChange({ tMin: num(e.target.value, 0) })}
              className={`${FIELD} w-full${tWindowOk ? '' : ' border-red-500/50'}`}
            />
          </div>
          <span className="text-xs text-zinc-500 mt-4">→</span>
          <div className="flex-1 min-w-0 flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.train.dit.tMax')}
              info={t('trainingStudio.train.dit.tMaxInfo')}
              className="text-[10px] text-zinc-500"
              onReset={onReset('tMax')}
            />
            <input
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={value.tMax}
              disabled={lock}
              onChange={(e) => onChange({ tMax: num(e.target.value, 1) })}
              className={`${FIELD} w-full${tWindowOk ? '' : ' border-red-500/50'}`}
            />
          </div>
        </div>
      </div>

      {N('cfgRatio', {
        meta: 'Default 0.15 (15%) · 0–1',
        onReset: onReset('cfgRatio'),
        min: 0,
        max: 1,
        step: 0.05,
        value: value.cfgRatio,
        disabled: lock,
        onChange: (raw) => onChange({ cfgRatio: num(raw, 0.15) }),
      })}

      {N('genreRatio', {
        meta: 'Default 30% · 0–100',
        onReset: onReset('genreRatio'),
        min: 0,
        max: 100,
        step: 1,
        value: value.genreRatio,
        disabled: lock,
        onChange: (raw) => onChange({ genreRatio: num(raw, 30) }),
      })}

      {N('seed', {
        meta: 'Default 42 · 0–2147483647',
        onReset: onReset('seed'),
        min: 0,
        max: 2147483647,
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
        meta: 'Default 0 (off) · 0 = off',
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

      <span className="text-[11px] text-zinc-500 sm:col-span-2 -mt-1">
        {t('trainingStudio.train.dit.milestoneDiskHelp')}
      </span>

      {N('vramReserve', {
        meta: 'Default 2048 MB · 0–16384',
        onReset: onReset('vramReserveMb'),
        min: 0,
        max: 16384,
        step: 128,
        value: value.vramReserveMb,
        disabled: lock,
        onChange: (raw) => onChange({ vramReserveMb: num(raw, 2048) }),
      })}

      <div className="flex flex-col gap-1.5">
        {P('mirror', 'Default BF16 + F32 compute · CUDA only', { onReset: onReset('mirror') })}
        <StyledSelect
          accent="amber"
          value={value.mirror}
          disabled={lock}
          onChange={(v) => onChange({ mirror: v })}
          options={[
            { value: 'bf16-f32' as const, label: t('trainingStudio.train.dit.mirrorBf16F32') },
            { value: 'f32' as const, label: t('trainingStudio.train.dit.mirrorF32') },
            { value: 'bf16' as const, label: t('trainingStudio.train.dit.mirrorBf16') },
          ]}
        />
      </div>

      <span className="text-[11px] text-zinc-500 sm:col-span-2 -mt-1">
        {t('trainingStudio.train.dit.mirrorHelp')}
      </span>

      <div className="flex flex-col gap-1.5 sm:col-span-2">
        <Toggle
          accent="amber"
          checked={value.attnBackend === 'flash'}
          disabled={lock}
          // The toggle carries the crop cap with it: flash unpins it so
          // the engine can lift to full-song; exact restores the classic
          // 1250. The mirror is NOT coupled — 'bf16-f32' is the default
          // in both modes (Rob, 2026-09-02).
          onChange={(v) =>
            onChange(
              v ? { attnBackend: 'flash', cropMax: 0 } : { attnBackend: 'exact', cropMax: 0 },
            )
          }
          label={t('trainingStudio.train.dit.attnBackend')}
          info={t('trainingStudio.train.dit.attnBackendInfo')}
          meta="Default on · fused attention"
          defaultValue={D.attnBackend === 'flash'}
        />
      </div>

      <div className="flex flex-col gap-1.5 sm:col-span-2">
        <Toggle
          accent="amber"
          checked={value.cropJitter}
          disabled={lock}
          onChange={(v) => onChange({ cropJitter: v })}
          label={t('trainingStudio.train.dit.cropJitter')}
          info={t('trainingStudio.train.dit.cropJitterInfo')}
          meta="Experimental · off"
          defaultValue={D.cropJitter}
        />
      </div>

      <div className="flex flex-col gap-1.5">
        {/* Label key is shared with the LM form, so it is not one of P()'s
            dit.* keys — but the explanation is DiT-specific (here mm is the
            default and there is no collision to warn about). */}
        <ParamLabel
          label={t('trainingStudio.train.bwd')}
          info={t('trainingStudio.train.dit.bwdInfo')}
          meta="Default mm (DiT)"
          className={LABEL}
          onReset={onReset('bwd')}
        />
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
        <span className="text-[11px] text-zinc-500">{t('trainingStudio.train.bwdHint')}</span>
      </div>

      <div className="flex flex-col gap-1.5">
        {P('optimizer', 'Default Prodigy (auto step size) · Muon and AdamW to compare', {
          onReset: onReset('optimizer'),
        })}
        <StyledSelect
          accent="amber"
          value={value.optimizer}
          disabled={lock}
          onChange={(v) => onChange({ optimizer: v })}
          options={[
            {
              value: 'prodigy' as const,
              label: t('trainingStudio.train.dit.optimizerProdigy'),
            },
            { value: 'muon' as const, label: t('trainingStudio.train.dit.optimizerMuon') },
            { value: 'adamw' as const, label: t('trainingStudio.train.dit.optimizerAdamw') },
          ]}
        />
        <span className="text-[11px] text-zinc-500">
          {t('trainingStudio.train.dit.optimizerHint')}
        </span>
      </div>

      {/* Muon-only knobs. Hidden rather than disabled on the AdamW path —
          they are genuinely inert there, and a greyed-out row invites the
          question of what it would do. */}
      {value.optimizer === 'muon' &&
        N('muonLrScale', {
          meta: 'Default 20 · multiplies the LR for Muon params only',
          onReset: onReset('muonLrScale'),
          min: 0.001,
          max: 1000,
          step: 1,
          value: value.muonLrScale,
          disabled: lock,
          onChange: (raw) => onChange({ muonLrScale: num(raw, 20) }),
        })}
      {value.optimizer === 'muon' &&
        N('muonNsSteps', {
          meta: 'Default 5 · Newton-Schulz iterations',
          onReset: onReset('muonNsSteps'),
          min: 1,
          max: 20,
          step: 1,
          value: value.muonNsSteps,
          disabled: lock,
          onChange: (raw) => onChange({ muonNsSteps: num(raw, 5) }),
        })}

      {N('batch', {
        meta: 'Default 1 (off) · 1–16',
        onReset: onReset('batch'),
        min: 1,
        max: 16,
        step: 1,
        value: value.batch,
        disabled: lock,
        onChange: (raw) => onChange({ batch: num(raw, 1) }),
        hint: t('trainingStudio.train.dit.batchHelp'),
      })}

      <div className="flex flex-col gap-1.5">
        {P('ckptSegments', 'Default Auto · Off, or 2–32 segments', {
          onReset: onReset('ckptSegments'),
        })}
        <StyledSelect
          accent="amber"
          value={value.ckptSegments}
          disabled={lock}
          onChange={(v) => onChange({ ckptSegments: v })}
          options={[
            { value: 1, label: t('trainingStudio.train.dit.ckptAuto') },
            { value: 0, label: t('trainingStudio.train.dit.ckptOff') },
            { value: 2, label: '2' },
            { value: 4, label: '4' },
            { value: 8, label: '8' },
            { value: 16, label: '16' },
          ]}
        />
        <span className="text-[11px] text-zinc-500">
          {t('trainingStudio.train.dit.ckptSegmentsHelp')}
        </span>
      </div>
    </>
  );
}
