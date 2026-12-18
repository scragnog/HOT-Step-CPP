import React from 'react';
import { Toggle } from '@/components/shared/controls/Toggle';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { FIELD } from '@/components/shared/layout/formField';
import { clamp01 } from '@/utils/format/clamp';
import { useLmForm } from './lmFormContext';

export const LmSoftPromptFields: React.FC = () => {
  const { P, N, value, onChange, lock, D, onReset, t, num } = useLmForm();
  return (
    <>
      {/* ── Soft prompt + parameterization (2026-09-04) ──────────────────
          A named artist token adds k learned embedding vectors behind a
          placeholder in every caption; a prefix adds n K/V columns per
          layer. Both train alongside the LoRA and live in the same adapter
          file; the engine applies them automatically at generation. The
          soft prompt learns ~50x faster than the LoRA, so the 1.5 target
          loss fires early — 0 (no auto-stop) is the honest setting here. */}
      {value.adapterType === 'lora' && (
        <div className="flex flex-col gap-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2.5">
          <span className="text-[11px] uppercase tracking-wide text-zinc-500">
            {t('trainingStudio.train.softPromptGroup')}
          </span>
          <Toggle
            accent="amber"
            checked={value.artistTokenOn}
            disabled={lock}
            onChange={(v) => onChange({ artistTokenOn: v })}
            label={t('trainingStudio.train.artistTokenOn')}
            info={t('trainingStudio.train.artistTokenOnInfo')}
            meta="Default on"
            defaultValue={D.artistTokenOn}
          />
          <label className="flex flex-col gap-1.5">
            {P('artistToken', 'Blank = the adapter name · letters, digits, _ -', {
              onReset:
                !lock && value.artistTokenOn && value.artistToken !== D.artistToken
                  ? () => onChange({ artistToken: D.artistToken })
                  : undefined,
            })}
            <input
              type="text"
              maxLength={64}
              placeholder={
                value.adapterName.replace(/[^A-Za-z0-9_-]/g, '') || 'same as the adapter name'
              }
              value={value.artistToken}
              disabled={lock || !value.artistTokenOn}
              onChange={(e) =>
                onChange({ artistToken: e.target.value.replace(/[^A-Za-z0-9_-]/g, '') })
              }
              className={FIELD}
            />
          </label>
          <div className="grid grid-cols-3 gap-2">
            {N('artistTokenK', {
              meta: 'Default 32 · 1–256',
              onReset: value.artistTokenOn ? onReset('artistTokenK') : undefined,
              min: 1,
              max: 256,
              step: 1,
              value: value.artistTokenK,
              disabled: lock || !value.artistTokenOn,
              onChange: (raw) => onChange({ artistTokenK: num(raw, 32) }),
            })}
            {N('artistTokenLr', {
              meta: 'Default 0.005',
              onReset: value.artistTokenOn ? onReset('artistTokenLr') : undefined,
              min: 0,
              max: 1,
              step: 0.0005,
              value: value.artistTokenLr,
              disabled: lock || !value.artistTokenOn,
              onChange: (raw) => onChange({ artistTokenLr: num(raw, 0.005) }),
            })}
            {N('prefixN', {
              meta: 'Default 8 · 0 = off · 0–64',
              onReset: onReset('prefixN'),
              min: 0,
              max: 64,
              step: 1,
              value: value.prefixN,
              disabled: lock,
              onChange: (raw) => onChange({ prefixN: num(raw, 0) }),
            })}
          </div>
          <span className="text-[11px] text-zinc-500">
            {t('trainingStudio.train.softPromptGroupHelp')}
          </span>
        </div>
      )}

      {/* ── Caption dropout + prior preservation (2026-09-02) ───────────
          Ported from the MM3 LM trainer's two levers — see
          docs/plans/lm-attr-probe/HANDOFF.md. Both default ON since
          2026-09-03 (measured best recipe, RESULTS.md §6-7); not yet
          validated by ear. */}
      <div className="flex flex-col gap-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2.5">
        {N('captionDropout', {
          meta: 'Default 30% · 0–100 · 0 = off',
          onReset: onReset('captionDropout'),
          min: 0,
          max: 100,
          step: 1,
          value: Math.round(value.captionDropout * 100),
          disabled: lock,
          onChange: (raw) => onChange({ captionDropout: clamp01(num(raw, 0) / 100) }),
        })}
        <Toggle
          accent="amber"
          checked={value.regEvery > 0}
          disabled={lock}
          onChange={(v) => onChange({ regEvery: v ? 3 : 0 })}
          label={t('trainingStudio.train.priorPreservation')}
          info={t('trainingStudio.train.priorPreservationInfo')}
          meta="Default off · every 3rd step when on"
          className="mt-1"
          defaultValue={D.regEvery > 0}
        />
        {value.regEvery > 0 && (
          <div className="grid grid-cols-2 gap-3 pl-6">
            {N('regEvery', {
              meta: 'Default 3 · every Nth step, min 2',
              onReset: onReset('regEvery'),
              min: 2,
              max: 50,
              step: 1,
              value: value.regEvery,
              disabled: lock,
              onChange: (raw) => onChange({ regEvery: Math.max(2, num(raw, 3)) }),
            })}
            {N('regTopk', {
              meta: 'Default 64 · 1–256',
              onReset: onReset('regTopk'),
              min: 1,
              max: 256,
              step: 1,
              value: value.regTopk,
              disabled: lock,
              onChange: (raw) => onChange({ regTopk: num(raw, 64) }),
            })}
            <label className="flex flex-col gap-1.5 col-span-2">
              {P('regTeacher', 'Default cached', { onReset: onReset('regTeacher') })}
              <StyledSelect
                accent="amber"
                value={value.regTeacher}
                disabled={lock}
                onChange={(v) => onChange({ regTeacher: v as 'cached' | 'live' })}
                options={[
                  { value: 'cached', label: t('trainingStudio.train.regTeacherCached') },
                  { value: 'live', label: t('trainingStudio.train.regTeacherLive') },
                ]}
              />
            </label>
          </div>
        )}
      </div>

      {/* ── Attention backend (2026-09-02) ───────────────────────────────
          The DiT's flash-attention port to train-lm. Unlike the DiT's
          checkbox, this ships OFF: it is new and unvalidated by ear on the
          LM. Disabled when a nonzero attnHeadBlock is in effect — flash has
          no S² term for head-blocking to cut, and the server 400s the pair. */}
      <div className="flex flex-col gap-1.5 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2.5">
        <Toggle
          accent="amber"
          checked={value.attnBackend === 'flash'}
          disabled={lock || value.attnHeadBlock > 0}
          onChange={(v) => onChange({ attnBackend: v ? 'flash' : 'exact' })}
          label={t('trainingStudio.train.lm.attnBackend')}
          info={t('trainingStudio.train.lm.attnBackendInfo')}
          meta="Default on · untick for the exact graph (bit-identical to older runs)"
          defaultValue={D.attnBackend === 'flash'}
        />
        <span className="text-[11px] text-zinc-500 pl-6">
          {t('trainingStudio.train.lm.attnBackendHelp')}
        </span>
        {value.attnHeadBlock > 0 && (
          <span className="text-[11px] text-amber-500 pl-6">
            {t('trainingStudio.train.lm.attnBackendHeadBlockHint')}
          </span>
        )}
      </div>

    </>
  );
};
