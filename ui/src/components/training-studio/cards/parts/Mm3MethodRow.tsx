// Mm3MethodRow.tsx — the Mm3 card's adapter-method row and its knobs.
//
// Split out of `Mm3TrainCard.tsx`: the six method buttons, the PiSSA/rsLoRA/
// LoRA+ toggles underneath them, and the optimizer, flash-attention, training-
// precision and conditional LoKr/Muon fields beside them. The method itself and
// its reset stay in the card — they are the coupling rules (picking turns the
// whole LoRA family on, resetting puts the base method back) — so this part
// only reports a click and reads the two flags the card derived.
//
// None of DoRA/HiRA/LoHa/HRA has an MM3 measurement of its own yet: see each
// button's hover text. A run that picks one is refused by an older ace-train
// loudly rather than silently training plain LoRA.

import React from 'react';
import { useTranslation } from 'react-i18next';

import {
  ADAPTER_METHOD_KEYS as MM3_METHOD_KEYS,
  type AdapterMethod,
} from '@/components/training-studio/lib/adapterMethod';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';
import { INPUT } from '@/components/training-studio/lib/yue2CardUi';

/** Same shape as TrainDitForm's DitMethod / TrainLmForm's LmMethod (2026-09-05
 *  flag-contract parity). LoKr is its own type; DoRA/HiRA/LoHa/HRA are the
 *  LoRA type with one flag set. */
export type Mm3Method = AdapterMethod;

/** The method/optimizer fields this row reads; the rest is the card's form. */
type Mm3MethodFields = {
  adapterType: 'lora' | 'lokr';
  optimizer: 'muon' | 'adamw' | 'prodigy';
  trainPrecision: 'full' | 'fast' | 'fastest';
  attnBackend: 'exact' | 'flash';
  lokrFactor: number;
  muonLrScale: number;
  rslora: boolean;
  pissa: boolean;
  hotPizza: boolean;
  loraPlusRatio: number;
};

export type Mm3MethodRowProps = {
  form: Mm3MethodFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3MethodFields;
  method: Mm3Method;
  /** The base's method: the label resets to it. */
  baseMethod: Mm3Method;
  onPick: (m: Mm3Method) => void;
  onResetMethod: () => void;
  onResetPissa: () => void;
  onResetHotPizza: () => void;
  set: (key: keyof Mm3MethodFields, value: Mm3MethodFields[keyof Mm3MethodFields]) => void;
  setEdits: (
    value:
      Partial<Mm3MethodFields> | ((prev: Partial<Mm3MethodFields>) => Partial<Mm3MethodFields>),
  ) => void;
  reset: (key: keyof Mm3MethodFields) => void;
  flashSupported: boolean;
  flashCalibrated: boolean;
  attnEffective: 'exact' | 'flash';
  engineBackend: string | undefined;
};

export const Mm3MethodRow: React.FC<Mm3MethodRowProps> = ({
  form,
  base,
  method,
  baseMethod,
  onPick,
  onResetMethod,
  onResetPissa,
  onResetHotPizza,
  set,
  setEdits,
  reset,
  flashSupported,
  flashCalibrated,
  attnEffective,
  engineBackend,
}) => {
  const { t } = useTranslation();

  return (
    <>
      {/* ── Method row (2026-09-05) ───────────────────────────────
        Same shape as TrainDitForm's DitMethod / TrainLmForm's
        LmMethod: LoKr is its own type, DoRA/HiRA/LoHa/HRA are the
        LoRA type with one flag set, PiSSA/rsLoRA/LoRA+ sit
        underneath as checkboxes. None of the five new methods has
        an MM3-specific measurement — see each button's hover
        text — and --dora/--hira/--loha/--pissa/--hra are landing
        in the mm3-lm-train engine parser concurrently with this
        card, not before it: a run that picks one is refused by an
        older ace-train, loudly, rather than silently training
        plain LoRA. */}
      <div className="flex flex-col gap-1.5">
        <ParamLabel
          label={t('trainingStudio.mm3.adapterType', 'Adapter type')}
          info={t(
            'trainingStudio.mm3.adapterTypeHint',
            'LoRA is the default. LoKr trains a Kronecker pair per slot for a smaller file ' +
              "(about 528 MB at factor 6 against a rank-128 LoRA's 1.4 GB) — NOT YET " +
              'VALIDATED BY EAR. DoRA/HiRA/LoHa/HRA are new here 2026-09-05 (see each ' +
              "button's hover text); none has an MM3 measurement of its own yet.",
          )}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={method !== baseMethod ? onResetMethod : undefined}
        />
        <div className="flex flex-wrap items-center gap-1.5">
          {(['lokr', 'lora', 'dora', 'hira', 'loha', 'hra'] as Mm3Method[]).map((m) => {
            const active = method === m;
            return (
              <button
                key={m}
                type="button"
                onClick={() => onPick(m)}
                data-tooltip={t(`trainingStudio.mm3.${MM3_METHOD_KEYS[m].info}`)}
                className={`px-4 py-1.5 rounded-lg text-xs font-bold border transition-colors ${
                  active
                    ? 'text-amber-500 bg-amber-500/10 border-amber-500/30'
                    : 'text-zinc-500 border-zinc-300 dark:border-white/10 hover:text-zinc-700 dark:hover:text-zinc-300'
                }`}
              >
                {t(`trainingStudio.mm3.${MM3_METHOD_KEYS[m].label}`)}
              </button>
            );
          })}
        </div>
        {method !== 'lokr' && (
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-lg border border-zinc-200 dark:border-white/5 px-3 py-2 mt-1">
            <Toggle
              accent="amber"
              size="sm"
              checked={form.pissa && form.hotPizza}
              disabled={method !== 'lora'}
              onChange={(v) =>
                setEdits((prev) => ({
                  ...prev,
                  hotPizza: v,
                  ...(v ? { pissa: true } : {}),
                }))
              }
              defaultValue={base.pissa && base.hotPizza}
              onReset={onResetHotPizza}
              label={t('trainingStudio.mm3.hotPizza', 'HOT-PiZZA')}
              info={t('trainingStudio.mm3.hotPizzaInfo')}
            />
            <Toggle
              accent="amber"
              size="sm"
              checked={form.pissa}
              disabled={method !== 'lora'}
              onChange={(v) =>
                setEdits((prev) => ({
                  ...prev,
                  pissa: v,
                  ...(v ? {} : { hotPizza: false }),
                }))
              }
              defaultValue={base.pissa}
              onReset={onResetPissa}
              label={t('trainingStudio.mm3.pissa', 'PiSSA init')}
              info={t('trainingStudio.mm3.pissaInfo')}
            />
            <Toggle
              accent="amber"
              size="sm"
              checked={form.rslora}
              disabled={method === 'hra'}
              onChange={(v) => set('rslora', v)}
              defaultValue={base.rslora}
              onReset={() => reset('rslora')}
              label={t('trainingStudio.mm3.rslora', 'rsLoRA')}
              info={t('trainingStudio.mm3.rsloraInfo')}
            />
            <label className="flex items-center gap-2 text-xs text-zinc-700 dark:text-zinc-300">
              <ParamLabel
                label={t('trainingStudio.mm3.loraPlusRatio', 'LoRA+ ratio')}
                info={t('trainingStudio.mm3.loraPlusRatioInfo')}
                className="text-xs text-zinc-700 dark:text-zinc-300"
                onReset={
                  form.loraPlusRatio !== base.loraPlusRatio
                    ? () => reset('loraPlusRatio')
                    : undefined
                }
              />
              <input
                type="number"
                min={1}
                max={64}
                step={1}
                value={form.loraPlusRatio}
                onChange={(e) => set('loraPlusRatio', Math.max(1, Number(e.target.value) || 1))}
                className={`${INPUT} w-20`}
              />
            </label>
          </div>
        )}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <label className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.mm3.optimizer', 'Optimizer')}
            info={t(
              'trainingStudio.mm3.optimizerHint',
              'AdamW is the default and matches the published SimpleTuner recipe. ' +
                'Prodigy estimates its own step size, so the learning rate below becomes a ' +
                'schedule multiplier only. On album B it converged to 8.19e-5 against the ' +
                '8e-5 tuned by hand. It costs two extra state buffers (about +2.7 GB at rank ' +
                '128) and CANNOT resume, so it is unavailable when mid-training previews are ' +
                'on. Muon is NOT recommended: at an LR scale of 64 it produced an adapter ' +
                'that rendered digital silence, because that value was tuned on a different ' +
                'model.',
            )}
            className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
            onReset={form.optimizer !== base.optimizer ? () => reset('optimizer') : undefined}
          />
          <StyledSelect
            accent="amber"
            value={form.optimizer}
            onChange={(v) => set('optimizer', v)}
            options={[
              { value: 'prodigy', label: 'Prodigy (sets its own LR)' },
              { value: 'adamw', label: 'AdamW' },
              { value: 'muon', label: 'Muon' },
            ]}
            className="w-full"
          />
        </label>
        <Toggle
          accent="amber"
          className={`self-end pb-1${flashSupported ? '' : ' opacity-60'}`}
          checked={attnEffective === 'flash'}
          disabled={!flashSupported}
          onChange={(v) => set('attnBackend', v ? 'flash' : 'exact')}
          defaultValue={base.attnBackend === 'flash'}
          onReset={() => reset('attnBackend')}
          label={t('trainingStudio.mm3.attnBackend', 'Flash attention')}
          info={
            !flashSupported
              ? t(
                  'trainingStudio.mm3.attnBackendUnsupported',
                  'Unavailable on this build: the fused attention kernels exist for CUDA ' +
                    'only, and the trainer refuses to start on a {{backend}} engine rather ' +
                    'than run them on the CPU behind your back. Training runs in exact mode.',
                  { backend: engineBackend ?? 'non-CUDA' },
                )
              : flashCalibrated
                ? t(
                    'trainingStudio.mm3.attnBackendHelp',
                    'Fused attention kernels — see the VRAM estimate above for the measured saving.',
                  )
                : t(
                    'trainingStudio.mm3.attnBackendHelpPending',
                    'Fused attention kernels, once mm3-lm-train gains --attn (landing ' +
                      'concurrently). VRAM saving not yet measured — the estimate above stands ' +
                      "in with exact mode's number until it is.",
                  )
          }
        />
        <label className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.mm3.trainPrecision', 'Training precision')}
            meta={t('trainingStudio.mm3.trainPrecisionMeta', 'default Fastest')}
            info={t(
              'trainingStudio.mm3.trainPrecisionInfo',
              'How exactly the trainer does its arithmetic. Full keeps every matrix product in ' +
                "FP32. Fast runs the frozen base weights' products in BF16 on the tensor cores: " +
                'about 1.8x per step on an RTX 5090. Fastest also runs flash attention in BF16: ' +
                'about 2.6x per step. Fast and Fastest add about 0.4 GB of peak VRAM on a quantized base, for a BF16 copy of one layer at a time; the estimate includes it. The faster choices ' +
                'change the trained weights slightly; matched adapters showed no audible loss ' +
                'in an ear test, so Fastest is the default. Its gradients are too coarse for ' +
                "the trainer's finite-difference check, though they match Full within 0.15%. Fastest only " +
                'changes attention when Flash attention is on; otherwise it trains as Fast. ' +
                'Needs a CUDA card; on cards older than the RTX 30 series, Fastest keeps the default ' +
                'attention precision.',
            )}
            className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
            onReset={
              form.trainPrecision !== base.trainPrecision
                ? () => reset('trainPrecision')
                : undefined
            }
          />
          <StyledSelect
            accent="amber"
            value={form.trainPrecision}
            onChange={(v) => set('trainPrecision', v)}
            options={[
              {
                value: 'full',
                label: t('trainingStudio.mm3.trainPrecisionFull', 'Full (FP32)'),
              },
              {
                value: 'fast',
                label: t('trainingStudio.mm3.trainPrecisionFast', 'Fast (BF16 matmuls)'),
                hint: t('trainingStudio.mm3.trainPrecisionFastHint', 'About 1.8x per step'),
              },
              {
                value: 'fastest',
                label: t(
                  'trainingStudio.mm3.trainPrecisionFastest',
                  'Fastest (BF16 matmuls + attention, default)',
                ),
                hint: t('trainingStudio.mm3.trainPrecisionFastestHint', 'About 2.6x per step'),
              },
            ]}
            className="w-full"
          />
        </label>
        {form.adapterType === 'lokr' && (
          <NumField
            label={t('trainingStudio.mm3.lokrFactor', 'LoKr factor')}
            value={form.lokrFactor}
            onChange={(v) => set('lokrFactor', v)}
            defaultValue={base.lokrFactor}
            onReset={() => reset('lokrFactor')}
            info={
              t(
                'trainingStudio.mm3.lokrFactorHint',
                '6 gives ~528 MB and 264M parameters. Higher is smaller and less capable: ' +
                  '8 -> 274 MB, 16 -> 109 MB.',
              ) as string
            }
          />
        )}
        {form.optimizer === 'muon' && (
          <NumField
            label={t('trainingStudio.mm3.muonLrScale', 'Muon LR scale')}
            value={form.muonLrScale}
            onChange={(v) => set('muonLrScale', v)}
            defaultValue={base.muonLrScale}
            onReset={() => reset('muonLrScale')}
            info={
              t(
                'trainingStudio.mm3.muonLrScaleHint',
                '64 was measured on the ACE planner LM and is not a tuned optimum here: ' +
                  'on MiniMax-Music3 at rank 64 it renders digital silence. Muon on this ' +
                  'model is an untuned experiment, so raise or lower this and listen before ' +
                  'trusting a run.',
              ) as string
            }
          />
        )}
      </div>
    </>
  );
};
