// Mm3AdvancedFields.tsx — the MM3 card's Advanced drawer: the seven numeric
// knobs, the adapter-method row and the soft prompt.
//
// Split out of `Mm3TrainCard.tsx`, which owns the drawer's open state. The
// method and soft-prompt bodies were already their own parts; this file is where
// the card hands both the form, so the drawer is one unit again.
//
// Note the dataset-wide caption box that lived here until 2026-09-09 is gone on
// purpose: one caption for every track replaced the per-track .mm3.txt captions
// the renders use, and adapters trained that way did not end songs (album B 0/6
// vs 4/6).

import React from 'react';
import { useTranslation } from 'react-i18next';

import type { PersistedForm } from '@/hooks/usePersistedForm';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';
import { Mm3MethodRow, type Mm3Method } from '../parts/Mm3MethodRow';
import { Mm3SoftPrompt } from '../parts/Mm3SoftPrompt';
import type { FormState } from './mm3FormState';

export type Mm3AdvancedFieldsProps = {
  form: FormState;
  /** The server-derived defaults the reset icons compare against. */
  base: FormState;
  set: <K extends keyof FormState>(key: K, value: FormState[K]) => void;
  reset: <K extends keyof FormState>(key: K) => void;
  setEdits: PersistedForm<FormState>['setEdits'];
  method: Mm3Method;
  /** The base's method: the row's label resets to it. */
  baseMethod: Mm3Method;
  onPick: (m: Mm3Method) => void;
  onResetMethod: () => void;
  onResetPissa: () => void;
  onResetHotPizza: () => void;
  flashSupported: boolean;
  flashCalibrated: boolean;
  attnEffective: 'exact' | 'flash';
  engineBackend: string | undefined;
};

export const Mm3AdvancedFields: React.FC<Mm3AdvancedFieldsProps> = ({
  form,
  base,
  set,
  reset,
  setEdits,
  method,
  baseMethod,
  onPick,
  onResetMethod,
  onResetPissa,
  onResetHotPizza,
  flashSupported,
  flashCalibrated,
  attnEffective,
  engineBackend,
}) => {
  const { t } = useTranslation();

  return (
    <>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <NumField
          label={t('trainingStudio.mm3.alpha', 'Alpha')}
          value={form.alpha}
          onChange={(v) => set('alpha', v)}
          defaultValue={base.alpha}
          onReset={() => reset('alpha')}
          meta={t('trainingStudio.mm3.alphaMeta', 'default 128')}
          info={t(
            'trainingStudio.mm3.alphaInfo',
            "Scales how strongly the LoRA's learned update is applied on top of the frozen " +
              'weights. Usually left equal to rank; raising it relative to rank strengthens ' +
              "the adapter's effect, lowering it softens it.",
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.lr', 'Learning rate')}
          value={form.lr}
          onChange={(v) => set('lr', v)}
          step={1e-5}
          defaultValue={base.lr}
          onReset={() => reset('lr')}
          meta={t('trainingStudio.mm3.lrMeta', 'default 8e-5')}
          info={t(
            'trainingStudio.mm3.lrInfo',
            "How fast the adapter's weights move each step. Higher can learn faster but risks " +
              'instability or overfitting; lower is safer but slower. Under the Prodigy ' +
              'optimizer this becomes a schedule multiplier only — Prodigy picks its own ' +
              'effective step size.',
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.gradAccum', 'Grad accum')}
          value={form.gradAccum}
          onChange={(v) => set('gradAccum', v)}
          defaultValue={base.gradAccum}
          onReset={() => reset('gradAccum')}
          meta={t('trainingStudio.mm3.gradAccumMeta', 'default 1')}
          info={t(
            'trainingStudio.mm3.gradAccumInfo',
            'Number of steps whose gradients are summed before the weights update once, ' +
              'simulating a larger batch without more VRAM. Raising it smooths the gradient ' +
              'estimate at the cost of a slower wall-clock per effective step; 1 = no ' +
              'accumulation.',
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.seed', 'Seed')}
          value={form.seed}
          onChange={(v) => set('seed', v)}
          defaultValue={base.seed}
          onReset={() => reset('seed')}
          meta={t('trainingStudio.mm3.seedMeta', 'default 42')}
          info={t(
            'trainingStudio.mm3.seedInfo',
            'The random seed for crop order and initialisation. Changing it gives a different ' +
              'run outcome for otherwise-identical settings; keeping it fixed makes two runs ' +
              'comparable.',
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.warmup', 'Warmup steps')}
          value={form.warmup}
          onChange={(v) => set('warmup', v)}
          step={5}
          min={0}
          defaultValue={base.warmup}
          onReset={() => reset('warmup')}
          meta={t('trainingStudio.mm3.warmupMeta', 'default 25')}
          info={t(
            'trainingStudio.mm3.warmupInfo',
            'Steps over which the learning rate ramps up from zero to its peak before the ' +
              'decay begins. Step 1 still runs at a rate of 0.',
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.lrEndFrac', 'LR end fraction')}
          value={form.lrEndFrac}
          onChange={(v) => set('lrEndFrac', v)}
          step={0.001}
          min={0}
          max={1}
          defaultValue={base.lrEndFrac}
          onReset={() => reset('lrEndFrac')}
          meta={t('trainingStudio.mm3.lrEndFracMeta', 'default 0.005')}
          info={t(
            'trainingStudio.mm3.lrEndFracInfo',
            'Where the learning-rate decay ends, as a fraction of the peak rate. 1 holds the ' +
              'rate flat after warmup; 0 decays to nothing at the last step.',
          )}
        />
        <NumField
          label={t('trainingStudio.mm3.lyricsDropout', 'Lyric dropout')}
          value={form.lyricsDropout}
          onChange={(v) => set('lyricsDropout', v)}
          step={0.05}
          min={0}
          max={1}
          defaultValue={base.lyricsDropout}
          onReset={() => reset('lyricsDropout')}
          meta={t('trainingStudio.mm3.lyricsDropoutMeta', 'default 0')}
          info={t(
            'trainingStudio.mm3.lyricsDropoutInfo',
            'Share of steps trained with the lyrics removed and the caption kept, so the adapter ' +
              'does not depend on lyrics being present. 0 trains on the lyrics every step.',
          )}
        />
      </div>
      <Mm3MethodRow
        method={method}
        baseMethod={baseMethod}
        onPick={onPick}
        onResetMethod={onResetMethod}
        form={form}
        base={base}
        set={set}
        setEdits={setEdits}
        reset={reset}
        onResetPissa={onResetPissa}
        onResetHotPizza={onResetHotPizza}
        flashSupported={flashSupported}
        flashCalibrated={flashCalibrated}
        attnEffective={attnEffective}
        engineBackend={engineBackend}
      />
      {/* ── Soft prompt (2026-09-05) ──────────────────────────────────────
        A trainable token + a trainable K/V prefix, both new to MM3 (the
        mm3-lm-train ENGINE parser already accepts --artist-token/-k/-lr;
        --prefix-n is landing concurrently with this card). Kept visually
        separate from "History before crop" below, which is a DIFFERENT, FROZEN
        prefix baked from real audio (train/mm3-lm-kvprefix.h) — the two are not
        the same knob and must not be confused. */}
      <Mm3SoftPrompt form={form} base={base} set={set} reset={reset} setEdits={setEdits} />
    </>
  );
};
