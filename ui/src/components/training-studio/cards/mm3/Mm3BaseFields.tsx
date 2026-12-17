// Mm3BaseFields.tsx — the MM3 card's base-precision picker and the VRAM verdict
// beside it, plus the two evaluation knobs that make a held-out target possible.
//
// Split out of `Mm3TrainCard.tsx`. The estimate is for the CURRENT form, not the
// defaults: rank is the biggest single term after the base itself, so a number
// pinned to the defaults would be wrong for exactly the users who need it most.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';
import { estimateMm3PeakMb } from '@/services/trainingApi';
import type { Mm3Status } from '@/services/training/mm3-types';
import { formatDecimal } from '@/utils/format/format';

/** The base/evaluation fields this part reads; the rest of the form stays in the card. */
export type Mm3BaseFields = {
  basePrecision: string;
  holdout: number;
  evalEvery: number;
  /** Only read to size the estimate. */
  rank: number;
  maxFrames: number;
  optimizer: 'muon' | 'adamw' | 'prodigy';
  cropAnchor: 'song' | 'zero';
  prefixFrames: number;
  trainPrecision: 'full' | 'fast' | 'fastest';
};

type Mm3BaseFieldsProps = {
  form: Mm3BaseFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3BaseFields;
  set: (key: keyof Mm3BaseFields, value: Mm3BaseFields[keyof Mm3BaseFields]) => void;
  reset: (key: keyof Mm3BaseFields) => void;
  status: Mm3Status | null;
  /** What will actually run, which is what the estimate must show. */
  attnEffective: 'exact' | 'flash';
  /** Whether flash mode's coefficients are measured; false adds the caveat. */
  flashCalibrated: boolean;
};

export const Mm3BaseFields: React.FC<Mm3BaseFieldsProps> = ({
  form,
  base,
  set,
  reset,
  status,
  attnEffective,
  flashCalibrated,
}) => {
  const { t } = useTranslation();

  const chosen = status?.bases?.find((b) => b.id === form.basePrecision);
  // Peak VRAM for the CURRENT form, not for the defaults.
  const peak = (() => {
    if (!status?.vramModel || !chosen) return null;
    const mb =
      estimateMm3PeakMb(
        chosen.bytes,
        form.rank,
        form.maxFrames,
        status.vramModel,
        form.optimizer,
        form.cropAnchor === 'song' ? form.prefixFrames : 0,
        256,
        attnEffective,
      ) +
      (chosen.extraMb || 0) +
      (form.trainPrecision !== 'full' && chosen.id !== 'bf16'
        ? (status.vramModel.bf16StageMb ?? 0)
        : 0);
    // Flash mode's own coefficients are not measured yet (MM3_VRAM_MODEL.flash
    // is null server-side), so the number above is silently standing in for
    // exact mode's — say so rather than presenting it as a proven saving.
    const flashCaveat =
      attnEffective === 'flash' && !flashCalibrated
        ? ` (${t('trainingStudio.mm3.flashVramPending', 'flash: estimate pending measurement')})`
        : '';
    const total = status.gpuTotalMb || 0;
    const gb = (mb / 1024).toFixed(1);
    // 0 means the engine could not be read, NOT a card with no memory. Show the
    // estimate without a verdict rather than inventing a scary one.
    if (total <= 0) {
      return {
        text: t('trainingStudio.mm3.peakUnknown', { gb }) + flashCaveat,
        tone: 'text-zinc-500',
      };
    }
    const totalGb = (total / 1024).toFixed(1);
    if (mb + 1536 <= total) {
      return {
        text: t('trainingStudio.mm3.peakFits', { gb, totalGb }) + flashCaveat,
        tone: 'text-emerald-500',
      };
    }
    if (mb <= total) {
      // Fits on paper, with nothing left for the desktop. This is the state that
      // produced 12-14 s/step instead of 3.7 in the f16 A/B, so it is a warning
      // rather than an error.
      return {
        text: t('trainingStudio.mm3.peakTight', { gb, totalGb }) + flashCaveat,
        tone: 'text-amber-500',
      };
    }
    // "Pick a smaller base" is bad advice when the server already established
    // that nothing in the catalogue fits at any rank on the ladder.
    if (status.recommended?.overBudget) {
      return {
        text: t('trainingStudio.mm3.peakNoFit', { gb, totalGb }) + flashCaveat,
        tone: 'text-rose-500',
      };
    }
    return {
      text: t('trainingStudio.mm3.peakOver', { gb, totalGb }) + flashCaveat,
      tone: 'text-rose-500',
    };
  })();

  return (
    <div className="grid grid-cols-2 gap-3">
      <label className="flex flex-col gap-1">
        <ParamLabel
          label={t('trainingStudio.mm3.base', 'Base precision')}
          info={
            chosen?.quality === 'poor'
              ? t(
                  'trainingStudio.mm3.basePoor',
                  'This base is too lossy to train against: measured +14% on the first-step loss ' +
                    'and roughly double the gradient norm, i.e. the quantizer injects more error ' +
                    'than the adapter is being asked to learn. Prefer the smallest base marked ' +
                    'good or better that fits.',
                )
              : t(
                  'trainingStudio.mm3.baseHint',
                  'Every base trains the same way — the frozen weights are dequantized in-graph, ' +
                    'so only VRAM and fidelity change, and step time barely moves (within ~5% ' +
                    'across the whole range). Pick the smallest one that comfortably fits your ' +
                    'card, then spend what is left on LoRA rank.',
                )
          }
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
        />
        <StyledSelect
          accent="amber"
          value={form.basePrecision}
          onChange={(v) => set('basePrecision', v)}
          options={(status?.bases ?? []).map((b) => ({
            value: b.id,
            label:
              `${b.id} — ${formatDecimal(b.bytes / 1073741824, 1)} GB` +
              `${b.quality === 'poor' ? ' (not recommended)' : ''}` +
              `${b.id === status?.recommended?.base ? ' ✓' : ''}`,
          }))}
          className="w-full"
        />
        {peak && <span className={`text-[10px] leading-snug ${peak.tone}`}>{peak.text}</span>}
      </label>
      <NumField
        label={t('trainingStudio.mm3.holdout', 'Hold-out fraction')}
        value={form.holdout}
        onChange={(v) => set('holdout', v)}
        step={0.05}
        defaultValue={base.holdout}
        onReset={() => reset('holdout')}
        info={
          t(
            'trainingStudio.mm3.holdoutHint',
            '0 disables evaluation — the training loss then cannot tell learning from ' +
              'memorising. Ignored below 6 songs.',
          ) as string
        }
      />
      <NumField
        label={t('trainingStudio.mm3.evalEvery', 'Evaluate every')}
        value={form.evalEvery}
        onChange={(v) => set('evalEvery', v)}
        step={25}
        defaultValue={base.evalEvery}
        onReset={() => reset('evalEvery')}
        info={
          t(
            'trainingStudio.mm3.evalEveryHint',
            'Steps between held-out evaluations. 0 = off. This is also the finest ' +
              'grain a held-out target can stop on.',
          ) as string
        }
      />
    </div>
  );
};
