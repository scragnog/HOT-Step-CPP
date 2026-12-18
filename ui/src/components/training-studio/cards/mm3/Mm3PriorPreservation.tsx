// Mm3PriorPreservation.tsx — the MM3 card's regularisation corpus.
//
// Split out of `Mm3TrainCard.tsx`: the corpus picker and its two rates, plus the
// dilution note that tells the user what spending steps elsewhere costs them.
//
// Spends some steps on an UNRELATED dataset, scored against what the base model
// itself predicted there rather than against that music. The adapter is then
// penalised for changing its mind about material that has nothing to do with
// the artist, which is the only thing in the objective that separates "learned
// the voice" from "rewrote the planner".

import React from 'react';
import { useTranslation } from 'react-i18next';
import { ShieldCheck } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';

/** One dataset that could supply the prior-preservation steps. */
type Mm3RegCandidate = { id: string; name: string; songs: number };

/** The prior fields this part reads; the rest of the form stays in the card. */
type Mm3PriorFields = {
  regDatasetId: string;
  regEvery: number;
  regTopK: number;
  steps: number;
};

export type Mm3PriorPreservationProps = {
  form: Mm3PriorFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3PriorFields;
  set: (key: keyof Mm3PriorFields, value: Mm3PriorFields[keyof Mm3PriorFields]) => void;
  reset: (key: keyof Mm3PriorFields) => void;
  /** Datasets with codes that are not this one; empty turns the feature off. */
  candidates: Mm3RegCandidate[];
};

export const Mm3PriorPreservation: React.FC<Mm3PriorPreservationProps> = ({
  form,
  base,
  set,
  reset,
  candidates,
}) => {
  const { t } = useTranslation();

  return (
    <div className="mt-3 rounded-lg border border-zinc-200 dark:border-white/10 p-3">
      <div className="flex items-center gap-2">
        <ShieldCheck size={13} className="text-amber-500" />
        <span className="text-xs font-semibold text-zinc-800 dark:text-zinc-200">
          {t('trainingStudio.mm3.regTitle', 'Prior preservation')}
        </span>
      </div>
      <p className="text-[10px] text-zinc-500 leading-snug mt-1">
        {t(
          'trainingStudio.mm3.regBlurb',
          'Spends some steps on an UNRELATED dataset, scored against what the base model ' +
            'itself predicted there rather than against that music. The adapter is then ' +
            'penalised for changing its mind about material that has nothing to do with the ' +
            'artist, which is the only thing in the objective that separates "learned the ' +
            'voice" from "rewrote the planner". Leave the corpus unset to turn it off.',
        )}
      </p>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-2">
        <label className="flex flex-col gap-1 md:col-span-1">
          <ParamLabel
            label={t('trainingStudio.mm3.regDataset', 'Corpus')}
            info={
              candidates.length === 0
                ? t(
                    'trainingStudio.mm3.regNone',
                    'No other dataset has RVQ codes yet — a regularisation corpus needs exactly ' +
                      'what a training corpus needs. Run the codes export on one.',
                  )
                : t(
                    'trainingStudio.mm3.regDatasetHint',
                    'Which unrelated dataset supplies the prior-preservation steps. Pick something ' +
                      'with nothing in common with this artist. Its lyrics may be empty; only its ' +
                      'captions and codes are used.',
                  )
            }
            className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          />
          <StyledSelect
            accent="amber"
            value={form.regDatasetId}
            onChange={(v) => set('regDatasetId', v)}
            options={[
              { value: '', label: t('trainingStudio.mm3.regOff', 'Off') },
              ...candidates.map((d) => ({
                value: d.id,
                label: `${d.name} (${d.songs})`,
              })),
            ]}
            className="w-full"
          />
        </label>
        <NumField
          label={t('trainingStudio.mm3.regEvery', 'Every N steps')}
          value={form.regEvery}
          onChange={(v) => set('regEvery', v)}
          defaultValue={base.regEvery}
          onReset={() => reset('regEvery')}
          info={
            t(
              'trainingStudio.mm3.regEveryHint',
              '3 = one prior step per two style steps',
            ) as string
          }
        />
        <NumField
          label={t('trainingStudio.mm3.regTopK', 'Classes kept')}
          value={form.regTopK}
          onChange={(v) => set('regTopK', v)}
          step={64}
          defaultValue={base.regTopK}
          onReset={() => reset('regTopK')}
          info={
            t(
              'trainingStudio.mm3.regTopKHint',
              'Coverage: 64 = 90%, 128 = 94%, 256 = 97%',
            ) as string
          }
        />
      </div>
      {form.regDatasetId && (
        <div className="mt-2 text-[10px] text-amber-600/90 dark:text-amber-400/90 leading-snug">
          {t(
            'trainingStudio.mm3.regDilution',
            'This dilutes style exposure: at every {{n}} steps only {{s}} of your {{total}} ' +
              'steps train on the artist. Raise Steps to about {{want}} to keep the same ' +
              'exposure as running without it.',
            {
              n: form.regEvery,
              s: form.steps - Math.floor(form.steps / Math.max(2, form.regEvery)),
              total: form.steps,
              want: Math.round(form.steps / (1 - 1 / Math.max(2, form.regEvery))),
            },
          )}
        </div>
      )}
    </div>
  );
};
