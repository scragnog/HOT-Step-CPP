// Mm3StoppingFields.tsx — how the MM3 run decides it is done.
//
// Split out of `Mm3TrainCard.tsx`: the "Train until" choice, the step field and
// the target-loss pair. Two ways to answer "when is this run done": a step
// count, or a loss to reach. The step field never goes away, because in loss
// mode it is the CAP — a target that is never met still has to end the run
// somewhere.
//
// The card owns `set`/`reset`, so this part reports edits and reads the derived
// form; it never writes the server defaults, because `reset` deletes the
// override and the base is re-derived every render.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';

/** The stopping fields this part reads; the rest of the form stays in the card. */
export type Mm3StoppingFields = {
  stopMode: 'steps' | 'loss';
  steps: number;
  targetLoss: number;
  targetLossMetric: 'train' | 'eval';
  targetLossEpochs: number;
  evalEvery: number;
  holdout: number;
};

type Mm3StoppingFieldsProps = {
  form: Mm3StoppingFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3StoppingFields;
  set: (key: keyof Mm3StoppingFields, value: Mm3StoppingFields[keyof Mm3StoppingFields]) => void;
  reset: (key: keyof Mm3StoppingFields) => void;
  /** Songs in the codes cache: one note about how a whole pass is counted. */
  songCount: number;
};

export const Mm3StoppingFields: React.FC<Mm3StoppingFieldsProps> = ({
  form,
  base,
  set,
  reset,
  songCount,
}) => {
  const { t } = useTranslation();

  return (
    <>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-3">
        <label className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.mm3.stopMode', 'Train until')}
            info={t(
              'trainingStudio.mm3.stopModeInfo',
              'Whether the run ends on a fixed step count, or as soon as a target loss is ' +
                'reached. In target-loss mode the step count below still caps the run, so a ' +
                'target that never arrives still ends somewhere.',
            )}
            className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
            onReset={form.stopMode !== base.stopMode ? () => reset('stopMode') : undefined}
          />
          <StyledSelect
            accent="amber"
            value={form.stopMode}
            onChange={(v) => set('stopMode', v)}
            options={[
              { value: 'steps', label: t('trainingStudio.mm3.stopSteps', 'Step count') },
              { value: 'loss', label: t('trainingStudio.mm3.stopLoss', 'Target loss') },
            ]}
            className="w-full"
          />
        </label>
        <NumField
          label={
            form.stopMode === 'loss'
              ? t('trainingStudio.mm3.maxSteps', 'Max steps')
              : t('trainingStudio.mm3.steps', 'Steps')
          }
          value={form.steps}
          onChange={(v) => set('steps', v)}
          defaultValue={base.steps}
          onReset={() => reset('steps')}
          meta={t('trainingStudio.mm3.stepsMeta', 'default 500')}
          info={
            form.stopMode === 'loss'
              ? t(
                  'trainingStudio.mm3.maxStepsHint',
                  'The cap. If the target never arrives, the run ends here.',
                )
              : t(
                  'trainingStudio.mm3.stepsInfo',
                  'How many training steps to run. Higher lets the adapter learn more but takes ' +
                    'longer and risks overfitting a small dataset; lower is faster but may undercook ' +
                    'the likeness.',
                )
          }
        />
        {form.stopMode === 'loss' && (
          <>
            <NumField
              label={t('trainingStudio.mm3.targetLoss', 'Target loss')}
              value={form.targetLoss}
              onChange={(v) => set('targetLoss', v)}
              step={0.05}
              defaultValue={base.targetLoss}
              onReset={() => reset('targetLoss')}
              info={t(
                'trainingStudio.mm3.targetLossHint',
                'Stops as soon as the loss reaches this. Down is NOT automatically ' +
                  'better: under ~0.05 training loss the runs that got there had ' +
                  'memorised the songs.',
              )}
            />
            <label className="flex flex-col gap-1">
              <ParamLabel
                label={t('trainingStudio.mm3.targetLossMetric', 'Measured on')}
                info={
                  form.targetLossMetric === 'eval'
                    ? t(
                        'trainingStudio.mm3.metricEvalHint',
                        'The number that says the adapter GENERALISES rather than memorised. ' +
                          'It only lands on evaluation steps, so with Evaluate every set at ' +
                          '{{n}} it can only fire every {{n}} steps — lower that first, and ' +
                          'keep a hold-out fraction above 0.',
                        { n: form.evalEvery },
                      )
                    : t(
                        'trainingStudio.mm3.metricTrainHint',
                        'The mean of the last {{n}} full passes over the dataset, because one ' +
                          'step is one crop of one song and swings more than the whole run ' +
                          'does. Whole passes, not a step count: a window that is not a ' +
                          'multiple of your {{songs}} songs weighs some tracks more than ' +
                          'others. Available on every run, but it cannot tell learning from ' +
                          'memorising.',
                        { n: form.targetLossEpochs, songs: songCount },
                      )
                }
                className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
                onReset={
                  form.targetLossMetric !== base.targetLossMetric
                    ? () => reset('targetLossMetric')
                    : undefined
                }
              />
              <StyledSelect
                accent="amber"
                value={form.targetLossMetric}
                onChange={(v) => set('targetLossMetric', v)}
                options={[
                  {
                    value: 'train',
                    label: t('trainingStudio.mm3.metricTrain', 'Training loss (trailing mean)'),
                  },
                  {
                    value: 'eval',
                    label: t('trainingStudio.mm3.metricEval', 'Held-out loss'),
                  },
                ]}
                className="w-full"
              />
            </label>
          </>
        )}
      </div>
      {form.stopMode === 'loss' &&
        form.targetLossMetric === 'eval' &&
        (form.holdout <= 0 || form.evalEvery <= 0) && (
          <div className="flex items-start gap-2 text-[11px] text-amber-600 dark:text-amber-400 mb-3">
            <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
            <span>
              {t(
                'trainingStudio.mm3.targetNeedsEval',
                'Targeting the held-out loss needs a hold-out fraction above 0 and Evaluate ' +
                  'every above 0 — both are in Advanced. The run will be refused otherwise.',
              )}
            </span>
          </div>
        )}
    </>
  );
};
