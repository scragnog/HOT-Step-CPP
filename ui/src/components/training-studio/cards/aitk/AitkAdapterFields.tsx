// AitkAdapterFields.tsx — the update count, checkpoint cadence, seed, adapter
// rank/alpha fields and the effective-scale and adapter-size hints.

import type { Dispatch, ReactElement, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { formatDecimal } from '@/utils/format/format';
import { formatMB, yue2AdapterHalfBytes } from '@/utils/training/yue2AdapterSize';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { effectiveScale } from '../yue2AitkModel';

export function AitkAdapterFields({
  form,
  setForm,
  set,
  field,
  fieldLocked,
  input,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  set: <K extends keyof Yue2JointTrainRequest>(
    key: K,
    value: Yue2JointTrainRequest[K],
  ) => void;
  field: (
    label: string,
    key: string,
    type?: string,
    source?: unknown,
    update?: (value: string) => void,
    info?: string,
    meta?: string,
    onReset?: () => void,
  ) => ReactElement;
  fieldLocked: (key: string, source?: unknown) => boolean;
  input: string;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="grid grid-cols-3 md:grid-cols-6 gap-3 mt-3">
        {field(
          t('trainingStudio.yue2.method.steps', 'Updates'),
          'steps',
          'number',
          form,
          undefined,
          t(
            'trainingStudio.yue2.method.stepsInfo',
            'How many optimizer updates to train. Each update averages "songs per update" songs, so Fast (100 × 4) sees 400 songs, Balanced (200 × 4) 800 and Thorough (300 × 8) 2400. The run ends here; pick a checkpoint by ear.',
          ),
          t('trainingStudio.yue2.method.stepsMeta', 'Balanced 200'),
        )}
        {form.method === 'tuned' && form.stopMode === 'kl' ? (
          // Legacy: save by steps or by planner KL. In KL mode saveEvery stays
          // the step cadence for the decoder phase, where the KL is frozen.
          <label className="flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.yue2.method.saveEvery', 'Save every')}
              info={t(
                'trainingStudio.yue2.method.saveEveryKlInfo',
                'Steps saves a checkpoint every N steps. AR KL saves a rung each time the planner KL crosses the next multiple of the value, up to the KL target, with previews on each. Once the planner freezes at the target the KL stops moving, so the decoder phase saves (and previews) every {{steps}} steps.',
                { steps: form.saveEvery },
              )}
              meta={
                form.klCheckpointEvery! > 0
                  ? t('trainingStudio.yue2.method.saveEveryKlMeta', 'default 0.15')
                  : t('trainingStudio.yue2.method.saveEveryStepsMeta', 'default 25')
              }
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
            />
            <StyledSelect
              accent="amber"
              className="w-full"
              value={form.klCheckpointEvery! > 0 ? 'kl' : 'steps'}
              disabled={fieldLocked('saveEvery')}
              onChange={(value) =>
                setForm((previous) => ({
                  ...previous,
                  klCheckpointEvery: value === 'kl' ? 0.15 : undefined,
                }))
              }
              options={[
                {
                  value: 'steps' as const,
                  label: t('trainingStudio.yue2.method.saveEverySteps', 'Steps'),
                },
                {
                  value: 'kl' as const,
                  label: t('trainingStudio.yue2.method.saveEveryKl', 'AR KL'),
                },
              ]}
            />
            {form.klCheckpointEvery! > 0 ? (
              <input
                className={input}
                type="number"
                step="0.05"
                min="0.01"
                max="1"
                value={form.klCheckpointEvery}
                disabled={fieldLocked('saveEvery')}
                onChange={(event) => set('klCheckpointEvery', Number(event.target.value))}
              />
            ) : (
              <input
                className={input}
                type="number"
                value={String(form.saveEvery ?? '')}
                disabled={fieldLocked('saveEvery')}
                onChange={(event) => set('saveEvery', Number(event.target.value))}
              />
            )}
          </label>
        ) : (
          field(
            t('trainingStudio.yue2.method.saveEvery', 'Save every'),
            'saveEvery',
            'number',
            form,
            (value) =>
              setForm((previous) => ({
                ...previous,
                saveEvery: Number(value),
                saveEveryIsDefault: false,
              })),
            t(
              'trainingStudio.yue2.method.saveEveryInfo',
              'How many updates between checkpoints. Dataset-Calibrated Training scales the preset interval. If you edit this field, the run uses the interval you entered.',
            ),
            t('trainingStudio.yue2.method.saveEveryMeta', 'Balanced 20'),
          )
        )}
        {field(
          t('trainingStudio.yue2.method.seed', 'Seed'),
          'seed',
          'number',
          form,
          undefined,
          t(
            'trainingStudio.yue2.method.seedInfo',
            'The random seed for training (batch order, dropout, initial noise). Changing it gives a different run on the same data; keeping it fixed makes a rerun reproducible.',
          ),
          t('trainingStudio.yue2.method.seedMeta', 'default 42'),
        )}
        {(form.adapterType ?? 'lora') === 'lokr' ? (
          <>
            {field(
              t('trainingStudio.yue2.method.lokrDim', 'LoKr dim'),
              'lokrDim',
              'number',
              form,
              undefined,
              t(
                'trainingStudio.yue2.method.lokrDimInfo',
                'The size of the Kronecker-factored delta. Higher gives the adapter more capacity, at a larger file and more VRAM. The presets use 128 with alpha 256 (about 213 MB for both halves; 64 is about 106 MB).',
              ),
              t('trainingStudio.yue2.method.lokrDimMeta', 'default 128'),
            )}
            {field(
              t('trainingStudio.yue2.method.lokrFactor', 'LoKr factor'),
              'lokrFactor',
              'number',
              form,
              undefined,
              t(
                'trainingStudio.yue2.method.lokrFactorInfo',
                'How each weight is split into two Kronecker factors: the smaller factor is at most this size. 4 is tested; 8 also fits. At factor 4, stay below dim 256, where some sites stop factorizing and ignore alpha.',
              ),
              t('trainingStudio.yue2.method.lokrFactorMeta', 'default 4'),
            )}
            {field(
              t('trainingStudio.yue2.method.lokrAlpha', 'LoKr alpha'),
              'alpha',
              'number',
              form,
              undefined,
              t(
                'trainingStudio.yue2.method.lokrAlphaInfo',
                'The LoKr strength, alpha / dim. The presets use 256 at dim 128 (a scale of 2); the earlier dim-64 recipe used 256 at dim 64. Raise dim for more capacity rather than raising alpha alone.',
              ),
              t('trainingStudio.yue2.method.lokrAlphaMeta', 'default 256'),
            )}
          </>
        ) : (
          <>
            {field(
              t('trainingStudio.yue2.method.rank', 'LoRA rank'),
              'rank',
              'number',
              form,
              undefined,
              t(
                'trainingStudio.yue2.method.rankInfo',
                'The size of the low-rank adapter pair. Higher gives more capacity to learn the artist, at a larger file and more VRAM; lower trains a smaller, less expressive adapter.',
              ),
              t('trainingStudio.yue2.method.rankMeta', 'default 64'),
            )}
            {field(
              t('trainingStudio.yue2.method.alpha', 'LoRA alpha'),
              'alpha',
              'number',
              form,
              undefined,
              t(
                'trainingStudio.yue2.method.alphaInfo',
                "The LoRA scale. This card keeps it equal to rank (scale 1); raising alpha above rank strengthens the adapter's effect without changing its size.",
              ),
              t('trainingStudio.yue2.method.alphaMeta', 'default = rank'),
            )}
          </>
        )}
      </div>
      {(() => {
        const scale = effectiveScale(form);
        if (!scale) return null;
        const value = formatDecimal(scale.factorised, 2);
        const text =
          scale.monolithic === null
            ? t(
                'trainingStudio.yue2.method.effectiveScaleLora',
                'Effective scale {{scale}} on every site (alpha / rank).',
                { scale: value },
              )
            : scale.factorisedSites === scale.sites
              ? t(
                  'trainingStudio.yue2.method.effectiveScaleLokr',
                  'Effective scale {{scale}} on every site (alpha / dim).',
                  { scale: value },
                )
              : t(
                  'trainingStudio.yue2.method.effectiveScaleMixed',
                  'Effective scale {{scale}} on {{n}} of {{sites}} sites; the other {{mono}} stay monolithic at 1.00 and ignore alpha.',
                  {
                    scale: value,
                    n: scale.factorisedSites,
                    sites: scale.sites,
                    mono: scale.sites - scale.factorisedSites,
                  },
                );
        return <p className="text-[11px] mt-2 text-zinc-500">{text}</p>;
      })()}
      {(() => {
        const lokr = (form.adapterType ?? 'lora') === 'lokr';
        const half = yue2AdapterHalfBytes(
          lokr
            ? {
                type: 'lokr',
                dim: Number(form.lokrDim ?? 128),
                factor: Number(form.lokrFactor ?? 4),
              }
            : { type: 'lora', rank: Number(form.rank ?? 64) },
        );
        const loraAlt = lokr
          ? yue2AdapterHalfBytes({ type: 'lora', rank: Number(form.lokrDim ?? 128) })
          : null;
        return (
          <p
            className={`text-[11px] mt-2 ${half === null ? 'text-amber-700 dark:text-amber-300' : 'text-zinc-500'}`}
          >
            {half === null
              ? t(
                  'trainingStudio.yue2.method.sizeBadFactor',
                  'This LoKr factor does not split the attention and MLP outputs on their boundaries, so training will refuse it. Try 4 or 8.',
                )
              : t(
                  'trainingStudio.yue2.method.sizeEstimate',
                  'Expected adapter size: {{total}} for both halves ({{half}} each for the planner and the decoder).',
                  { total: formatMB(2 * half), half: formatMB(half) },
                )}
            {half !== null &&
              loraAlt !== null &&
              ` ${t('trainingStudio.yue2.method.sizeLoraCompare', 'A rank-{{rank}} LoRA would be {{lora}}.', { rank: Number(form.lokrDim ?? 128), lora: formatMB(2 * loraAlt) })}`}
          </p>
        );
      })()}
    </>
  );
}
