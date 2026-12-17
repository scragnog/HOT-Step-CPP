import React from 'react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import type { useLabelSteps } from '@/components/training-studio/hooks/useLabelSteps';
import type { MergePolicy } from '@/services/trainingApi';

interface Props {
  labelSteps: ReturnType<typeof useLabelSteps>;
  labelScope: 'unlabeled' | 'all';
  setLabelScope: (value: 'unlabeled' | 'all') => void;
  labelMergePolicy: MergePolicy;
  setLabelMergePolicy: (value: MergePolicy) => void;
}

export function LabelStageOptions({
  labelSteps,
  labelScope,
  setLabelScope,
  labelMergePolicy,
  setLabelMergePolicy,
}: Props): React.ReactElement {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col gap-1.5">
      <label className="text-xs font-semibold text-zinc-600 dark:text-zinc-400">
        {t('trainingStudio.label.title')}
      </label>
      {labelSteps.fields}
      <div className="flex flex-wrap items-end gap-2 mt-1">
        <div className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.label.scope')}
            info={t('trainingStudio.label.scopeInfo')}
            className="text-[11px] font-semibold text-zinc-600 dark:text-zinc-400"
          />
          <StyledSelect
            accent="amber"
            size="sm"
            value={labelScope}
            onChange={setLabelScope}
            options={[
              { value: 'unlabeled', label: t('trainingStudio.label.scopeUnlabeled') },
              { value: 'all', label: t('trainingStudio.label.scopeAll') },
            ]}
          />
        </div>
        <div className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.label.mergePolicy')}
            info={t('trainingStudio.label.mergePolicyInfo')}
            className="text-[11px] font-semibold text-zinc-600 dark:text-zinc-400"
          />
          <StyledSelect
            accent="amber"
            size="sm"
            value={labelMergePolicy}
            onChange={setLabelMergePolicy}
            options={[
              { value: 'fill_missing', label: t('trainingStudio.label.mergeFill') },
              {
                value: 'overwrite_caption',
                label: t('trainingStudio.label.mergeCaption'),
              },
              { value: 'overwrite_lyrics', label: t('trainingStudio.label.mergeLyrics') },
              { value: 'overwrite_all', label: t('trainingStudio.label.mergeAll') },
            ]}
          />
        </div>
      </div>
    </div>
  );
}
