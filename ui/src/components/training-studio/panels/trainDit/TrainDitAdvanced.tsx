import React from 'react';
import { Toggle } from '@/components/shared/controls/Toggle';
import { AdvancedSection } from '../../shared/AdvancedSection';
import { ALL_STAGES } from './model';
import { TrainDitAdvancedFieldsA } from './TrainDitAdvancedFieldsA';
import { TrainDitAdvancedFieldsB } from './TrainDitAdvancedFieldsB';
import type { DitFormContext } from './context';

export function TrainDitAdvanced({ ctx }: { ctx: DitFormContext }): React.ReactElement {
  const { value, onChange, lock, t, P, D, toggleStage } = ctx;
  return (
    <AdvancedSection heading={t('trainingStudio.train.dit.advanced')}>
      <div className="mt-3 grid grid-cols-1 sm:grid-cols-2 gap-3">
        <TrainDitAdvancedFieldsA ctx={ctx} />
        <TrainDitAdvancedFieldsB ctx={ctx} />
      </div>

      <div className="mt-3 flex flex-col gap-2">
        {P('stages')}
        <div className="flex items-center gap-4 flex-wrap">
          {ALL_STAGES.map((stage) => (
            <Toggle
              key={stage}
              size="sm"
              accent="amber"
              checked={value.stages.includes(stage)}
              disabled={lock}
              onChange={(v) => toggleStage(stage, v)}
              label={stage}
              info={
                stage === 'train'
                  ? 'Runs the optimisation step of the pipeline.'
                  : 'Writes the PEFT adapter directory the app can load.'
              }
              defaultValue={D.stages.includes(stage)}
            />
          ))}
        </div>

        <Toggle
          accent="amber"
          checked={value.targetMlp}
          disabled={lock}
          onChange={(v) => onChange({ targetMlp: v })}
          label={t('trainingStudio.train.dit.targetMlp')}
          info={t('trainingStudio.train.dit.targetMlpInfo')}
          meta="Default on"
          defaultValue={D.targetMlp}
        />

        <Toggle
          accent="amber"
          checked={value.channelBalance}
          disabled={lock}
          onChange={(v) => onChange({ channelBalance: v })}
          label={t('trainingStudio.train.dit.channelBalance')}
          info={t('trainingStudio.train.dit.channelBalanceInfo')}
          meta="Default on · needs channel_stats.json"
          defaultValue={D.channelBalance}
        />

        <Toggle
          accent="amber"
          checked={value.stopEngine}
          disabled={lock}
          onChange={(v) => onChange({ stopEngine: v })}
          label={t('trainingStudio.train.dit.stopEngine')}
          info={t('trainingStudio.train.dit.stopEngineInfo')}
          meta="Default on"
          defaultValue={D.stopEngine}
        />
      </div>
    </AdvancedSection>
  );
}
