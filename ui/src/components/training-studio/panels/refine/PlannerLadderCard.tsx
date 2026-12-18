// PlannerLadderCard.tsx — where the planner stops and how finely it is stepped.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { NumericField } from '@/components/training-studio/shared/NumericField';

export interface PlannerLadderCardProps {
  ceiling: number;
  onCeiling: (n: number) => void;
  rung: number;
  onRung: (n: number) => void;
  lrScale: number;
  onLrScale: (n: number) => void;
  /** A run is queued or in flight: the fields lock, and so do their resets. */
  locked: boolean;
}

export const PlannerLadderCard: React.FC<PlannerLadderCardProps> = ({
  ceiling,
  onCeiling,
  rung,
  onRung,
  lrScale,
  onLrScale,
  locked,
}) => {
  const { t } = useTranslation();
  return (
    <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
      <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">
        {t('trainingStudio.refine.secPlanner', 'Planner ladder')}
      </div>
      <div className="mt-2 grid grid-cols-1 sm:grid-cols-3 gap-3">
        <NumericField
          label={t('trainingStudio.refine.ceiling', 'KL ceiling')}
          meta={t('trainingStudio.refine.ceilingMeta', '0.5–4 · default 2.0')}
          info={t(
            'trainingStudio.refine.ceilingInfo',
            'The planner stops when its KL to the base model reaches this. Late-song decay has shown from about 1.7 on some albums and not at all by 1.8 on others, so the ceiling is a search range, not a target: pick the last good rung by ear.',
          )}
          onReset={!locked && ceiling !== 2.0 ? () => onCeiling(2.0) : undefined}
          value={ceiling}
          min={0.5}
          max={4}
          step="0.1"
          disabled={locked}
          onChange={(v) => onCeiling(Number(v) || 2)}
        />
        <NumericField
          label={t('trainingStudio.refine.rung', 'Rung size (KL)')}
          meta={t('trainingStudio.refine.rungMeta', '0.05–1 · default 0.1')}
          info={t(
            'trainingStudio.refine.rungInfo',
            'A checkpoint is saved, and previews rendered, each time the KL reading crosses the next multiple of this. Smaller rungs give a finer ladder and more previews to listen to.',
          )}
          onReset={!locked && rung !== 0.1 ? () => onRung(0.1) : undefined}
          value={rung}
          min={0.05}
          max={1}
          step="0.05"
          disabled={locked}
          onChange={(v) => onRung(Number(v) || 0.1)}
        />
        <NumericField
          label={t('trainingStudio.refine.lrScale', 'Learning rate (× run)')}
          meta={t('trainingStudio.refine.lrMeta', '0.05–1 · default 0.1')}
          info={t(
            'trainingStudio.refine.lrInfo',
            "Fraction of the source run's rate. A converged adapter restarted at full rate diverged in three steps, so refinement walks: the rate ramps up over the first 30 steps and halves itself whenever the KL jumps more than one rung between checkpoints. Lower if rungs are still being skipped.",
          )}
          onReset={!locked && lrScale !== 0.1 ? () => onLrScale(0.1) : undefined}
          value={lrScale}
          min={0.05}
          max={1}
          step="0.05"
          disabled={locked}
          onChange={(v) => onLrScale(Math.max(0.05, Math.min(1, Number(v) || 0.1)))}
        />
      </div>
    </div>
  );
};
