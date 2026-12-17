// DecoderOptionsCard.tsx — the decoder pass that runs after a rung is picked.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { NumericField } from '@/components/training-studio/shared/NumericField';
import { RefineToggleRow } from './RefineToggleRow';

export interface DecoderOptionsCardProps {
  narFurther: boolean;
  onNarFurther: (v: boolean) => void;
  narTarget: number | '';
  onNarTarget: (v: number | '') => void;
  narBudget: number;
  onNarBudget: (n: number) => void;
  narLrScale: number;
  onNarLrScale: (n: number) => void;
  narKeepDelta: number;
  onNarKeepDelta: (n: number) => void;
  narKnee: boolean;
  onNarKnee: (v: boolean) => void;
  locked: boolean;
}

export const DecoderOptionsCard: React.FC<DecoderOptionsCardProps> = ({
  narFurther,
  onNarFurther,
  narTarget,
  onNarTarget,
  narBudget,
  onNarBudget,
  narLrScale,
  onNarLrScale,
  narKeepDelta,
  onNarKeepDelta,
  narKnee,
  onNarKnee,
  locked,
}) => {
  const { t } = useTranslation();
  return (
    <div className="rounded-lg border border-zinc-300/60 dark:border-white/5 p-3">
      <div className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider">
        {t('trainingStudio.refine.secDecoder', 'Decoder, after you pick a rung')}
      </div>
      <div className="mt-2 flex flex-wrap items-end gap-x-6 gap-y-3">
        <RefineToggleRow
          id="refine-nar-further"
          checked={narFurther}
          onChange={onNarFurther}
          label={t('trainingStudio.refine.narFurther', 'Further training for NAR')}
          info={t(
            'trainingStudio.refine.narFurtherInfo',
            'When you press "Use this rung", the decoder trains on from that rung with the planner frozen, until the reconstruction target, the step budget, or the point where the reconstruction meter stops improving, whichever comes first. That final checkpoint becomes the adapter. Off: the rung is used as it is.',
          )}
          onReset={!locked && !narFurther ? () => onNarFurther(true) : undefined}
          muted={locked}
        />
        <NumericField
          className="w-32"
          label={t('trainingStudio.refine.narTarget', 'Recon target')}
          meta={t('trainingStudio.refine.narTargetMeta', 'default 0.25 · blank = knee')}
          info={t(
            'trainingStudio.refine.narTargetInfo',
            "Stop the decoder once its reconstruction error (how closely it reproduces the album's own latents on fixed probes; lower is better, typically 0.29–0.35 and falling) reaches this value. Some albums plateau above it; the knee rule and the step budget then stop the run instead.",
          )}
          onReset={
            !locked && narFurther && narTarget !== 0.25 ? () => onNarTarget(0.25) : undefined
          }
          value={narTarget}
          min={0}
          max={10}
          step="0.005"
          placeholder={t('trainingStudio.refine.narKnee', 'knee')}
          disabled={locked || !narFurther}
          onChange={(v) => onNarTarget(v === '' ? '' : Math.max(0, Number(v) || 0))}
        />
        <NumericField
          className="w-32"
          label={t('trainingStudio.refine.narBudget', 'NAR max steps')}
          meta={t('trainingStudio.refine.narBudgetMeta', 'default 250')}
          info={t(
            'trainingStudio.refine.narBudgetInfo',
            'The most decoder steps to train after the pick. At about 1.5 s a step, 250 is roughly 6 minutes.',
          )}
          onReset={!locked && narFurther && narBudget !== 250 ? () => onNarBudget(250) : undefined}
          value={narBudget}
          min={10}
          step={10}
          disabled={locked || !narFurther}
          onChange={(v) => onNarBudget(Math.max(10, Math.round(Number(v) || 0)))}
        />
        <NumericField
          className="w-32"
          label={t('trainingStudio.refine.narLrScale', 'Decoder rate (× run)')}
          meta={t('trainingStudio.refine.narLrMeta', '0.05–1 · default 0.2')}
          info={t(
            'trainingStudio.refine.narLrInfo',
            "Fraction of the source run's rate for the decoder pass, on top of the same pacing the ladder used (its 30-step warm-up and any halving from skipped rungs). 0.1 is the ladder's own value; 0.2 is twice that. The plain run rate (1) threw a converged decoder out of its basin within six steps, so raise this in small steps and watch the reconstruction meter over the first checkpoints.",
          )}
          onReset={
            !locked && narFurther && narLrScale !== 0.2 ? () => onNarLrScale(0.2) : undefined
          }
          value={narLrScale}
          min={0.05}
          max={1}
          step="0.05"
          disabled={locked || !narFurther}
          onChange={(v) => onNarLrScale(Math.max(0.05, Math.min(1, Number(v) || 0.1)))}
        />
        <NumericField
          className="w-40"
          label={t('trainingStudio.refine.narKeepDelta', 'Keep a checkpoint per recon drop')}
          meta={t('trainingStudio.refine.narKeepDeltaMeta', 'default 0.003')}
          info={t(
            'trainingStudio.refine.narKeepDeltaInfo',
            'During further decoder training a checkpoint is kept only when the reconstruction meter has dropped by at least this since the last kept one; the rest are deleted so the ladder shows real progress, not every 10 steps. The newest checkpoint is always kept.',
          )}
          onReset={
            !locked && narFurther && narKeepDelta !== 0.003
              ? () => onNarKeepDelta(0.003)
              : undefined
          }
          value={narKeepDelta}
          min={0}
          step="0.001"
          disabled={locked || !narFurther}
          onChange={(v) => onNarKeepDelta(Math.max(0, Number(v) || 0))}
        />
        <RefineToggleRow
          id="refine-nar-knee"
          checked={narKnee}
          onChange={onNarKnee}
          label={t('trainingStudio.refine.narKneeToggle', 'Stop at the plateau')}
          info={t(
            'trainingStudio.refine.narKneeToggleInfo',
            'Stop once a line fitted through the last 10 checkpoints (100 steps) gains under 0.5%: a real plateau, not one noisy reading. Off: train to the step budget or the recon target.',
          )}
          onReset={!locked && narFurther && !narKnee ? () => onNarKnee(true) : undefined}
          muted={locked || !narFurther}
        />
      </div>
    </div>
  );
};
