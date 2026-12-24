// FlashCheckpointLadder.tsx — a Flash LM run's checkpoint ladder. The ladder is
// ScoredCheckpointLadder.tsx, shared with MM3; this file is what is Flash's:
// its routes, the adapters "Use this rung" applies to the generation picker, the "ended on its own" note on each take, and the run's loss chart.
// No rung is ranked or badged by loss.
import React, { type ReactNode } from 'react';
import type { FlashLadderPreview, FlashLadderResponse } from '../../../../../server/src/contracts/flashTraining';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { runQueries } from '@/queries/training-runs/queries';
import { deleteFlashRun, getFlashLadder, renderFlashLadderTake, setFlashReviewComplete } from '@/services/trainingApi';
import { cleanupFlashRung, scoreFlashAlbum, scoreFlashRung, selectFlashRung } from '@/services/trainingReviewApi';
import { scopedKey, setBackendParamsFor, useGlobalParamsStore } from '@/stores/globalParamsStore';
import { changed } from '@/queries/cover-lyrics/reads';
import { useBackendStore } from '@/stores/backendStore';
import { readJson } from '@/utils/storage/storageJson';
import { FlashFollowBadge, FlashFollowPanel, flashTakeNote } from './FlashFollow';
import { FlashTargetSummary } from './FlashTargetSummary';
import { FlashPreviewScoreButton } from './FlashPreviewScore';
import { ScoredCheckpointLadder, type ScoredLadderFamily } from './ScoredCheckpointLadder';

const FLASH_FAMILY: ScoredLadderFamily<FlashLadderResponse> = {
  renderFamily: 'flash',
  options: runQueries.flashLadder,
  fetch: getFlashLadder,
  render: (datasetId, run, step) => renderFlashLadderTake(datasetId, run, step),
  setReviewComplete: setFlashReviewComplete,
  deleteRun: async (datasetId, run) => {
    const { removedDirs } = await deleteFlashRun(datasetId, run);
    const params = useBackendStore.getState().activeBackendId === 'flash'
      ? useGlobalParamsStore.getState().backendParams
      : readJson<Record<string, unknown>>(scopedKey('hs-backendParams', 'flash'), {});
    const { flashLmAdapter, flashPlanAdapter, flashDitAdapter } = params ?? {};
    const belongs = (file: unknown) => typeof file === 'string' && removedDirs.some(dir => {
      const normalized = file.replace(/\\/g, '/');
      const prefix = dir.replace(/\\/g, '/') + '/';
      return dir.includes('\\') ? normalized.toLowerCase().startsWith(prefix.toLowerCase()) : normalized.startsWith(prefix);
    });
    if (belongs(flashLmAdapter)) {
      setBackendParamsFor('flash', { flashLmAdapter: '', flashPlanAdapter: '', flashDitAdapter: '' });
    } else {
      setBackendParamsFor('flash', {
        ...(belongs(flashPlanAdapter) ? { flashPlanAdapter: '' } : {}),
        ...(belongs(flashDitAdapter) ? { flashDitAdapter: '' } : {}),
      });
    }
    void changed('lireek');
  },
  score: scoreFlashRung,
  album: scoreFlashAlbum,
  select: selectFlashRung,
  cleanup: cleanupFlashRung,
  onUsed: (ref, plan) => {
    setBackendParamsFor('flash', {
      flashLmAdapter: ref,
      flashPlanAdapter: plan?.keptAdapters?.flashPlanAdapter ?? '',
      flashDitAdapter: plan?.keptAdapters?.flashDitAdapter ?? '',
    });
    void changed('lireek');
  },
  showRungLoss: false,
  useLabel: t => t('trainingStudio.flash.useRung', 'Use this rung'),
  hint: t => t('trainingStudio.flash.adapterLadderHint', "Listen to each saved rung against the base take. Use this rung applies its adapters to the generation panel and the album preset, then opens cleanup."),
  deleteConfirm: t => t('trainingStudio.flash.deleteRunConfirm', 'Delete this run? The run folder, including its adapters, previews and resume state, will be removed. Your rung scores stay.'),
  useNote: (t, name) => t('trainingStudio.flash.adapterPickNote', 'Applied the adapters for {{name}}.', { name }),
  cleanupRows: (t, plan) => [
    { key: 'otherCheckpoints', label: t('trainingStudio.flash.cleanAdapterRungs', 'Other Music and DiT checkpoints and their resume files'), item: plan.otherCheckpoints },
    { key: 'otherRuns', label: t('trainingStudio.flash.cleanRuns', 'All other Flash runs for this dataset (not one training now, or one already finished)'), item: plan.otherRuns },
    { key: 'resume', label: t('trainingStudio.flash.cleanAdapterResume', 'Resume files for the kept checkpoints and the Plan phase'), item: plan.resume },
    { key: 'otherPreviews', label: t('trainingStudio.refine.cleanPreviews', 'Previews from the other checkpoints (the base takes stay)'), item: plan.otherPreviews },
  ],
  cleanupIntro: t => t('trainingStudio.flash.cleanupAdapterIntro', 'Cleanup keeps the selected adapters and your rung scores. Removing the saved training states ends the run’s resumability.'),
  scoreboardFormula: t => t('trainingStudio.mm3.scoreboardFormula', 'Overall = (likeness + (6 − corruption)) / 2.'),
  captionLabel: t => p => p.base ? t('trainingStudio.flash.takeBase', 'Base model') : t('trainingStudio.flash.takeRung', 'Adapter'),
  takeNote: t => p => flashTakeNote(t, p as FlashLadderPreview),
  takeActions: (ladder, preview, blind) => <FlashPreviewScoreButton
    key={`${ladder.dataset.id}:${ladder.run}:${preview.id}`}
    datasetId={ladder.dataset.id} run={ladder.run} preview={preview as FlashLadderPreview} blind={blind} />,
  intro: (ladder, blind) => <FlashFollowPanel ladder={ladder} blind={blind} />,
  rungMark: (ladder, step) => <FlashFollowBadge follow={ladder.follow} step={step} />,
  footer: ladder => <>
    <FlashTargetSummary target={ladder.target} running={ladder.running} />
    {ladder.loss.length > 1 && <div className="mt-3">
      <Yue2SplitChart mode="mm3" points={ladder.loss.map(p => ({ step: p.step, ep: p.step, loss: p.loss }))}
        milestones={ladder.checkpoints.map(c => ({ epoch: c.step, loss: c.loss ?? 0, path: c.ref }))}
        evals={ladder.holdout.map(p => ({ ep: p.step, loss: p.loss }))} totalSteps={ladder.recipe.steps} />
    </div>}
  </>,
};

export const FlashCheckpointLadder: React.FC<{
  datasetId: string;
  run: string;
  /** Changes when the live run reports a new rung, to re-read the folder. */
  reloadKey?: unknown;
  picker?: ReactNode;
}> = props => <ScoredCheckpointLadder family={FLASH_FAMILY as unknown as ScoredLadderFamily} {...props} />;

export default FlashCheckpointLadder;
