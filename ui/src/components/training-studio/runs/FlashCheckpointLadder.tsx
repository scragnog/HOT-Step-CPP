// FlashCheckpointLadder.tsx — a Flash LM run's checkpoint ladder. The ladder is
// ScoredCheckpointLadder.tsx, shared with MM3; this file is what is Flash's:
// its routes, that "Use this rung" puts the saved adapter in the generation
// picker, the "ended on its own" note on each take, and the run's loss chart.
// No rung is ranked or badged by loss.
import React, { type ReactNode } from 'react';
import type { FlashLadderPreview, FlashLadderResponse } from '../../../../../server/src/contracts/flashTraining';
import { Yue2SplitChart } from '@/components/training-studio/charts/Yue2SplitChart';
import { runQueries } from '@/queries/training-runs/queries';
import { deleteFlashRun, getFlashLadder, renderFlashLadderTake, setFlashReviewComplete } from '@/services/trainingApi';
import { cleanupFlashRung, scoreFlashAlbum, scoreFlashRung, selectFlashRung } from '@/services/trainingReviewApi';
import { setBackendParamFor } from '@/stores/globalParamsStore';
import { ScoredCheckpointLadder, type ScoredLadderFamily } from './ScoredCheckpointLadder';

const FLASH_FAMILY: ScoredLadderFamily<FlashLadderResponse> = {
  renderFamily: 'flash',
  options: runQueries.flashLadder,
  fetch: getFlashLadder,
  render: (datasetId, run, step) => renderFlashLadderTake(datasetId, run, step),
  setReviewComplete: setFlashReviewComplete,
  deleteRun: deleteFlashRun,
  score: scoreFlashRung,
  album: scoreFlashAlbum,
  select: selectFlashRung,
  cleanup: cleanupFlashRung,
  onUsed: ref => setBackendParamFor('flash', 'flashLmAdapter', ref),
  showRungLoss: false,
  useLabel: t => t('trainingStudio.flash.useRung', 'Use this rung'),
  hint: t => t('trainingStudio.flash.ladderHint', "Every saved rung is a LoRA adapter. Its first take uses the run's preview seed and caption, so rungs compare like with like; Render more adds takes on a new random seed. The base take is the same song with no adapter. Score each rung as you listen: the training loss is shown as a curve only, because it has ranked rungs the wrong way round on real albums. Use this rung makes that adapter the Flash LM adapter in the generation panel, then offers to clean up around it; pick another rung to move it. Rendering and picking open once the run has finished."),
  deleteConfirm: t => t('trainingStudio.flash.deleteRunConfirm', 'Delete this run? The run folder, including its adapters, previews and resume state, will be removed. Your rung scores stay.'),
  useNote: (t, name) => t('trainingStudio.flash.useNote', '{{name}} is now the Flash LM adapter in the generation panel.', { name }),
  cleanupRows: (t, plan) => [
    { key: 'otherCheckpoints', label: t('trainingStudio.flash.cleanRungs', 'The other rungs in this run (their adapters and resume states)'), item: plan.otherCheckpoints },
    { key: 'otherRuns', label: t('trainingStudio.flash.cleanRuns', 'All other Flash runs for this dataset (not one training now, or one already finished)'), item: plan.otherRuns },
    { key: 'resume', label: t('trainingStudio.flash.cleanResume', "This rung's resume state, so the run can no longer be continued (the adapter file stays). Each state file is about 375 MB at rank 32"), item: plan.resume },
    { key: 'otherPreviews', label: t('trainingStudio.refine.cleanPreviews', 'Previews from the other checkpoints (the base takes stay)'), item: plan.otherPreviews },
  ],
  cleanupIntro: t => t('trainingStudio.flash.cleanupIntro', "Source audio, captions, labels and the chosen adapter are never touched, and your rung scores are kept. The prepared tokens can be rebuilt with Prepare; the other runs' adapters are gone for good."),
  scoreboardFormula: t => t('trainingStudio.mm3.scoreboardFormula', 'Overall = (likeness + (6 − corruption)) / 2.'),
  captionLabel: t => p => p.base ? t('trainingStudio.flash.takeBase', 'Base model') : t('trainingStudio.flash.takeRung', 'Adapter'),
  takeNote: t => p => {
    const ended = (p as FlashLadderPreview).endedOnItsOwn;
    return ended === true ? t('trainingStudio.flash.endedOnItsOwn', 'This preview ended on its own')
      : ended === false ? t('trainingStudio.flash.hitLimit', 'This preview hit the length limit') : undefined;
  },
  footer: ladder => ladder.loss.length > 1
    ? <div className="mt-3">
      <Yue2SplitChart mode="mm3" points={ladder.loss.map(p => ({ step: p.step, ep: p.step, loss: p.loss }))}
        milestones={ladder.checkpoints.map(c => ({ epoch: c.step, loss: c.loss ?? 0, path: c.ref }))}
        evals={ladder.holdout.map(p => ({ ep: p.step, loss: p.loss }))} totalSteps={ladder.recipe.steps} />
    </div> : null,
};

export const FlashCheckpointLadder: React.FC<{
  datasetId: string;
  run: string;
  /** Changes when the live run reports a new rung, to re-read the folder. */
  reloadKey?: unknown;
  picker?: ReactNode;
}> = props => <ScoredCheckpointLadder family={FLASH_FAMILY as unknown as ScoredLadderFamily} {...props} />;

export default FlashCheckpointLadder;
