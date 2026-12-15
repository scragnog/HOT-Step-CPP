// Mm3CheckpointLadder.tsx — an MM3 run's checkpoint ladder. The ladder is
// ScoredCheckpointLadder.tsx, shared with Flash; this file is what is MM3's:
// its queries and writes, and that "Use this checkpoint" points the dataset's
// album presets and the global LM adapter at the step.
import React, { type ReactNode } from 'react';
import { runQueries } from '@/queries/training-runs/queries';
import { deleteMm3Run, getMm3Ladder, mm3RungScoresExportUrl, renderMm3LadderTake, setMm3ReviewComplete, type Mm3Ladder } from '@/services/trainingApi';
import { cleanupMm3Checkpoint, scoreMm3Album, scoreMm3Rung, selectMm3Checkpoint } from '@/services/trainingReviewApi';
import { setBackendParamFor } from '@/stores/globalParamsStore';
import { MM3_DELETE_CONFIRM } from './ReviewPanel';
import { ScoredCheckpointLadder, type ScoredLadderFamily } from './ScoredCheckpointLadder';

const MM3_FAMILY: ScoredLadderFamily<Mm3Ladder> = {
  renderFamily: 'minimax-m3',
  options: runQueries.mm3Ladder,
  fetch: getMm3Ladder,
  render: renderMm3LadderTake,
  setReviewComplete: setMm3ReviewComplete,
  deleteRun: (datasetId, run) => deleteMm3Run(datasetId, run),
  score: scoreMm3Rung,
  album: scoreMm3Album,
  select: selectMm3Checkpoint,
  cleanup: cleanupMm3Checkpoint,
  onUsed: ref => setBackendParamFor('minimax-m3', 'mm3LmAdapter', ref),
  exportUrl: mm3RungScoresExportUrl,
  useLabel: t => t('trainingStudio.mm3.useCheckpoint', 'Use this checkpoint'),
  hint: t => t('trainingStudio.mm3.ladderHintScored', "Every saved checkpoint is a rung. Its first take uses the run's preview seed and caption, so rungs compare like with like; Render more adds takes on a new random seed. Score each rung as you listen. Use this checkpoint makes that step the LM adapter in the global bar and in this dataset's album presets, then offers to clean up around it; pick another step to move it. Rendering and picking open once the run has finished."),
  deleteConfirm: t => t('trainingStudio.mm3.deleteRunConfirm', MM3_DELETE_CONFIRM),
  useNote: (t, name, r) => r.presets
    ? t('trainingStudio.mm3.usePresetsRung', '{{name}} is now the LM adapter, and {{count}} album preset(s) use it.', { name, count: r.presets })
    : t('trainingStudio.mm3.useDatasetRung', '{{name}} is now this dataset\'s LM adapter.', { name }),
  cleanupRows: (t, plan) => [
    { key: 'caches', label: t('trainingStudio.mm3.cleanCaches', 'Vocal stems and other backends\' caches (YuE2, ACE) for this dataset. The MM3 codes and the YuE2 latents are kept: slow to rebuild'), item: plan.caches },
    { key: 'otherCheckpoints', label: t('trainingStudio.refine.cleanCheckpoints', 'The other checkpoints in this run'), item: plan.otherCheckpoints },
    { key: 'otherRuns', label: t('trainingStudio.mm3.cleanRuns', 'All other MM3 runs for this dataset (not one training now, one already finished, or one an album preset uses)'), item: plan.otherRuns },
    { key: 'resume', label: t('trainingStudio.mm3.cleanResume', 'This run\'s resume state, so it can no longer be continued (the adapter files stay)'), item: plan.resume },
    { key: 'otherPreviews', label: t('trainingStudio.mm3.cleanPreviews', 'Previews from the other checkpoints (the base takes stay)'), item: plan.otherPreviews },
  ],
  cleanupIntro: t => t('trainingStudio.mm3.cleanupIntroRuns', 'Source audio, captions, labels and this checkpoint\'s adapter files are never touched, and your rung scores are kept. Everything else below can be rebuilt except the other runs: their checkpoints are gone for good.'),
  scoreboardFormula: t => t('trainingStudio.mm3.scoreboardFormula', 'Overall = (likeness + (6 − corruption)) / 2.'),
};

export const Mm3CheckpointLadder: React.FC<{
  datasetId: string;
  run: string;
  /** Changes when the live run reports a new preview, to re-read the folder. */
  reloadKey?: unknown;
  /** Render with the preview length and MLP scale the form shows now, as
   *  YuE2's Render does; absent = the run's own. */
  renderOpts?: { seconds?: number; scaleMlp?: number };
  /** The run picker, drawn under the heading as YuE2's is. */
  picker?: ReactNode;
}> = props => <ScoredCheckpointLadder family={MM3_FAMILY as unknown as ScoredLadderFamily} {...props} />;

export default Mm3CheckpointLadder;
