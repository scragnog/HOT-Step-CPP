import type { TrainingPlugin } from '@/components/training-studio/lib/trainingPluginTypes';
import { TRAINING_TARGETS } from '@/components/training-studio/lib/trainingTargets';
import { aceChips, aceReadiness } from './chips';
import { AceTrainingPage } from './ace';

export const acePlugin: TrainingPlugin = {
  ...TRAINING_TARGETS.ace,
  chips: aceChips,
  readiness: aceReadiness,
  renderTrain: () => <AceTrainingPage />,
};
