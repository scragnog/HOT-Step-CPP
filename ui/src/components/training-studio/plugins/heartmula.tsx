import type { HeartmulaStatusResponse } from '../../../../../server/src/contracts/heartmulaTraining';
import type {
  HeartmulaPrepareCardProps,
} from '@/components/training-studio/cards/HeartmulaPrepareCard';
import type {
  HeartmulaPreviewCardProps,
} from '@/components/training-studio/cards/HeartmulaPreviewCard';
import type {
  HeartmulaTrainCardProps,
} from '@/components/training-studio/cards/HeartmulaTrainCard';
import type {
  TrainingPlugin,
  TrainingRenderContext,
} from '@/components/training-studio/lib/trainingPluginTypes';
import { HeartmulaPage } from './HeartmulaPage';

/** The integration owns Query snapshots, captured targets, commands and errors.
 * No leaf starts a second reader or job lifecycle beside that owner. */
export interface HeartmulaTrainingView {
  /** Dataset and worker identity; changing it discards the previous form. */
  scopeKey: string;
  status: HeartmulaStatusResponse | null;
  loading: boolean;
  error: string | null;
  busy: boolean;
  preparing: boolean;
  trainStarted: boolean;
  prepareBlockedReason?: string;
  trainBlockedReason?: string;
  onPrepare: HeartmulaPrepareCardProps['onPrepare'];
  onTrain: HeartmulaTrainCardProps['onTrain'];
  onChain?: HeartmulaTrainCardProps['onChain'];
  onCheckpoint: HeartmulaTrainCardProps['onCheckpoint'];
  onCancel: HeartmulaTrainCardProps['onCancel'];
  previews: HeartmulaPreviewCardProps['previews'];
  previewError?: string | null;
  /** A rejected render command, scoped by the controller to this dataset/worker. */
  previewCommandError?: { run: string; message: string } | null;
  /** A manual preview render is in flight (the server refuses a second one). */
  previewBusy?: boolean;
  onRenderPreview?: HeartmulaPreviewCardProps['onRender'];
}

export interface HeartmulaPluginIntegration {
  target: Pick<
    TrainingPlugin,
    | 'id'
    | 'phases'
    | 'reachablePhases'
    | 'phaseLabels'
    | 'prepareStages'
    | 'trainStages'
    | 'recipeFields'
    | 'previewSource'
    | 'chips'
    | 'readiness'
  >;
  useController: (context: TrainingRenderContext) => HeartmulaTrainingView;
}

/** The integration supplies its registry facts and existing state owner here; TrainPanel hosts the Review page. */
export function createHeartmulaPlugin({
  target,
  useController,
}: HeartmulaPluginIntegration): TrainingPlugin {
  return {
    ...target,
    renderPrepare: (context) => <HeartmulaPage context={context} useController={useController} />,
    renderTrain: (context) => <HeartmulaPage context={context} useController={useController} />,
    renderReview: (context) => (
      <HeartmulaPage context={context} useController={useController} review />
    ),
  };
}
