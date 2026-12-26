// useFlashController.ts — the one state owner behind the Flash LM cards.
//
// The cards (FlashPrepareCard, FlashTrainCard) are pure: this hook reads the
// status route, starts and cancels jobs through the training store and hands
// them props. The status polls while a job for the dataset runs and is read
// once more when it ends.

import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { FLASH_HOT_APPROVED, type FlashPrepareRequest, type FlashStatusResponse, type FlashTrainRequest } from '../../../../../server/src/contracts/flashTraining';
import { queryManager } from '@/queries/invalidation';
import { trainingQueries } from '@/queries/training-data/queries';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { useTrainingStore } from '@/stores/trainingStore';
import { flashFormKey, type FlashEdits } from '@/components/training-studio/lib/flashRecipe';
import { readStored } from '@/components/training-studio/lib/trainingUserPresets';
import type { TrainingRenderContext } from '@/components/training-studio/lib/trainingPluginTypes';

export interface FlashTrainingView {
  /** Dataset and worker identity; changing it discards the previous form. */
  scopeKey: string;
  datasetId: string;
  status: FlashStatusResponse | null;
  loading: boolean;
  error: string | null;
  /** A job for this dataset is queued or running. */
  busy: boolean;
  preparing: boolean;
  training: boolean;
  /** Why Train is off, or undefined. */
  trainBlockedReason?: string;
  /** Why Prepare is off, or undefined. */
  prepareBlockedReason?: string;
  /** The Train card's re-ranking switch: Prepare makes the tokens that card will ask for. */
  rerank: boolean;
  onPrepare: (request?: FlashPrepareRequest) => void;
  onTrain: (request: FlashTrainRequest) => void;
  /** Stops the job; a training run saves and can be resumed. */
  onCancel: () => void;
}

export function useFlashController({ datasetId }: TrainingRenderContext): FlashTrainingView {
  const { t } = useTranslation();
  const client = useQueryClient();
  const worker = useTrainingStore(s => s.trainingWorker);
  const job = useActiveTrainingJob();
  const storeError = useTrainingStore(s => s.error);
  const startPrepare = useTrainingStore(s => s.startFlashPrepare);
  const startTrain = useTrainingStore(s => s.startFlashTrain);
  const cancel = useTrainingStore(s => s.cancelJob);
  const mine = job?.datasetId === datasetId && (job.kind === 'flash-prepare' || job.kind === 'flash-train') ? job : null;
  const busy = mine?.status === 'queued' || mine?.status === 'running';
  const query = useQuery(trainingQueries.flashStatus(worker, datasetId, busy));
  const status = query.data ?? null;

  // The last poll can predate the job's final state: read once more when it ends.
  const wasBusy = useRef(busy);
  const key = trainingQueries.flashStatus(worker, datasetId, false).queryKey;
  useEffect(() => {
    if (wasBusy.current && !busy) void queryManager.invalidate(client, key);
    wasBusy.current = busy;
  }, [busy, client, key]);
  const rerank = readStored<FlashEdits | null>(flashFormKey(datasetId), null)?.rerank ?? FLASH_HOT_APPROVED.rerank;
  const refresh = () => queryManager.invalidate(client, key);

  const remote = worker !== null ? t('trainingStudio.flash.localOnly', 'Flash training runs on this PC only. Set Train on to this PC.') : undefined;
  const missingPrep = status?.missingModels.filter(id => id !== 'flash-lm-bf16') ?? [];
  const missing = missingPrep.length
    ? t('trainingStudio.flash.missingModels', 'Flash training files are missing: {{files}}. Install the Flash LM Training Pack from Models.', { files: missingPrep.join(', ') })
    : undefined;
  const trainBlockedReason = remote ?? (status && !status.trainable ? status.blockedReason ?? t('trainingStudio.flash.notTrainable', 'This engine cannot train Flash.') : undefined);
  return {
    scopeKey: `${worker ?? ''}:${datasetId}`,
    datasetId,
    status,
    loading: query.isPending,
    error: query.error?.message ?? storeError,
    busy,
    preparing: busy && mine?.kind === 'flash-prepare',
    training: busy && mine?.kind === 'flash-train',
    trainBlockedReason,
    prepareBlockedReason: trainBlockedReason ?? missing,
    rerank,
    onPrepare: request => { void startPrepare({ ...request, rerank }).then(refresh); },
    onTrain: request => { void startTrain(request).then(refresh); },
    onCancel: () => { void cancel().then(refresh); },
  };
}
