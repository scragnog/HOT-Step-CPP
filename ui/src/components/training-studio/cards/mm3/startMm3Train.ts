// startMm3Train.ts — what the MM3 card's one button does.
//
// Split out of `Mm3TrainCard.tsx`: resolve the recipe for this form, then either
// push the batch to a training worker or queue it here. Kept out of the card
// because it is a sequence of commands, not state: the card owns `busy` and the
// error line, this owns the order.
//
// A batch pins one recipe for every dataset (rank and base are not
// re-recommended per dataset). The preview song and the trigger word belong to
// each dataset, so they are dropped here and the server falls back to each
// dataset's own custom tag.

import type { QueryClient } from '@tanstack/react-query';

import { assertRecipeWorker, resolveTrainingRecipe } from '@/services/trainingRecipesApi';
import type { Mm3TrainLmRequest, Mm3PresetName } from '@/services/training/mm3-types';
import { dispatchMm3Batch } from '@/services/trainingApi';
import { trainingWritePlan } from '@/queries/training-runs/queries';
import type { FormState } from './mm3FormState';

export interface Mm3StartDeps {
  form: FormState;
  /** The rungs picked for previews, when that leaves some out. */
  rungPick: number[] | null;
  activePreset: Mm3PresetName | 'custom';
  trainLaunder: boolean;
  /** Whether this engine build can run --attn flash at all. */
  flashSupported: boolean;
  /** The open batch draft, or null for a single run. */
  batchDraft: string[] | null;
  /** '' = this PC; otherwise the training worker's name (batch only). */
  runOn: string;
  clearCache: boolean;
  client: QueryClient;
  startMm3TrainLm: (body: Mm3TrainLmRequest) => Promise<unknown>;
  startMm3Batch: (
    ids: string[],
    body: Mm3TrainLmRequest,
    clearCache?: boolean,
  ) => Promise<unknown>;
  setTrainingWorker: (name: string) => Promise<void>;
  setBatchDraft: (v: string[] | null) => void;
  setPhase: (phase: 'train') => void;
}

export async function startMm3Train(d: Mm3StartDeps): Promise<void> {
  const recipe = await resolveTrainingRecipe<FormState>(
    'mm3-lm',
    {
      ...d.form,
      previewRungs: d.rungPick,
      activePreset: d.activePreset,
      trainLaunder: d.trainLaunder,
      flashSupported: d.flashSupported,
    },
    d.activePreset === 'custom' ? undefined : d.activePreset,
  );
  const body = recipe.execution as Mm3TrainLmRequest;
  assertRecipeWorker(recipe);

  if (d.batchDraft?.length) {
    const { previewSongId: _song, ...preview } = body.preview ?? {};
    const { trigger: _trigger, ...shared } = body;
    const batchBody = { ...shared, ...(body.preview ? { preview } : {}) };
    if (d.runOn) {
      await dispatchMm3Batch(d.runOn, {
        datasetIds: d.batchDraft,
        clearCache: d.clearCache,
        recipe: batchBody,
      });
      void trainingWritePlan(d.client, d.runOn);
      d.setBatchDraft(null);
      await d.setTrainingWorker(d.runOn);
      return;
    }
    await d.startMm3Batch(d.batchDraft, batchBody, d.clearCache);
    d.setPhase('train');
    return;
  }

  await d.startMm3TrainLm(body);
}
