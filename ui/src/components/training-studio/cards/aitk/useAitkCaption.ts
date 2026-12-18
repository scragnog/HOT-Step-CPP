// useAitkCaption.ts — the auto-caption capability choice, progress job and
// command for the joint training card.

import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { captionMissingYue2, type TrainingJobSummary, type Yue2JointTrainRequest } from '@/services/trainingApi';
import { trainingQueries } from '@/queries/training-data/queries';
import { useTrainingCapabilities } from '@/queries/training-data/hooks';
import { waitForQuery } from '@/queries/wait';
import { activeJob as isActiveJob, trainingWritePlan } from '@/queries/training-runs/queries';

export function useAitkCaption({
  datasetId,
  trainingWorker,
  form,
}: {
  datasetId: string;
  trainingWorker: string | null;
  form: Yue2JointTrainRequest;
}) {
  const client = useQueryClient();
  // Tracks with no .yue2.txt are re-captioned from the audio before training
  // (on by default): otherwise they train on the long ACE caption. Gemini's
  // model list is the live one the Label panel uses.
  const { data: caps } = useTrainingCapabilities();
  const mossOk = !!caps?.moss.available;
  const gemini = caps?.llm.providers.find((p) => p.id === 'gemini' && p.available);
  const captionDefault: 'gemini' | 'moss' | null = gemini ? 'gemini' : mossOk ? 'moss' : null;
  const savedCaption = form.autoCaption || undefined;
  const captionProvider =
    savedCaption &&
    ((savedCaption.provider === 'gemini' && gemini) || (savedCaption.provider === 'moss' && mossOk))
      ? savedCaption.provider
      : captionDefault;
  const autoCaption =
    form.autoCaption === false || !captionProvider
      ? null
      : {
          provider: captionProvider,
          ...(captionProvider === 'gemini' && savedCaption?.model
            ? { model: savedCaption.model }
            : {}),
        };
  const [captionJobId, setCaptionJobId] = useState<string | null>(null);
  // The progress line renders the one job cache entry. The waiter below polls
  // that same entry, so this observer only reads it — a second cadence here
  // would fetch the job twice.
  const captionQuery = useQuery({
    ...trainingQueries.job(trainingWorker, captionJobId ?? ''),
    enabled: !!captionJobId,
    refetchInterval: false,
  });
  const captioning = captionJobId ? (captionQuery.data ?? null) : null;
  // No onError: the caller's catch (run, or the run-all orchestrator) sets the
  // error line, as before; the service is silent so that line is sole notifier.
  const captionStartMut = useMutation({
    mutationFn: async (cap: { provider: 'gemini' | 'moss'; model?: string }) => {
      const started = await captionMissingYue2(datasetId, cap, { worker: trainingWorker });
      // The stages list shows the captioning job as soon as it starts.
      await trainingWritePlan(client, trainingWorker);
      if (!started.jobId) return;
      setCaptionJobId(started.jobId);
      // The one non-React waiter owns the cadence (1.5 s active, backing off
      // while failing) instead of a hand-rolled loop with its own timer.
      const j = await waitForQuery<TrainingJobSummary>(
        trainingQueries.job(trainingWorker, started.jobId),
        (job) => isActiveJob(job),
      );
      setCaptionJobId(null);
      if (j.status !== 'done') throw new Error(`Captioning failed: ${j.error || j.status}`);
      const left =
        (await captionMissingYue2(datasetId, { checkOnly: true }, { worker: trainingWorker }))
          .missing ?? 0;
      if (left)
        throw new Error(
          `${left} track(s) still have no YuE2 caption after captioning; see the Label log on the Dataset page. Not training on the ACE captions.`,
        );
    },
  });
  const captionMissing = () => {
    if (!autoCaption) return;
    return captionStartMut.mutateAsync(autoCaption);
  };
  return {
    mossOk,
    gemini,
    captionDefault,
    captionProvider,
    autoCaption,
    captioning,
    captionMissing,
  };
}
