// useAitkPrepare.ts — preparation paths, defaults seeding, the prepare job and
// its command for the joint training card.

import { useCallback, useEffect, useState, type Dispatch, type SetStateAction } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { startYue2AitkPrepare, type Yue2JointTrainRequest } from '@/services/trainingApi';
import { trainingQueries } from '@/queries/training-data/queries';
import { useJobSelection } from '@/queries/training-runs/hooks';
import { runQueries, trainingWritePlan } from '@/queries/training-runs/queries';
import { readStored, writeStored } from '@/components/training-studio/lib/trainingPresetStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { PREP_KEY, type PrepareForm } from '../yue2AitkFormStorage';

export function useAitkPrepare({
  datasetId,
  legacyManifest,
  trainingWorker,
  lyricTiming,
  form,
  setForm,
  setError,
}: {
  datasetId: string;
  legacyManifest?: string;
  trainingWorker: string | null;
  lyricTiming: boolean;
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  setError: (message: string) => void;
}) {
  const client = useQueryClient();
  // The saved form, with the dataset's own manifest over whatever was saved:
  // a saved path that differs came from another dataset and trained its album.
  const readPrepare = useCallback((): PrepareForm => {
    const saved = readStored<PrepareForm>(`${PREP_KEY}${datasetId}`, {
      legacyManifest: legacyManifest ?? '',
      checkpoint: '',
      tokenizer: '',
      output: '',
      models: { vae: '', semantic: '', sheetsage: '' },
    });
    return legacyManifest ? { ...saved, legacyManifest } : saved;
  }, [datasetId, legacyManifest]);
  const [prepare, setPrepare] = useState<PrepareForm>(readPrepare);
  const prepareQuery = useQuery(runQueries.prepare(trainingWorker, datasetId));
  const bases = prepareQuery.data?.bases ?? [];
  const defaultBase = prepareQuery.data?.defaultBase ?? '';
  const defaultDevice = prepareQuery.data?.defaultDevice ?? '';
  const gpuQuery = useQuery({ ...runQueries.gpus(), enabled: defaultDevice === 'CUDA0' });
  const nvidiaGpus = gpuQuery.data?.gpus ?? [];
  const [prepareJob, setPrepareJob] = useJobSelection(trainingWorker, datasetId);
  const [prepareManifest, setPrepareManifest] = useState('');
  const [appliedPrepareJobId, setAppliedPrepareJobId] = useState(() =>
    readStored<string>(`${PREP_KEY}${datasetId}:applied`, ''),
  );
  const defaultsAvailable = prepareQuery.data ? !!prepareQuery.data.defaults : null;
  const missingDefaults = prepareQuery.data?.missing ?? [];
  const refreshDefaults = () => {
    void prepareQuery.refetch();
  };
  // Switching dataset (or worker) restores that scope's preparation state.
  const prepareScope = `${datasetId}|${trainingWorker ?? ''}`;
  const [prepareScopeSeen, setPrepareScopeSeen] = useState<string | null>(null);
  if (prepareScopeSeen !== prepareScope) {
    setPrepareScopeSeen(prepareScope);
    setPrepare(readPrepare());
    setPrepareManifest(readStored<string>(`${PREP_KEY}${datasetId}:manifest`, ''));
    setPrepareJob(null);
    setAppliedPrepareJobId(readStored<string>(`${PREP_KEY}${datasetId}:applied`, ''));
  }
  // The dataset's own manifest always wins, including when it arrives late.
  // Self-converging: once applied, `prepare.legacyManifest` equals it.
  if (legacyManifest && prepare.legacyManifest !== legacyManifest) {
    setPrepare((previous) => ({ ...previous, legacyManifest }));
  }
  // The server's recommendation seeds the form. Render-time, keyed on the
  // answer's identity and scope: a refetch of the same answer leaves the user's
  // edits alone, and a dataset/worker switch re-seeds once.
  const prepareDefaults = prepareQuery.data?.defaults;
  const defaultsScope = `${datasetId}|${trainingWorker ?? ''}`;
  const [prepareDefaultsSeen, setPrepareDefaultsSeen] = useState<{
    scope: string;
    defaults: unknown;
  } | null>(null);
  if (
    prepareDefaults &&
    (!prepareDefaultsSeen ||
      prepareDefaultsSeen.scope !== defaultsScope ||
      prepareDefaultsSeen.defaults !== prepareDefaults)
  ) {
    setPrepareDefaultsSeen({ scope: defaultsScope, defaults: prepareDefaults });
    const defaults = prepareDefaults;
    // A saved path with the default's file name in another folder is the same
    // model from before a data-folder move, so the installed default wins.
    const fileName = (file: string) => file.split(/[\\/]/).pop()?.toLowerCase() ?? '';
    const takeDefault = (saved: unknown, value: unknown) =>
      typeof value === 'string' &&
      (!saved ||
        (typeof saved === 'string' && saved !== value && fileName(saved) === fileName(value)));
    setPrepare((previous) => ({
      ...previous,
      ...Object.fromEntries(
        Object.entries(defaults).filter(
          ([key, value]) =>
            key !== 'models' && takeDefault(previous[key as keyof PrepareForm], value),
        ),
      ),
      // The model paths are provenance only (preparation runs none of them),
      // and the server names what made the cache: show its answer, never a
      // path saved before the cache was re-made.
      models: { ...previous.models, ...defaults.models },
    }));
  }
  useEffect(() => {
    if (typeof window !== 'undefined') {
      writeStored(`${PREP_KEY}${datasetId}`, prepare);
      if (prepareJob) writeStored(`${PREP_KEY}${datasetId}:job`, prepareJob.id);
      if (prepareManifest) writeStored(`${PREP_KEY}${datasetId}:manifest`, prepareManifest);
      writeStored(`${PREP_KEY}${datasetId}:applied`, appliedPrepareJobId);
    }
  }, [datasetId, prepare, prepareJob, prepareManifest, appliedPrepareJobId]);
  // A finished preparation is adopted once: the checkpoint it wrote and the
  // manifest it produced belong in the form. Self-converging through the
  // applied-job id, so render-time is enough.
  if (prepareJob?.status === 'done' && prepareManifest && appliedPrepareJobId !== prepareJob.id) {
    setForm((previous) => ({
      ...previous,
      checkpoint: previous.method === 'fixed-recipe' ? '' : prepare.checkpoint,
      dataset: prepareManifest,
    }));
    setAppliedPrepareJobId(prepareJob.id);
  }
  // No onError: errors set the card's error line (sole notifier).
  const prepareMut = useMutation({
    mutationFn: async () => {
      const result = await startYue2AitkPrepare(
        datasetId,
        {
          ...prepare,
          lyricTiming: form.method === 'fixed-recipe' ? false : lyricTiming,
          ...(form.method === 'fixed-recipe'
            ? { captionGrammar: 'fixed-recipe' as const, base: form.base }
            : {}),
        },
        { worker: trainingWorker },
      );
      return { result, job: await client.query(trainingQueries.job(trainingWorker, result.jobId)) };
    },
    onSuccess: (r) => {
      setPrepareManifest(r.result.manifest);
      setAppliedPrepareJobId('');
      setPrepareJob(r.job);
      void trainingWritePlan(client, trainingWorker);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  return {
    prepare,
    setPrepare,
    prepareQuery,
    bases,
    defaultBase,
    defaultDevice,
    nvidiaGpus,
    prepareJob,
    setPrepareJob,
    prepareManifest,
    defaultsAvailable,
    missingDefaults,
    refreshDefaults,
    prepareMut,
  };
}
