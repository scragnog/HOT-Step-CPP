// useRefineRunAdmin.ts — the two things the Refine panel does to a run it is
// not training: delete it, and mark its ladder reviewed as complete.
//
// Both invalidate through the training query manager and both have to clear
// the panel's two selections when the run they name goes away, so they travel
// together and stay out of the start/use-rung pipeline.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';
import { trainingWritePlan } from '@/queries/training-runs/queries';
import { deleteYue2AitkRun, setYue2ReviewComplete, type Yue2AitkRunRecord } from '@/services/trainingApi';
import { errorMessage } from '@/utils/format/errorMessage';

export interface RefineRunAdminArgs {
  datasetId: string | null;
  runs: Yue2AitkRunRecord[];
  source: string;
  setSource: (id: string) => void;
  ladderRun: string;
  setLadderRun: (id: string) => void;
  setError: (msg: string) => void;
}

export function useRefineRunAdmin({
  datasetId,
  runs,
  source,
  setSource,
  ladderRun,
  setLadderRun,
  setError,
}: RefineRunAdminArgs) {
  const { t } = useTranslation();
  const client = useQueryClient();

  const removeMut = useMutation({
    mutationFn: async (v: { datasetId: string; jobId: string }) => {
      await deleteYue2AitkRun(v.datasetId, v.jobId);
      return v.jobId;
    },
    onSuccess: (jobId) => {
      if (source === jobId) setSource('');
      if (ladderRun === jobId) setLadderRun('');
      void trainingWritePlan(client, null);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  const remove = (jobId: string) => {
    const run = runs.find((r) => r.jobId === jobId);
    if (!datasetId || !run) return;
    void confirmAction(
      confirmDeleteEntity({
        entity: 'run',
        consequences: [`${run.checkpoints.length} checkpoint(s)`],
        message: t(
          'trainingStudio.refine.deleteConfirm',
          'Delete this run and its {{n}} checkpoint(s) from disk? Scores you entered are kept.',
          { n: run.checkpoints.length },
        ),
      }),
    ).then((ok) => {
      if (!ok) return;
      setError('');
      removeMut.mutate({ datasetId, jobId });
    });
  };

  // "Reviewing complete": the winner is found, the other rungs need no scores.
  // The Review phase then lists the ladder as scored, ready for Finish scored.
  const reviewedMut = useMutation({
    mutationFn: async (v: { datasetId: string; ladderRun: string; complete: boolean }) => {
      await setYue2ReviewComplete(v.datasetId, v.ladderRun, v.complete);
      return v.ladderRun;
    },
    onSuccess: () => {
      void trainingWritePlan(client, null);
    },
    onError: (err) => setError(errorMessage(err)),
  });
  const toggleReviewed = () => {
    if (!datasetId || !ladderRun) return;
    reviewedMut.mutate({
      datasetId,
      ladderRun,
      complete: !runs.find((r) => r.jobId === ladderRun)?.reviewComplete,
    });
  };

  return {
    remove,
    deletingJobId: removeMut.isPending ? (removeMut.variables?.jobId ?? '') : '',
    toggleReviewed,
    reviewedPending: reviewedMut.isPending,
  };
}
