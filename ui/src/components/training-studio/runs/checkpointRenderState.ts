// checkpointRenderState.ts — the mutation key a checkpoint render is filed
// under, and the state the ladder reads back for it. Kept out of
// CheckpointLadder.tsx so that file only exports components (fast refresh).
import { hashKey, useMutationState } from '@tanstack/react-query';
import { errorMessage } from '@/utils/format/errorMessage';

const checkpointRenderPrefix = ['checkpoint-preview-render'] as const;

export function checkpointRenderKey(family: 'minimax-m3' | 'yue2' | 'flash', datasetId: string, run: string) {
  return [...checkpointRenderPrefix, family, datasetId, run] as const;
}

/** The app-wide mutation cache keeps the render request alive across tab switches. */
export function useCheckpointRenderState(mutationKey: ReturnType<typeof checkpointRenderKey>) {
  const renders = useMutationState({
    filters: { mutationKey: checkpointRenderPrefix },
    select: ({ state, options }) => ({
      key: hashKey(options.mutationKey ?? []),
      step: typeof state.variables === 'number' ? state.variables : null,
      status: state.status,
      error: state.error,
    }),
  });
  const key = hashKey(mutationKey);
  const latest = renders.filter((render) => render.key === key).at(-1);
  return {
    rendering: latest?.status === 'pending' ? latest.step : null,
    renderError:
      latest?.status === 'error' && latest.step !== null
        ? { step: latest.step, message: errorMessage(latest.error) }
        : null,
  };
}
