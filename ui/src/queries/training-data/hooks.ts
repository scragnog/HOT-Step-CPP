// hooks.ts — observers a component cannot express as a plain factory call.
//
// A factory in the component is the default (convention 12); a hook lives in
// its area slice once several components need the same scope resolution.

import { useQuery } from '@tanstack/react-query';
import { useTrainingStore } from '@/stores/trainingStore';
import { trainingQueries } from './queries';

/** The training worker's capabilities, observed by every panel that gates on
 *  them. Worker-scoped: switching the studio's worker re-keys the read, so an
 *  answer from the machine being left can never gate the one now selected. */
export function useTrainingCapabilities() {
  const worker = useTrainingStore((s) => s.trainingWorker);
  return useQuery(trainingQueries.capabilities(worker));
}

/** The worker's dataset list, observed by everything that renders it (grid,
 *  pickers, batch wizards). The store keeps no copy: a write from anywhere
 *  reaches every reader through this one cache entry. */
export function useTrainingDatasets() {
  const worker = useTrainingStore((s) => s.trainingWorker);
  return useQuery(trainingQueries.datasets(worker));
}
