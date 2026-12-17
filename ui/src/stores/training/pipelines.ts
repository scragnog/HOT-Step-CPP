// pipelines.ts — the pipeline queue slice.

import { queryClient } from '@/queries/client';
import { keysPlan, writeAndInvalidate } from '@/queries/writes';
import { trainingQueries as tq } from '@/queries/training-data/queries';
import * as trainingApi from '@/services/trainingApi';
import type { StartPipelineInput } from '@/services/trainingApi';
import { workerCommand } from './runtime';
import type { GetState, SetState } from './types';

export function createPipelineSlice(set: SetState, get: GetState) {
  return {
    startPipeline: async (input: StartPipelineInput) => {
      const worker = get().trainingWorker;
      const pipeline = await writeAndInvalidate(
        queryClient,
        () => trainingApi.startPipeline(input, { worker }),
        keysPlan(tq.pipelines(worker).queryKey),
      );
      return pipeline;
    },
    cancelPipeline: (id: string) =>
      workerCommand(set, get, (t) => trainingApi.cancelPipeline(id, t), 'pipelines'),
    pausePipeline: (id: string) =>
      workerCommand(set, get, (t) => trainingApi.pausePipeline(id, t), 'pipelines'),
    resumePipeline: (id: string) =>
      workerCommand(set, get, (t) => trainingApi.resumePipeline(id, t), 'pipelines'),
    deletePipelineRecord: (id: string, withDatasets: boolean) =>
      workerCommand(
        set,
        get,
        (t) => trainingApi.deletePipelineRecord(id, withDatasets, t),
        'pipelines',
      ),
    clearFailedPipelines: (ids: string[]) =>
      workerCommand(set, get, (t) => trainingApi.clearFailedPipelines(ids, t), 'pipelines'),
    clonePipeline: (id: string) =>
      workerCommand(set, get, (t) => trainingApi.clonePipeline(id, t), 'pipelines'),
  };
}
