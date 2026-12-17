import type { PipelineStage, TrainingDatasetSummary } from '@/services/trainingApi';
import { PIPELINE_STAGES } from '@/services/trainingApi';
import { baseName } from '@/utils/paths/baseName';

export interface FolderRow {
  path: string;
  name: string;
  audioFiles: number | null; // null = not scanned yet
  scanning: boolean;
  scanError: string | null;
  checked: boolean;
}

export const STAGE_LABEL_KEYS: Record<PipelineStage, string> = {
  label: 'trainingStudio.batch.stageLabel',
  build: 'trainingStudio.batch.stageBuild',
  preprocess: 'trainingStudio.batch.stagePreprocess',
  'train-dit': 'trainingStudio.batch.stageTrainDit',
  'train-lm': 'trainingStudio.batch.stageTrainLm',
  'lyric-studio': 'trainingStudio.batch.stageLyricStudio',
};

export const STAGE_INFO_KEYS: Record<PipelineStage, string> = {
  label: 'trainingStudio.batch.stageLabelInfo',
  build: 'trainingStudio.batch.stageBuildInfo',
  preprocess: 'trainingStudio.batch.stagePreprocessInfo',
  'train-dit': 'trainingStudio.batch.stageTrainDitInfo',
  'train-lm': 'trainingStudio.batch.stageTrainLmInfo',
  'lyric-studio': 'trainingStudio.batch.stageLyricStudioInfo',
};

// Every stage is on by default EXCEPT train-lm: planner-LM adapters have been
// hurting more than helping next to a trained DiT adapter, so a bulk run no
// longer trains one unless it is ticked back on.
const STAGES_OFF_BY_DEFAULT: PipelineStage[] = ['train-lm'];

export function defaultStages(): Record<PipelineStage, boolean> {
  return Object.fromEntries(
    PIPELINE_STAGES.map((s) => [s, !STAGES_OFF_BY_DEFAULT.includes(s)]),
  ) as Record<PipelineStage, boolean>;
}

export function basename(dir: string): string {
  return baseName(dir.replace(/[\\/]+$/, '')) || dir;
}

export type DatasetDirMap = Map<string, TrainingDatasetSummary>;
