import type { GenerationParams } from '@/types';

export type StormMode = 'sequential' | 'continuous' | 'dj' | 'drift';

export interface StormPageProps {
  onGenerate: (params: Partial<GenerationParams>) => void;
  activeJobCount: number;
}
