// useCoverStudio.ts — Cover Studio's hook chain and shared state type.

import type { Song } from '@/types';
import { useCoverStudioState } from './useCoverStudioState';
import { useCoverSheetPrep } from './useCoverSheetPrep';
import { useCoverPersist } from './useCoverPersist';
import { useCoverMetadata } from './useCoverMetadata';
import { useCoverSourceActions } from './useCoverSourceActions';
import { useCoverArtistPresets } from './useCoverArtistPresets';
import { useCoverSheetActions } from './useCoverSheetActions';
import { useCoverGenerationHelpers } from './useCoverGenerationHelpers';
import { useCoverBuildFlow } from './useCoverBuildFlow';
import { useCoverCleanup } from './useCoverCleanup';

export interface CoverStudioProps {
  /** A library track to load as the cover source (from "Send to Cover Studio", #61). */
  coverSource?: { song: Song; timestamp: number } | null;
}

export function useCoverStudio(coverSource: CoverStudioProps['coverSource']) {
  const core = useCoverStudioState(coverSource);
  const s1 = { ...core, ...useCoverSheetPrep(core) };
  const s2 = { ...s1, ...useCoverPersist(s1) };
  const s3 = { ...s2, ...useCoverMetadata(s2) };
  const s4 = { ...s3, ...useCoverSourceActions(s3) };
  const s5 = { ...s4, ...useCoverArtistPresets(s4) };
  const s6 = { ...s5, ...useCoverSheetActions(s5) };
  const s7 = { ...s6, ...useCoverGenerationHelpers(s6) };
  const s8 = { ...s7, ...useCoverBuildFlow(s7) };
  return { ...s8, ...useCoverCleanup(s8) };
}

export type CoverStudioState = ReturnType<typeof useCoverStudio>;
