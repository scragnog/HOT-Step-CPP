// useSectionGenerate.ts — generate the next section
//
// Node works out the geometry, request and variants from the stored project
// plus this captured composer state (server/src/services/songBuilder/sectionOps.ts).
// The studio therefore sends the draft as values, not as a second opinion on
// where the section goes.
//
// Extracted from SongBuilder.tsx.

import { useMutation } from '@tanstack/react-query';
import { builderApi } from '@/services/api';
import type { BuilderDirection, BuilderProject } from '@/services/api';
import type { Song } from '@/types';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useBackendStore } from '@/stores/backendStore';
import { ApiError, HttpStatus } from '@/services/apiError';
import { errorMessage } from '@/utils/format/errorMessage';
import { getGenerationTimeoutMinutes } from '@/utils/audio/generationTimer';
import { readAppSettings } from '@/app/appSettings';
import { newId } from '@/utils/id';
import type { ProjectView } from './useSongCache';

/** The composer fields the request is built from. */
interface SectionComposerValues {
  direction: BuilderDirection;
  label: string;
  lyrics: string;
  lengthMode: 'bars' | 'seconds';
  bars: number;
  seconds: number;
  overlap: number;
  clipPoint: number | null;
  seedSectionId: string | null;
  seedStrength: number;
  previewMastering: boolean;
}

export interface SectionGenerateOptions {
  token: string | null;
  project: BuilderProject | null;
  headSong: Song | null;
  /** The head's duration to extend from; 0 when unknown. */
  headDuration: number;
  bpm: number;
  composer: SectionComposerValues;
  applyView(view: ProjectView): void;
  followSection(projectId: string, jobId: string): void;
  refresh(): Promise<void>;
  showToast(message: string): void;
  setGenerating(value: boolean): void;
  setProgress(value: number): void;
  setStage(value: string): void;
}

export function useSectionGenerate({
  token,
  project,
  headSong,
  headDuration,
  bpm,
  composer,
  applyView,
  followSection,
  refresh,
  showToast,
  setGenerating,
  setProgress,
  setStage,
}: SectionGenerateOptions) {
  const generateMut = useMutation({
    mutationFn: ({ projectId, revision }: { projectId: string; revision: number }) => {
      const engineParams: Record<string, unknown> = {
        ...useGlobalParamsStore.getState().getGlobalParams(),
      };
      if (typeof engineParams.generationTimeoutMinutes !== 'number')
        engineParams.generationTimeoutMinutes = getGenerationTimeoutMinutes();
      // "Keep Models in VRAM" is respected, never forced (see sectionOps.ts).
      const coResident = readAppSettings().coResident;
      return builderApi.generateSection(
        projectId,
        {
          idempotencyKey: newId(),
          expectedRevision: revision,
          expectedBackend: useBackendStore.getState().activeBackendId,
          direction: composer.direction,
          label: composer.label,
          lyrics: composer.lyrics,
          length:
            composer.lengthMode === 'bars' && bpm > 0
              ? { bars: composer.bars }
              : { seconds: composer.seconds },
          overlap: composer.overlap,
          clipPoint: composer.clipPoint,
          seedSectionId: composer.seedSectionId,
          seedStrength: composer.seedStrength,
          previewMastering: composer.previewMastering,
          coResident,
          headDuration: headDuration > 0 ? headDuration : undefined,
          engineParams,
        },
        { silent: true },
      );
    },
    onMutate: () => {
      setGenerating(true);
      setProgress(0);
      setStage('Queued…');
    },
    onSuccess: (v, { projectId }) => {
      applyView(v);
      followSection(projectId, v.jobId);
    },
    onError: async (e) => {
      setGenerating(false);
      setStage('');
      if (e instanceof ApiError && e.status === HttpStatus.conflict) {
        showToast(`${errorMessage(e)} Reloaded.`);
        await refresh().catch(() => {});
      } else showToast(`Generation failed: ${errorMessage(e)}`);
    },
  });

  const generate = () => {
    if (!token || !project) return;
    if (composer.direction !== 'first' && !headSong) {
      showToast('Choose a section first to extend from');
      return;
    }
    generateMut.mutate({ projectId: project.id, revision: project.revision });
  };

  return { generate };
}
