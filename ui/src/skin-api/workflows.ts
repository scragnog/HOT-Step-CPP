import { useReferenceTracks as useSharedReferences } from '../queries/global-models/hooks';
import { apiClient } from '../services/httpClient';
import { yue2CoverApi } from '../services/yue2CoverApi';
import { generateApi } from '../services/api';

export type { Yue2CoverSourceInput, Yue2ScorePlan, Yue2BuildSession, Yue2BuildTake, Yue2Arrangement } from '../services/yue2CoverApi';
export type { ReferenceEntry as SkinReferenceTrack } from '../../../server/src/contracts/mastering';

/** Shared reference catalogue and its upload/delete mutations. */
export function useReferenceTracks() {
  const { references, refresh, upload, remove, uploading, deleting, query } = useSharedReferences();
  return { references, refresh, upload: upload.mutateAsync, remove: remove.mutateAsync, uploading, deleting, loading: query.isLoading, error: query.error };
}

export interface SkinRecording { fileId: string; audioUrl: string; length: number }

/** Upload a recording and read its duration in seconds from browser metadata. */
export async function uploadRecording(file: File): Promise<SkinRecording> {
  const url = URL.createObjectURL(file);
  let length: number;
  try {
    length = await new Promise<number>((resolve, reject) => {
      const audio = new Audio();
      audio.preload = 'metadata';
      audio.onloadedmetadata = () => Number.isFinite(audio.duration) && audio.duration > 0
        ? resolve(audio.duration) : reject(new Error('Recording duration is unavailable'));
      audio.onerror = () => reject(new Error('Could not read recording duration'));
      audio.src = url;
    });
  } finally { URL.revokeObjectURL(url); }
  const result = await apiClient.upload<{ audio_url: string; asset_id: string }>('/upload/audio', [{ field: 'audio', file }]);
  return { fileId: result.asset_id, audioUrl: result.audio_url, length };
}

/** YuE2 score and server-owned build session commands. */
export const yue2 = {
  generateScore: generateApi.yue2Plan,
  planScore: yue2CoverApi.planScoreSections,
  buildStart: yue2CoverApi.buildStart,
  buildGet: yue2CoverApi.buildGet,
  buildPlan: yue2CoverApi.buildPlan,
  buildGenerate: yue2CoverApi.buildGenerate,
  buildCancel: yue2CoverApi.buildCancel,
  buildKeep: yue2CoverApi.buildKeep,
  buildUndo: yue2CoverApi.buildUndo,
  buildDelete: yue2CoverApi.buildDelete,
  buildPreview: yue2CoverApi.buildPreview,
  buildDeleteAll: yue2CoverApi.buildDeleteAll,
};
