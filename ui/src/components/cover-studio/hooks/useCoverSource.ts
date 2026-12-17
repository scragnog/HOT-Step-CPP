// useCoverSource.ts — Cover Studio's source seam: which file, asset or library
// track the studio is covering, the workflow document opened from it, and the
// counters that decide whether an in-flight load is still the current one.
//
// The two load paths stay in the component: the upload pipeline and the "send
// to Cover" effect each reset the song details, the score and the stems, so they
// coordinate five seams rather than this one. What they all write lives here,
// and so does the one server call that turns an asset into a cover document.
//
// A state value's key is the storage key's tail: `sourceAudioUrl` is
// `cover-studio-sourceAudioUrl`, so moving a field here cannot drop a draft.

import { useRef, useState } from 'react';
import { useAuth } from '@/context/AuthContext';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useUpload } from '@/queries/writes';
import { useCoverState } from './useCoverState';
import {
  coverWorkflowApi,
  waitForCoverJob,
  type CoverDraftResult,
} from '@/services/coverWorkflowApi';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import { yue2CoverApi } from '@/services/yue2CoverApi';
import { readLeadSheetSource } from '../lyrics/leadSheetSource';
import type { CoverLeadSheetSource } from '../../../../../server/src/contracts/studioWorkflows';
import type { AudioMetadata, AudioAnalysis } from '../source/coverStudioUtils';

interface CoverSourceDeps {
  /** The score seam's source label; the workflow document names it on open. */
  onLeadSheetSource: (source: CoverLeadSheetSource | null) => void;
}

export function useCoverSource({ onLeadSheetSource }: CoverSourceDeps) {
  const { token } = useAuth();
  const [sourceFileName, setSourceFileName] = useCoverState<string>('sourceFileName', '');
  const [sourceAudioUrl, setSourceAudioUrl] = useCoverState<string>('sourceAudioUrl', '');
  const [sourceAssetId, setSourceAssetId] = useCoverState<string>('sourceAssetId', '');
  const [coverDraftId, setCoverDraftId] = useCoverState<string>('coverDraftId', '');
  const [coverDraftRevision, setCoverDraftRevision] = useCoverState<number>('coverDraftRevision', 0);
  const coverWorkflowJobRef = useRef('');
  const [sourceSongId, setSourceSongId] = useCoverState<string>('sourceSongId', '');
  const [metadata, setMetadata] = useCoverState<AudioMetadata | null>('metadata', null);
  const [analysis, setAnalysis] = useCoverState<AudioAnalysis | null>('analysis', null);
  const [useDetectedDetails, setUseDetectedDetails] = usePersistedState(
    'hs-cover-use-detected-details',
    true,
  );
  const uploadMut = useUpload<{ audio_url?: string; asset_id?: string }>();
  const isUploading = uploadMut.isPending;
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [sourceChanging, setSourceChanging] = useState(false);
  const sourceChangeRef = useRef(false);
  const sourceHydratedRef = useRef('');
  const sourceLookupRef = useRef(0);
  const lyricEditRef = useRef(0);
  const instrumentalEditRef = useRef(0);

  /** Opens (or re-opens) the workflow's cover document for an uploaded asset.
   *  `lookup` is the source generation the caller captured: a load that was
   *  superseded returns null instead of writing the new source's document. */
  const openUploadedAsset = async (
    assetId: string,
    lookup: number,
    cached?: {
      metadata: AudioMetadata;
      analysis: AudioAnalysis;
    },
    choice?: CoverLeadSheetSource,
    existing?: { documentId: string; revision: number },
  ): Promise<CoverDraftResult | null> => {
    if (!token || !assetId) return null;
    if (existing && !choice) {
      const { document } = await workflowApi.getDocument(existing.documentId);
      choice =
        readLeadSheetSource(document.data.leadSheetSource) ??
        (await yue2CoverApi.readiness()).source;
      if (!choice) throw new Error('The lead-sheet source is still loading');
    }
    const { job } =
      existing && choice
        ? await coverWorkflowApi.source(existing.documentId, existing.revision, choice, assetId)
        : await coverWorkflowApi.open(assetId, cached, choice);
    coverWorkflowJobRef.current = job.id;
    try {
      const done = await waitForCoverJob(job.id, () => sourceLookupRef.current !== lookup);
      if (sourceLookupRef.current !== lookup) return null;
      const result = done.result as CoverDraftResult;
      sourceHydratedRef.current = result.documentId;
      setCoverDraftId(result.documentId);
      setCoverDraftRevision(result.revision);
      onLeadSheetSource(result.leadSheetSource ?? null);
      return result;
    } finally {
      if (coverWorkflowJobRef.current === job.id) coverWorkflowJobRef.current = '';
    }
  };

  return {
    sourceFileName,
    setSourceFileName,
    sourceAudioUrl,
    setSourceAudioUrl,
    sourceAssetId,
    setSourceAssetId,
    coverDraftId,
    setCoverDraftId,
    coverDraftRevision,
    setCoverDraftRevision,
    sourceSongId,
    setSourceSongId,
    metadata,
    setMetadata,
    analysis,
    setAnalysis,
    useDetectedDetails,
    setUseDetectedDetails,
    uploadMut,
    isUploading,
    isAnalyzing,
    setIsAnalyzing,
    sourceChanging,
    setSourceChanging,
    sourceChangeRef,
    sourceHydratedRef,
    sourceLookupRef,
    lyricEditRef,
    instrumentalEditRef,
    coverWorkflowJobRef,
    openUploadedAsset,
  };
}
