// useCoverCleanup.tsx — Cover Studio: extracted from CoverStudio.tsx.

import { useCallback } from 'react';
import { useCoverStemsStore } from '../../../stores/coverStemsStore';
import { failManualQueueItem } from '@/stores/audioGenQueueStore';
import { StudioDraftPicker } from '@/components/shared/overlays/StudioDraftPicker';
import { Fold } from '@/components/shared/controls/Fold';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import { errorMessage } from '@/utils/format/errorMessage';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';
import type { useCoverPersist } from './useCoverPersist';
import type { useCoverArtistPresets } from './useCoverArtistPresets';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep> &
  ReturnType<typeof useCoverPersist> &
  ReturnType<typeof useCoverArtistPresets>,
  't' | 'token' | 'leadSheetMode' | 'sourceMode' | 'setSourceMode' | 'coverRenderJobRef' | 'setSongArtist' | 'setSongTitle' | 'setLyrics' | 'setLyricsSource' | 'setDatasetAnalysis' | 'setSheetScoreSource' | 'setChordQuality' | 'setLeadSheetSource' | 'setSourceFileName' | 'sourceAudioUrl' | 'setSourceAudioUrl' | 'setSourceAssetId' | 'setCoverDraftId' | 'setCoverDraftRevision' | 'setSourceSongId' | 'setMetadata' | 'setAnalysis' | 'sourceLookupRef' | 'coverWorkflowJobRef' | 'setBpmCorrection' | 'setBpmOverride' | 'setKeyOverride' | 'setSelectedArtistId' | 'setSelectedPreset' | 'setArtistCaption' | 'sheetRequestRef' | 'setSheetPreparing' | 'setSheetError' | 'setSheetAbc' | 'setScoreSections' | 'setSheetAudioUrl' | 'setApprovedSheet' | 'queueItemId' | 'sepLevel' | 'startStemSeparation' | 'clearStems' | 'showToastRef' | 'captionRequestRef' | 'captionJobRef' | 'draft' | 'applyDraft' | 'presetRequestRef'
>;

export function useCoverCleanup(st: Deps) {
  const {
  t, token, leadSheetMode, sourceMode, setSourceMode, coverRenderJobRef, setSongArtist,
  setSongTitle, setLyrics, setLyricsSource, setDatasetAnalysis, setSheetScoreSource,
  setChordQuality, setLeadSheetSource, setSourceFileName, sourceAudioUrl, setSourceAudioUrl,
  setSourceAssetId, setCoverDraftId, setCoverDraftRevision, setSourceSongId, setMetadata,
  setAnalysis, sourceLookupRef, coverWorkflowJobRef, setBpmCorrection, setBpmOverride,
  setKeyOverride, setSelectedArtistId, setSelectedPreset, setArtistCaption, sheetRequestRef,
  setSheetPreparing, setSheetError, setSheetAbc, setScoreSections, setSheetAudioUrl,
  setApprovedSheet, queueItemId, sepLevel, startStemSeparation, clearStems, showToastRef,
  captionRequestRef, captionJobRef, draft, applyDraft, presetRequestRef,
  } = st;
  // Cancel the currently-running cover. The poll sees the cancelled status,
  // resolves, and the queue advances to the next item.
  const handleCancel = async () => {
    let cancelled = false;
    if (coverRenderJobRef.current && token) {
      try {
        await workflowApi.cancel(coverRenderJobRef.current);
        cancelled = true;
      } catch {
        /* best-effort cleanup; nothing to report */
      }
    }
    // Only claim cancellation when the server confirmed it — a failed cancel
    // leaves the job running, and the queue item must stay in flight.
    if (queueItemId && cancelled) failManualQueueItem(queueItemId, 'Cancelled by user');
  };

  const handleClearSource = () => {
    sourceLookupRef.current++;
    captionRequestRef.current++;
    if (captionJobRef.current && token)
      void workflowApi.cancel(captionJobRef.current).catch(() => {});
    if (coverWorkflowJobRef.current && token)
      void workflowApi.cancel(coverWorkflowJobRef.current).catch(() => {});
    setSourceAssetId('');
    setCoverDraftId('');
    setCoverDraftRevision(0);
    setLeadSheetSource(null);
    setChordQuality(null);
    setSourceFileName('');
    setSourceAudioUrl('');
    setSourceSongId('');
    setMetadata(null);
    setAnalysis(null);
    setSongArtist('');
    setSongTitle('');
    setLyrics('');
    setLyricsSource(null);
    setDatasetAnalysis(false);
    setSheetScoreSource(null);
    setBpmCorrection(1);
    setBpmOverride(null);
    setKeyOverride(null);
    // Clear stems too — releases the split job server-side.
    clearStems();
  };

  const selectSourceMode = (mode: 'audio' | 'musicxml') => {
    if (mode === sourceMode) return;
    handleClearSource();
    sheetRequestRef.current++;
    setApprovedSheet(null);
    setSheetAbc('');
    setScoreSections([]);
    setSheetAudioUrl('');
    setSheetError('');
    setSheetPreparing(false);
    setSourceMode(mode);
  };

  const handleClearArtist = () => {
    presetRequestRef.current++;
    setSelectedArtistId(null);
    setSelectedPreset(null);

    setArtistCaption('');
  };


  // ── SuperSep handlers ──
  // Split + poll now runs inside coverStemsStore.startSeparation, so it keeps
  // going to completion even if the user leaves Cover Studio mid-split (#135).
  const handleSeparate = useCallback(async () => {
    if (!sourceAudioUrl) {
      showToastRef.current(t('cover.uploadAudioFirst'));
      return;
    }
    try {
      await startStemSeparation(sourceAudioUrl, sepLevel);
      const count = useCoverStemsStore.getState().sepStems?.length ?? 0;
      showToastRef.current(t('cover.separatedIntoStems', { count }));
    } catch (err) {
      showToastRef.current(`Separation failed: ${errorMessage(err)}`);
    }
  }, [sepLevel, showToastRef, sourceAudioUrl, startStemSeparation, t]);

  // Drafts sit under Generate in whichever settings column is showing.
  const draftsFold = (
    <Fold title="Drafts" storageKey="cover-studio-fold-drafts">
      <StudioDraftPicker
        control={draft}
        textKey="cover-studio-songTitle"
        apply={applyDraft}
        namedSave={leadSheetMode}
        inline
      />
    </Fold>
  );


  return {
    handleCancel, handleClearSource, selectSourceMode, handleClearArtist, handleSeparate,
    draftsFold,
  };
}
