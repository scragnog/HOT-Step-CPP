// useCoverSheetPrep.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useState, useEffect, useMemo, useRef } from 'react';
import { type PrepareV2 } from '@/utils/lyrics/yue2Prepare';
import { normalizeAbc } from '../../../../../server/src/contracts/yue2Prepare';
import { useLatest } from '@/hooks/useLatest';
import { useBackendStore } from '@/stores/backendStore';
import { fetchYue2CaptionSource } from '@/utils/lyrics/yue2CaptionSource';
import { yue2CoverApi, type Yue2ScoreSection } from '@/services/yue2CoverApi';
import { useYue2Prepare, type PrepareCut } from '../build/useYue2Prepare';
import { coverCaptionAdapter } from '../model/coverArtists';
import { useCoverCaptionLlm } from './useCoverCaptionLlm';
import type { useCoverStudioState } from './useCoverStudioState';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState>,
  'token' | 'yue2Mode' | 'useOriginalRecording' | 'leadSheetMode' | 'sourceMode' | 'lyrics' | 'setSheetScoreSource' | 'setChordQuality' | 'sourceAudioUrl' | 'sourceAssetId' | 'coverDraftId' | 'coverDraftRevision' | 'setCoverDraftRevision' | 'renderMode' | 'yue2Ar' | 'yue2Nar' | 'selectedArtistId' | 'setArtistCaption' | 'selectedYue2LyricsSetId' | 'yue2Albums' | 'captionTrackSet' | 'setCaptionTrackSet' | 'sheetRequestRef' | 'setSheetPreparing' | 'setSheetError' | 'sheetAbc' | 'setSheetAbc' | 'setScoreSections' | 'setSheetAudioUrl' | 'setApprovedSheet' | 'advancedMode' | 'sourceKey' | 'sourceKeyRef' | 'sourceResetKeyRef' | 'skipSourceResetRef' | 'showToast'
>;

export function useCoverSheetPrep(st: Deps) {
  const {
  token, yue2Mode, useOriginalRecording, leadSheetMode, sourceMode, lyrics, setSheetScoreSource,
  setChordQuality, sourceAudioUrl, sourceAssetId, coverDraftId, coverDraftRevision,
  setCoverDraftRevision, renderMode, yue2Ar, yue2Nar, selectedArtistId, setArtistCaption,
  selectedYue2LyricsSetId, yue2Albums, captionTrackSet, setCaptionTrackSet, sheetRequestRef,
  setSheetPreparing, setSheetError, sheetAbc, setSheetAbc, setScoreSections, setSheetAudioUrl,
  setApprovedSheet, advancedMode, sourceKey, sourceKeyRef, sourceResetKeyRef, skipSourceResetRef,
  showToast,
  } = st;
  // ── Cover caption LLM ──
  // The caption the render is steered by, its waterfall and the regenerate
  // mutation are hooks/useCoverCaptionLlm; it is called here because the
  // node's caption job is keyed on the source.
  const {
    coverCaptionProvider,
    coverCaptionModel,
    handleCoverProviderChange,
    handleCoverModelChange,
    isGeneratingCaption,
    handleRegenerateCaption,
    captionRequestRef,
    captionJobRef,
    fillCaption,
  } = useCoverCaptionLlm({
    token,
    coverDraftId,
    coverDraftRevision,
    setCoverDraftRevision,
    sourceKey,
    sourceKeyRef,
    sourceAssetId,
    advancedMode,
    useOriginalRecording,
    selectedArtistId,
    setArtistCaption,
    // `showToast` is declared below; the hook only calls this after a render.
    toast: (message) => showToast(message),
  });
  // The score change, as the Prepare document's edits make it: the rest of the
  // studio follows (the score needs approving again, its sections are re-read).
  const changeSheetAbc = (value: string) => {
    sheetRequestRef.current += 1;
    setSheetPreparing(false);
    setSheetAbc(value);
    setScoreSections([]);
    setSheetScoreSource(null);
    setApprovedSheet(null);
  };
  // Prepare's document: the score's structure, then the lyrics assigned to
  // its sections. It owns the score while it is edited, and each edit reaches
  // sheetAbc through `changeSheetAbc`; a score that arrives from elsewhere (a
  // transcription, an import, a dataset sidecar) starts a new document. Cuts
  // live in the document's hook.
  const prep = useYue2Prepare({
    sourceKey,
    abc: sheetAbc,
    lyrics,
    hasRecording: sourceMode === 'audio' && !!sourceAudioUrl,
    onAbcChange: changeSheetAbc,
  });
  const docAbc = prep.doc.abc;
  // The preparation a replacing score pushed aside, to bring back.
  const [replaced, setReplaced] = useState<{
    doc: PrepareV2;
    cuts: PrepareCut[];
    sourceKey: string;
  } | null>(null);
  // A score from outside the document replaces it, so the two never disagree:
  // sheetAbc, the approval and the sections follow in this same handler. Nothing
  // watches sheetAbc, and a document edit is the only writer the other way.
  const adoptScore = (value: string) => {
    if (normalizeAbc(value) === docAbc) return;
    if (value.trim() && docAbc) setReplaced({ doc: prep.doc, cuts: prep.cuts, sourceKey });
    prep.restoreDraft({}, { sourceKey, abc: value, lyrics });
    changeSheetAbc(value);
  };
  // A transcription result becomes the score only when it arrives: a retry that fails or is cancelled
  // leaves the current preparation alone. A different score replaces the document (recoverable above)
  // and needs approving again; the same one changes nothing.
  const acceptTranscript = (abc: string, sections: Yue2ScoreSection[]) => {
    adoptScore(abc);
    setScoreSections(sections);
  };
  const pendingDraftRef = useRef<Record<string, unknown> | null>(null);
  const prepRef = useLatest(prep);
  const sheetAbcRef = useLatest(sheetAbc);
  const lyricsRef = useLatest(lyrics);
  useEffect(() => {
    // A restored draft whose source key arrives a render later.
    if (!pendingDraftRef.current) return;
    const fields = pendingDraftRef.current;
    pendingDraftRef.current = null;
    prepRef.current.restoreDraft(fields, { sourceKey, abc: sheetAbcRef.current, lyrics: lyricsRef.current });
  }, [sourceKey, prepRef, sheetAbcRef, lyricsRef]);
  useEffect(() => {
    if (sourceResetKeyRef.current === sourceKey) return;
    sourceResetKeyRef.current = sourceKey;
    if (skipSourceResetRef.current) {
      skipSourceResetRef.current = false;
      return;
    }
    sheetRequestRef.current += 1;
    setApprovedSheet(null);
    setSheetAbc('');
    setScoreSections([]);
    setSheetAudioUrl('');
    setSheetError('');
    setSheetPreparing(false);
    setSheetScoreSource(null);
    setChordQuality(null);
  }, [
    sourceKey,
    token,
    setApprovedSheet,
    setChordQuality,
    setScoreSections,
    setSheetAbc,
    setSheetAudioUrl,
    setSheetScoreSource,
    setSheetError,
    setSheetPreparing,
    sheetRequestRef,
    skipSourceResetRef,
    sourceResetKeyRef,
  ]);

  useEffect(() => {
    if (!yue2Mode || !token) return;
    void useBackendStore.getState().fetchModels('yue2');
  }, [yue2Mode, token]);

  // Which adapter's dataset captions this render can offer: the album's own in
  // artist mode, the picked one otherwise. No adapter, no dataset captions.
  const captionAdapter = useMemo(
    () =>
      coverCaptionAdapter({
        yue2Mode,
        renderMode,
        albums: yue2Albums,
        lyricsSetId: selectedYue2LyricsSetId,
        ar: yue2Ar,
        nar: yue2Nar,
      }),
    [yue2Mode, renderMode, yue2Ar, yue2Nar, yue2Albums, selectedYue2LyricsSetId],
  );
  const captionTracks =
    captionTrackSet.adapter === captionAdapter ? captionTrackSet.tracks : [];

  useEffect(() => {
    if (!captionAdapter) return;
    let live = true;
    void fetchYue2CaptionSource({ adapter: captionAdapter }).then((result) => {
      if (live) setCaptionTrackSet({ adapter: captionAdapter, tracks: result.tracks });
    });
    return () => {
      live = false;
    };
  }, [captionAdapter, setCaptionTrackSet]);

  useEffect(() => {
    if (!leadSheetMode || !token || !sheetAbc.trim()) return;
    let live = true;
    const timer = setTimeout(() => {
      // The sections only: the lyrics are paired with them by Prepare's own check.
      void yue2CoverApi
        .reviewSections(sheetAbc, '')
        .then((review) => {
          if (live) setScoreSections(review.sections);
        })
        .catch(() => {});
    }, 250);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [leadSheetMode, token, sheetAbc, setScoreSections]);


  return {
    coverCaptionProvider, coverCaptionModel, handleCoverProviderChange, handleCoverModelChange,
    isGeneratingCaption, handleRegenerateCaption, captionRequestRef, captionJobRef, fillCaption,
    changeSheetAbc, prep, replaced, setReplaced, adoptScore, acceptTranscript, pendingDraftRef,
    captionTracks,
  };
}
