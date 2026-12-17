// useCoverSheetActions.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useMutation } from '@tanstack/react-query';
import { useState, useEffect, useRef, startTransition } from 'react';
import { apiClient } from '../../../services/httpClient';
import { yue2CoverApi } from '@/services/yue2CoverApi';
import { leadSheetScoreUpdate } from '../lyrics/leadSheetSource';
import { coverWorkflowApi, waitForCoverJob, type CoverDraftResult } from '@/services/coverWorkflowApi';
import { nextTempoFactor, scaledScoreBpmOf, scoreBpmOf, scoreDetailsDifferOf, scoreKeyOf, scoreTempoFactorOf } from '../model/coverScore';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import { errorMessage } from '@/utils/format/errorMessage';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep>,
  'token' | 'useOriginalRecording' | 'leadSheetMode' | 'sourceMode' | 'datasetAnalysis' | 'setSheetScoreSource' | 'setChordQuality' | 'setLeadSheetSource' | 'dettatoRepair' | 'sourceFileName' | 'sourceAudioUrl' | 'sourceAssetId' | 'coverDraftId' | 'setCoverDraftId' | 'coverDraftRevision' | 'setCoverDraftRevision' | 'sourceSongId' | 'analysis' | 'setAnalysis' | 'uploadMut' | 'isUploading' | 'isAnalyzing' | 'sourceChanging' | 'sourceChangeRef' | 'sourceHydratedRef' | 'coverWorkflowJobRef' | 'setBpmOverride' | 'setKeyOverride' | 'readiness' | 'selectedSource' | 'sheetRequestRef' | 'sheetPreparing' | 'setSheetPreparing' | 'setSheetError' | 'sheetAbc' | 'setScoreSections' | 'scoreTempoScale' | 'setScoreTempoScale' | 'sheetAudioUrl' | 'setSheetAudioUrl' | 'setApprovedSheet' | 'advancedMode' | 'sepJobId' | 'sepStems' | 'stemControls' | 'sourceKey' | 'sourceKeyRef' | 'showToast' | 'prep' | 'acceptTranscript'
>;

export function useCoverSheetActions(st: Deps) {
  const {
  token, useOriginalRecording, leadSheetMode, sourceMode, datasetAnalysis, setSheetScoreSource,
  setChordQuality, setLeadSheetSource, dettatoRepair, sourceFileName, sourceAudioUrl,
  sourceAssetId, coverDraftId, setCoverDraftId, coverDraftRevision, setCoverDraftRevision,
  sourceSongId, analysis, setAnalysis, uploadMut, isUploading, isAnalyzing, sourceChanging,
  sourceChangeRef, sourceHydratedRef, coverWorkflowJobRef, setBpmOverride, setKeyOverride,
  readiness, selectedSource, sheetRequestRef, sheetPreparing, setSheetPreparing, setSheetError,
  sheetAbc, setScoreSections, scoreTempoScale, setScoreTempoScale, sheetAudioUrl, setSheetAudioUrl,
  setApprovedSheet, advancedMode, sepJobId, sepStems, stemControls, sourceKey, sourceKeyRef,
  showToast, prep, acceptTranscript,
  } = st;
  const prepareYue2Source = async (): Promise<{
    sourceAudioUrl?: string;
    songId?: string;
    audioUrl: string;
    assetId?: string;
  }> => {
    if (!useOriginalRecording && advancedMode && sepStems?.length && sepJobId) {
      const { job } = await coverWorkflowApi.stems(
        sepJobId,
        stemControls.map((c) => ({ index: c.index, volume: c.volume, muted: c.muted })),
      );
      const mixed = (await waitForCoverJob(job.id, () => false)).result as {
        assetId: string;
        audioUrl: string;
      };
      return { sourceAudioUrl: mixed.audioUrl, audioUrl: mixed.audioUrl, assetId: mixed.assetId };
    }
    if (sourceSongId) return { songId: sourceSongId, audioUrl: sourceAudioUrl };
    return { sourceAudioUrl, audioUrl: sourceAudioUrl };
  };

  const handleTranscribe = async () => {
    if (!token || !sourceAudioUrl || sourceChangeRef.current) return;
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) {
      setSheetError('Source is still being prepared');
      return;
    }
    const key = sourceKey;
    const request = ++sheetRequestRef.current;
    let workflowId = '';
    setSheetError('');
    setSheetPreparing(true);
    try {
      if (coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        const { job } = await coverWorkflowApi.transcribe(
          coverDraftId,
          coverDraftRevision,
          !!sheetAbc,
          dettatoRepair,
        );
        workflowId = job.id;
        coverWorkflowJobRef.current = job.id;
        const done = await waitForCoverJob(
          job.id,
          () => sourceKeyRef.current !== key || sheetRequestRef.current !== request,
        );
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        const result = done.result as CoverDraftResult;
        setCoverDraftRevision(result.revision);
        const score = leadSheetScoreUpdate(result);
        setApprovedSheet(score.approved);
        acceptTranscript(score.abc, []);
        setSheetScoreSource(score.scoreSource);
        setChordQuality(score.chordQuality);
        setSheetAudioUrl(sourceAudioUrl);
        return;
      }
      const source = await prepareYue2Source();
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      // Library and stem-mix sources need an asset before the same stored-source workflow can run.
      let assetId = source.assetId;
      if (!assetId) {
        const audio = await apiClient.get<Blob>(source.audioUrl, {
          baseURL: '',
          responseType: 'blob',
        });
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        const uploaded = await uploadMut.mutateAsync({
          path: '/upload/audio',
          files: [
            {
              field: 'audio',
              file: audio,
              name: source.audioUrl.split('/').pop() || 'cover-source.wav',
            },
          ],
        });
        assetId = uploaded.asset_id;
      }
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      if (!assetId) throw new Error('Source upload did not return an asset');
      const opened = await coverWorkflowApi.open(assetId, undefined, selectedSource);
      workflowId = opened.job.id;
      coverWorkflowJobRef.current = workflowId;
      const initial = await waitForCoverJob(
        workflowId,
        () => sourceKeyRef.current !== key || sheetRequestRef.current !== request,
      );
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      const draft = initial.result as CoverDraftResult;
      sourceHydratedRef.current = draft.documentId;
      setCoverDraftId(draft.documentId);
      setCoverDraftRevision(draft.revision);
      setLeadSheetSource(draft.leadSheetSource ?? null);
      const { job } = await coverWorkflowApi.transcribe(
        draft.documentId,
        draft.revision,
        !!sheetAbc,
        dettatoRepair,
      );
      workflowId = job.id;
      coverWorkflowJobRef.current = workflowId;
      const done = await waitForCoverJob(
        workflowId,
        () => sourceKeyRef.current !== key || sheetRequestRef.current !== request,
      );
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      const result = done.result as CoverDraftResult;
      setCoverDraftRevision(result.revision);
      const score = leadSheetScoreUpdate(result);
      setApprovedSheet(score.approved);
      acceptTranscript(score.abc, []);
      setSheetScoreSource(score.scoreSource);
      setChordQuality(score.chordQuality);
      setLeadSheetSource(draft.leadSheetSource ?? null);
      setSheetAudioUrl(source.audioUrl);
    } catch (err) {
      if (sourceKeyRef.current === key && sheetRequestRef.current === request)
        setSheetError(errorMessage(err));
    } finally {
      if (workflowId && coverWorkflowJobRef.current === workflowId)
        coverWorkflowJobRef.current = '';
      if (sheetRequestRef.current === request) setSheetPreparing(false);
    }
  };

  // A newly loaded recording is transcribed by itself, once: there is nothing
  // else to do with it first. It waits for the upload, the analysis and the
  // dataset lookup (which may bring a score of its own), and never runs for
  // the source a page load restores.
  const autoTranscribedRef = useRef(sourceKey);
  useEffect(() => {
    if (autoTranscribedRef.current === sourceKey) return;
    if (
      !leadSheetMode ||
      !token ||
      sourceMode !== 'audio' ||
      !sourceAudioUrl ||
      isUploading ||
      isAnalyzing ||
      sourceChanging
    )
      return;
    if (sheetAbc.trim() || sheetPreparing || !readiness?.ready) return;
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) return;
    autoTranscribedRef.current = sourceKey;
    // Starting the job renders "preparing" immediately; a transition keeps those
    // updates out of the commit that made the source ready.
    startTransition(() => void handleTranscribe());
  }); // Every render: it acts once per source, when that source is ready.

  const handleCancelSheet = async () => {
    sheetRequestRef.current += 1;
    if (coverWorkflowJobRef.current && token) {
      const id = coverWorkflowJobRef.current;
      coverWorkflowJobRef.current = '';
      await workflowApi.cancel(id).catch(() => {});
    }
    setSheetPreparing(false);
    setSheetError('Transcription cancelled');
  };

  const handleApproveSheet = async () => {
    if (!token || !sheetAbc.trim() || (sourceMode === 'audio' && !sourceAudioUrl)) return;
    if (sourceMode === 'musicxml') {
      setSheetError('');
      setApprovedSheet({
        abc: sheetAbc.trim(),
        sourceId: '',
        sourceLabel: '',
        audioUrl: '',
        key: sourceKey,
      });
      return;
    }
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) {
      setSheetError('Source is still being prepared');
      return;
    }
    const key = sourceKey;
    const request = ++sheetRequestRef.current;
    setSheetError('');
    setSheetPreparing(true);
    try {
      // Advanced mode's draft is the stem mix's, made when the score was transcribed (sheetAudioUrl is that mix).
      if (coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording || sheetAudioUrl)) {
        const result = await coverWorkflowApi.approveScore(
          coverDraftId,
          coverDraftRevision,
          sheetAbc,
        );
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        setCoverDraftRevision(result.document.revision);
        setApprovedSheet({
          abc: result.abc || sheetAbc.trim(),
          sourceId: result.sourceId,
          sourceLabel: result.sourceLabel,
          audioUrl: sourceAudioUrl,
          key,
        });
        setSheetAudioUrl(sourceAudioUrl);
        return;
      }
      const source = sheetAudioUrl
        ? {
            audioUrl: sheetAudioUrl,
            ...(sheetAudioUrl === sourceAudioUrl && sourceSongId
              ? { songId: sourceSongId }
              : { sourceAudioUrl: sheetAudioUrl }),
          }
        : await prepareYue2Source();
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      if (source.assetId) {
        // A stem mix made now: open its draft and approve on it, so the render reads an approved draft.
        const { job } = await coverWorkflowApi.open(source.assetId, undefined, selectedSource);
        const draft = (
          await waitForCoverJob(
            job.id,
            () => sourceKeyRef.current !== key || sheetRequestRef.current !== request,
          )
        ).result as CoverDraftResult;
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        sourceHydratedRef.current = draft.documentId;
        setCoverDraftId(draft.documentId);
        setLeadSheetSource(draft.leadSheetSource ?? null);
        const approved = await coverWorkflowApi.approveScore(
          draft.documentId,
          draft.revision,
          sheetAbc,
        );
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        setCoverDraftRevision(approved.document.revision);
        setApprovedSheet({
          abc: approved.abc || sheetAbc.trim(),
          sourceId: approved.sourceId,
          sourceLabel: approved.sourceLabel,
          audioUrl: source.audioUrl,
          key,
        });
        setSheetAudioUrl(source.audioUrl);
        return;
      }
      const result = await yue2CoverApi.start({
        ...source,
        sourceLabel: sourceFileName.slice(0, 120),
        abc: sheetAbc,
      });
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      setApprovedSheet({
        abc: result.abc || sheetAbc.trim(),
        sourceId: result.sourceId,
        sourceLabel: result.sourceLabel,
        audioUrl: source.audioUrl,
        key,
      });
      setScoreSections(result.sections || []);
      setSheetAudioUrl(source.audioUrl);
    } catch (err) {
      if (sourceKeyRef.current === key && sheetRequestRef.current === request)
        setSheetError(errorMessage(err));
    } finally {
      if (sheetRequestRef.current === request) setSheetPreparing(false);
    }
  };

  // 2/4 to 4/4: the server rewrites the score for a preview. Applying it is one
  // more edit of the Prepare document (undoable there), so the structure has
  // to be confirmed again.
  const [remeter, setRemeter] = useState<{
    from: string;
    pickup: boolean;
    abc?: string;
    twoFourBars?: number;
    error?: string;
  } | null>(null);
  const remeterOpen = remeter?.from === sheetAbc ? remeter : null;
  // No silent filter here: remeterScore is silent, so this popover's error line
  // is the sole notifier and must show every failure.
  const remeterMut = useMutation({
    mutationFn: ({ from, pickup }: { from: string; pickup: boolean }) =>
      yue2CoverApi.remeterScore(from, pickup),
    onSuccess: (data, vars) =>
      setRemeter((current) =>
        current?.from === vars.from && current.pickup === vars.pickup
          ? { ...current, ...data }
          : current,
      ),
    onError: (err, vars) =>
      setRemeter((current) =>
        current?.from === vars.from && current.pickup === vars.pickup
          ? { ...current, error: errorMessage(err) }
          : current,
      ),
  });
  const previewRemeter = (pickup: boolean) => {
    if (!token) return;
    setRemeter({ from: sheetAbc, pickup });
    remeterMut.mutate({ from: sheetAbc, pickup });
  };
  const applyRemeter = () => {
    if (remeterOpen?.abc && prep.applyStructuralOp({ kind: 'replace', abc: remeterOpen.abc }))
      setRemeter(null);
  };
  // Bar lines a beat or more off the song's downbeats: the same preview, then one edit.
  const [barShift, setBarShift] = useState<{
    from: string;
    beats: number;
    abc?: string;
    error?: string;
  } | null>(null);
  const barShiftOpen = barShift?.from === sheetAbc ? barShift : null;
  const previewBarShift = async (beats: number) => {
    if (!token) return;
    const from = sheetAbc;
    const settle = (result: object) =>
      setBarShift((current) =>
        current?.from === from && current.beats === beats ? { ...current, ...result } : current,
      );
    setBarShift({ from, beats });
    try {
      settle(await yue2CoverApi.shiftBars(from, beats));
    } catch (err) {
      settle({ error: (err as Error).message });
    }
  };
  const applyBarShift = () => {
    if (barShiftOpen?.abc && prep.applyStructuralOp({ kind: 'replace', abc: barShiftOpen.abc }))
      setBarShift(null);
  };

  // The original source, never a recombined mix: its vocal stem is what the
  // aligner reads, and its path is what finds the dataset song.
  const sectionSource = () => (sourceSongId ? { songId: sourceSongId } : { sourceAudioUrl });
  /** Lyric assignment proposals for the current document; the recording only when asked for. */
  const suggestAssignments = (useRecording: boolean) =>
    token
      ? yue2CoverApi.suggestAssignments({
          ...(useRecording ? sectionSource() : {}),
          prepare: prep.doc,
          useRecording,
        })
      : Promise.reject(new Error('Sign in first.'));

  // The score's tempo and key, offered for a dataset song whose .txt differs.
  // The header maths are model/coverScore.
  const scoreBpm = scoreBpmOf(sheetAbc);
  const scoreTempoFactor = scoreTempoFactorOf(scoreTempoScale, sheetAbc);
  const scaledScoreBpm = scaledScoreBpmOf(scoreBpm, scoreTempoFactor);
  const scaleScoreTempo = (by: number) =>
    setScoreTempoScale({ abc: sheetAbc, factor: nextTempoFactor(scoreTempoFactor, by) });
  const scoreKey = scoreKeyOf(sheetAbc);
  const scoreDetailsDiffer = scoreDetailsDifferOf({
    leadSheetMode,
    datasetAnalysis,
    analysis,
    scoreBpm,
    scoreKey,
  });
  // Both legs are silent — the sheet's "Save to dataset:" line is the sole
  // notifier, so onError shows every failure. The source key travels as a
  // variable: if the source changed while the save was in flight, the write
  // still succeeded but its bpm/key belong to the old source, so only the
  // toast applies — not the analysis state.
  const scoreDetailsMut = useMutation({
    mutationFn: async (key: string) => {
      let bpm = scaledScoreBpm,
        musicalKey = scoreKey;
      if (sourceAssetId && coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        const saved = await coverWorkflowApi.saveScoreDetails(
          coverDraftId,
          coverDraftRevision,
          sheetAbc,
          scoreTempoFactor,
        );
        bpm = saved.bpm;
        musicalKey = saved.key;
      } else {
        await yue2CoverApi.saveDatasetDetails({ ...sectionSource(), bpm, key: musicalKey });
      }
      return { bpm, key: musicalKey, stale: sourceKeyRef.current !== key };
    },
    onSuccess: ({ bpm, key, stale }) => {
      if (!stale) {
        setAnalysis({ bpm, key, scale: key.split(' ')[1] });
        setBpmOverride(null);
        setKeyOverride(null);
      }
      showToast('Tempo and key saved to the dataset');
    },
    onError: (err) => setSheetError(`Save to dataset: ${errorMessage(err)}`),
  });
  const scoreDetailsSaving = scoreDetailsMut.isPending;
  const saveScoreDetails = () => {
    if (!token || !scoreDetailsDiffer) return;
    scoreDetailsMut.mutate(sourceKey);
  };


  return {
    handleTranscribe, handleCancelSheet, handleApproveSheet, setRemeter, remeterOpen,
    previewRemeter, applyRemeter, setBarShift, barShiftOpen, previewBarShift, applyBarShift,
    sectionSource, suggestAssignments, scaledScoreBpm, scaleScoreTempo, scoreKey,
    scoreDetailsDiffer, scoreDetailsSaving, saveScoreDetails,
  };
}
