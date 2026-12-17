// useCoverGenerationHelpers.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useRef } from 'react';
import { apiClient } from '../../../services/httpClient';
import { addManualQueueItem, updateManualQueueItem, completeManualQueueItem, failManualQueueItem } from '@/stores/audioGenQueueStore';
import { renderOwnsBusy, sourceDraftPending } from '@/components/cover-studio/source/coverStudioUtils';
import { exportPrepare } from '@/utils/lyrics/yue2Prepare';
import { normalizeAbc } from '../../../../../server/src/contracts/yue2Prepare';
import { useBackendStore } from '@/stores/backendStore';
import { resolveYue2Caption, yue2PickAtEnqueue } from '@/utils/lyrics/yue2CaptionSource';
import { mm3CoverInput, mm3CoverReady } from '../mm3/mm3CoverState';
import { clampCoverAr, coverGuideBlock } from '../build/yue2CoverSettings';
import { resolveYue2Render } from '../build/yue2RenderMode';
import { coverWorkflowApi, waitForCoverJob, type CoverDraftResult } from '@/services/coverWorkflowApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { structureHash } from '@/utils/lyrics/yue2Prepare';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep>,
  't' | 'token' | 'gp' | 'settings' | 'audioTransformMode' | 'yue2Mode' | 'heartmulaMode' | 'flashMode' | 'useOriginalRecording' | 'vocalOctave' | 'leadSheetMode' | 'mm3Mode' | 'mm3Cover' | 'heartmulaTags' | 'heartmulaSeed' | 'sa3Transform' | 'sa3Seed' | 'sa3Adapter' | 'yue2Models' | 'sourceMode' | 'coverRenderJobRef' | 'songArtist' | 'songTitle' | 'lyrics' | 'lyricsSource' | 'sheetScoreSource' | 'sourceAudioUrl' | 'sourceAssetId' | 'setSourceAssetId' | 'coverDraftId' | 'coverDraftRevision' | 'setCoverDraftRevision' | 'sourceSongId' | 'analysis' | 'uploadMut' | 'sourceChanging' | 'sourceLookupRef' | 'openUploadedAsset' | 'audioCoverStrength' | 'coverNoiseStrength' | 'coverNoiseMethod' | 'tempoScale' | 'pitchShift' | 'bpmCorrection' | 'bpmOverride' | 'keyOverride' | 'noFsq' | 'instrumental' | 'sourceLatentUrl' | 'vocalLanguage' | 'timbreOverridePath' | 'renderMode' | 'yue2Ar' | 'yue2Nar' | 'artists' | 'selectedArtistId' | 'selectedPreset' | 'artistCaption' | 'setArtistCaption' | 'yue2Artists' | 'selectedYue2ArtistId' | 'selectedYue2LyricsSetId' | 'setSelectedYue2LyricsSetId' | 'yue2AlbumsForArtistId' | 'yue2Albums' | 'coveringBand' | 'coverVoices' | 'keepChords' | 'instrumentalMode' | 'coverTempoMode' | 'coverBpm' | 'coverKeyShift' | 'coverCfgScale' | 'coverGuide' | 'coverArStrength' | 'coverLyricSchedule' | 'captionMode' | 'setCaptionMode' | 'approvedSheet' | 'setIsGenerating' | 'setGenStage' | 'setActiveJobId' | 'setQueueItemId' | 'advancedMode' | 'sepJobId' | 'sepStems' | 'stemControls' | 'sourceKey' | 'setHeartmulaError' | 'sourceKeyRef' | 'showToast' | 'prep' | 'captionTracks'
>;

export function useCoverGenerationHelpers(st: Deps) {
  const {
  t, token, gp, settings, audioTransformMode, yue2Mode, heartmulaMode, flashMode, useOriginalRecording, vocalOctave, leadSheetMode, mm3Mode,
  mm3Cover, heartmulaTags, heartmulaSeed, sa3Transform, sa3Seed, sa3Adapter, yue2Models,
  sourceMode, coverRenderJobRef, songArtist, songTitle, lyrics, lyricsSource, sheetScoreSource,
  sourceAudioUrl, sourceAssetId, setSourceAssetId, coverDraftId, coverDraftRevision,
  setCoverDraftRevision, sourceSongId, analysis, uploadMut, sourceChanging, sourceLookupRef,
  openUploadedAsset, audioCoverStrength, coverNoiseStrength, coverNoiseMethod, tempoScale,
  pitchShift, bpmCorrection, bpmOverride, keyOverride, noFsq, instrumental, sourceLatentUrl,
  vocalLanguage, timbreOverridePath, renderMode, yue2Ar, yue2Nar, artists, selectedArtistId,
  selectedPreset, artistCaption, setArtistCaption, yue2Artists, selectedYue2ArtistId,
  selectedYue2LyricsSetId, setSelectedYue2LyricsSetId, yue2AlbumsForArtistId, yue2Albums,
  coveringBand, coverVoices, keepChords, instrumentalMode, coverTempoMode, coverBpm, coverKeyShift,
  coverCfgScale, coverGuide, coverArStrength, coverLyricSchedule, captionMode, setCaptionMode,
  approvedSheet, setIsGenerating, setGenStage, setActiveJobId, setQueueItemId, advancedMode,
  sepJobId, sepStems, stemControls, sourceKey, setHeartmulaError, sourceKeyRef, showToast, prep,
  captionTracks,
  } = st;
  // ── Generation ──
  // A lead-sheet render sends the Prepare document's confirmed pair: the score and the
  // lyrics tagged in its order. Instrumental mode comes from the document too
  // (every section marked Instrumental); the server refuses a mismatch.
  const preparedResult = leadSheetMode ? exportPrepare(prep.doc) : null;
  const confirmedPair = preparedResult && !('error' in preparedResult) ? preparedResult : null;
  const prepareBlock = preparedResult && 'error' in preparedResult ? preparedResult.error : '';
  const renderInstrumental = leadSheetMode ? !!confirmedPair?.instrumental : instrumental;
  const renderLyrics = leadSheetMode ? (confirmedPair?.lyrics ?? '') : lyrics;
  // The dataset sidecar's lyrics are marked as such only while the pair still sends them as they are.
  const renderLyricsSource =
    !leadSheetMode || (confirmedPair && confirmedPair.lyrics === normalizeAbc(lyrics))
      ? lyricsSource
      : null;
  const resolvedCaption = artistCaption.trim();
  const selectCaptionSource = (mode: string) => {
    setCaptionMode(mode);
    if (mode !== 'custom') {
      const selection =
        mode === 'auto'
          ? { mode: 'auto' as const }
          : { mode: 'track' as const, selectedName: mode.slice(6) };
      setArtistCaption(
        resolveYue2Caption(artistCaption, analysis?.bpm, captionTracks, selection).caption,
      );
    }
  };
  const selectYue2Album = (lyricsSetId: number) => {
    const album = availableYue2Albums.find((a) => a.lsId === lyricsSetId);
    if (!album?.preset) return;
    setSelectedYue2LyricsSetId(lyricsSetId);
  };
  const availableYue2Albums = yue2AlbumsForArtistId === selectedYue2ArtistId ? yue2Albums : [];
  const selectedYue2Album =
    availableYue2Albums.find((a) => a.lsId === selectedYue2LyricsSetId) || availableYue2Albums[0];
  const renderSelection = resolveYue2Render(
    renderMode,
    { ar: yue2Ar, nar: yue2Nar, artist: coveringBand },
    {
      ar: selectedYue2Album?.preset?.yue2_ar_adapter_path,
      nar: selectedYue2Album?.preset?.yue2_nar_adapter_path,
      artist: yue2Artists.find((a) => a.id === selectedYue2ArtistId)?.name,
    },
  );
  const activeYue2Ar = renderSelection.lmAdapterAr;
  const activeYue2Nar = renderSelection.lmAdapterNar;
  const targetYue2Artist = renderSelection.artist;
  const adapterOptions = (kind: 'ar' | 'nar') => [
    { value: '', label: `Base ${kind.toUpperCase()}` },
    ...(yue2Models?.lmAdapters || [])
      .filter(
        (path) =>
          (yue2Models?.lmAdapterMeta?.[path] as { kind?: string } | undefined)?.kind === kind,
      )
      .map((path) => ({
        value: path,
        label: yue2Models?.lmAdapterMeta?.[path]?.label || path.split(/[\\/]/).pop() || path,
      })),
    ...((kind === 'ar' ? yue2Ar : yue2Nar) &&
    !(yue2Models?.lmAdapters || []).includes(kind === 'ar' ? yue2Ar : yue2Nar)
      ? [
          {
            value: kind === 'ar' ? yue2Ar : yue2Nar,
            label: (kind === 'ar' ? yue2Ar : yue2Nar).split(/[\\/]/).pop() || 'Album adapter',
          },
        ]
      : []),
  ];

  /** The draft a render or Build reads: the source's own, or for an imported MusicXML score a score-only
   *  draft made now (the score is its whole source, and it comes approved). */
  const scoreDraftRef = useRef<{ abc: string; documentId: string; revision: number } | null>(null);
  const scoreOnly = yue2Mode && sourceMode === 'musicxml';
  /** A library send, or a restored source whose draft is gone, has no asset or draft: upload it and open one
   *  now. For YuE2 the approved score is approved on the new draft too. */
  const registerSourceDraft = async (): Promise<{ documentId: string; revision: number }> => {
    const lookup = sourceLookupRef.current;
    let assetId = sourceAssetId;
    if (!assetId) {
      const audio = await apiClient.get<Blob>(sourceAudioUrl, {
        baseURL: '',
        responseType: 'blob',
      });
      const uploaded = await uploadMut.mutateAsync({
        path: '/upload/audio',
        files: [
          {
            field: 'audio',
            file: audio,
            name: sourceAudioUrl.split('/').pop() || 'cover-source.wav',
          },
        ],
      });
      if (lookup !== sourceLookupRef.current) throw new Error('Source changed');
      assetId = uploaded.asset_id || '';
      setSourceAssetId(assetId);
    }
    if (!assetId) throw new Error('Source upload did not return an asset. Retry.');
    const opened = await openUploadedAsset(assetId, lookup);
    if (!opened) throw new Error('Source changed');
    if (!yue2Mode || !approvedSheet)
      return { documentId: opened.documentId, revision: opened.revision };
    const approved = await coverWorkflowApi.approveScore(
      opened.documentId,
      opened.revision,
      approvedSheet.abc,
    );
    setCoverDraftRevision(approved.document.revision);
    return { documentId: opened.documentId, revision: approved.document.revision };
  };
  const coverDraftFor = async (): Promise<{ documentId: string; revision: number }> => {
    if (!scoreOnly) {
      return coverDraftId && coverDraftRevision
        ? { documentId: coverDraftId, revision: coverDraftRevision }
        : registerSourceDraft();
    }
    const abc = approvedSheet?.abc ?? '';
    const held = scoreDraftRef.current;
    if (held?.abc === abc) return held;
    const { job } = await coverWorkflowApi.openScore(abc);
    const opened = (await waitForCoverJob(job.id, () => false)).result as CoverDraftResult;
    const made = { abc, documentId: opened.documentId, revision: opened.revision };
    scoreDraftRef.current = made;
    return made;
  };

  /** The studio's choices for a render or a Build; the draft reference is added by the caller. */
  const coverRenderInput = () => {
    // The workflow's yue2* engine params reach the render; the instrumental melody mode rides with them.
    const engineParams = {
      ...(gp.getGlobalParams() as Record<string, unknown>),
      ...(renderInstrumental ? { yue2InstrumentalMode: instrumentalMode } : {}),
    };
    const aceMode = !leadSheetMode && !mm3Mode && !audioTransformMode;
    return {
      expectedBackend: useBackendStore.getState().activeBackendId,
      engineParams,
      // Advanced mode: the server mixes the stems down and covers the mix.
      ...(aceMode && advancedMode && sepStems?.length && sepJobId
        ? {
            stems: {
              separationId: sepJobId,
              controls: stemControls.map((c) => ({
                index: c.index,
                volume: c.volume,
                muted: c.muted,
              })),
            },
          }
        : {}),
      ...(audioTransformMode
        ? {
            strength: sa3Transform,
            seed: sa3Seed,
            ...(sa3Adapter ? { adapter: `${sa3Adapter}:1` } : {}),
          }
        : {}),
      ...(heartmulaMode ? { heartmulaTags: { ...heartmulaTags }, seed: heartmulaSeed } : {}),
      ...(mm3Mode ? { seed: mm3Cover.seed, mm3Cover: mm3CoverInput(mm3Cover) } : {}),
      title: songTitle,
      artistName: songArtist,
      targetArtistName:
        audioTransformMode || useOriginalRecording || mm3Mode
          ? ''
          : yue2Mode
            ? targetYue2Artist
            : artists.find((a) => a.id === selectedArtistId)?.name || '',
      lyrics: audioTransformMode ? '' : renderLyrics,
      caption: artistCaption,
      instrumental: audioTransformMode || (mm3Mode ? !lyrics.trim() : renderInstrumental),
      lyricsSource: audioTransformMode ? null : renderLyricsSource,
      scoreSource: audioTransformMode ? null : sheetScoreSource,
      analysis,
      ...(leadSheetMode ? { prepare: prep.doc } : {}),
      settings: {
        coResident: settings.coResident,
        cacheLmCodes: settings.cacheLmCodes,
        parallelWhisper: settings.parallelWhisper,
        parallelQualityEval: settings.parallelQualityEval,
        parallelCoverArt: settings.parallelCoverArt,
      },
      controls: {
        bpmOverride,
        bpmCorrection,
        keyOverride,
        tempoScale,
        pitchShift,
        noFsq,
        audioCoverStrength,
        coverNoiseStrength,
        coverNoiseMethod,
        vocalLanguage,
        sourceLatentUrl,
        timbreOverridePath,
        presetAdapterPath: selectedPreset?.adapter_path || '',
        presetReferencePath: selectedPreset?.reference_track_path || '',
        triggerUseFilename: settings.triggerUseFilename,
        triggerPlacement: settings.triggerPlacement || 'prepend',
        voices: coverVoices,
        keepChords,
        tempoMode: coverTempoMode,
        coverBpm,
        keyShift: coverKeyShift,
        ...(flashMode ? { vocalOctave } : {}),
        cfgScale: coverCfgScale,
        lyricSchedule: coverLyricSchedule,
        lmAdapterAr: activeYue2Ar,
        lmAdapterNar: activeYue2Nar,
        pairMode: renderMode === 'base' ? 'base' : 'pair',
        yue2Pick: yue2PickAtEnqueue(null, {
          lmAdapterAr: activeYue2Ar,
          lmAdapterNar: activeYue2Nar,
          lmAdapterArScale: clampCoverAr(coverArStrength),
        }),
        captionMode: yue2Mode ? 'custom' : captionMode,
        captionTracks: renderMode === 'base' ? [] : captionTracks,
        ...(yue2Mode &&
        sourceMode === 'audio' &&
        coverGuide.on &&
        !coverGuideBlock(coverKeyShift, coverTempoMode)
          ? { guide: (({ on: _on, ...rest }) => rest)(coverGuide) }
          : {}),
      },
    };
  };

  /** Runs a render workflow job under its queue item: names its stage as it moves, then completes or
   *  fails the item. Resolves null on success, else the failure message. */
  const trackCoverRender = async (
    qId: string,
    start: () => Promise<{ job: { id: string } }>,
  ): Promise<string | null> => {
    let workflowId = '';
    try {
      if (!token) throw new Error('Sign in first');
      const { job } = await start();
      workflowId = job.id;
      coverRenderJobRef.current = job.id;
      setActiveJobId(job.id);
      setQueueItemId(qId);
      updateManualQueueItem(qId, {
        workflowJob: { id: job.id, token },
        stage: 'Queued…',
        status: 'pending',
      });
      // Name the workflow's state only when it changes: the queue store follows
      // the render itself and fills in the engine's stage and progress.
      let shown = '';
      const done = await waitForCoverJob(
        job.id,
        () => false,
        (current) => {
          const running = current.status === 'running';
          const stage = running ? 'Generating…' : 'Queued…';
          if (stage !== shown) {
            setGenStage(stage);
            updateManualQueueItem(qId, {
              stage: (shown = stage),
              status: running ? 'generating' : 'pending',
            });
          }
        },
      );
      const result = done.result as {
        audio?: {
          audioUrls?: string[];
          songIds?: string[];
          masteredAudioUrl?: string;
          noAdapterAudioUrl?: string;
          duration?: number;
        };
        elapsedSeconds?: number | null;
      };
      const audio = result.audio || {};
      completeManualQueueItem(qId, {
        audioUrl: audio.audioUrls?.[0] || '',
        songId: audio.songIds?.[0],
        masteredAudioUrl: audio.masteredAudioUrl,
        noAdapterAudioUrl: audio.noAdapterAudioUrl,
        audioDuration: audio.duration,
        elapsedSeconds: result.elapsedSeconds,
      });
      showToast(t('cover.coverGenerated'));
      return null;
    } catch (err) {
      failManualQueueItem(qId, errorMessage(err) || 'Generation failed');
      return errorMessage(err) || 'Generation failed';
    } finally {
      if (renderOwnsBusy(workflowId, coverRenderJobRef.current)) {
        setIsGenerating(false);
        setActiveJobId(null);
        setQueueItemId(null);
        setGenStage('');
        coverRenderJobRef.current = '';
      }
    }
  };

  const submitCoverWorkflow = () => {
    if (!token) return;
    const backend = useBackendStore.getState().activeBackendId;
    const renderSourceKey = sourceKey;
    setHeartmulaError('');
    const input = coverRenderInput();
    const qId = addManualQueueItem({
      title: songArtist ? `${songTitle || 'Cover'} (${songArtist} Cover)` : songTitle || 'Cover',
      artistName:
        audioTransformMode || useOriginalRecording
          ? ''
          : yue2Mode
            ? targetYue2Artist
            : artists.find((a) => a.id === selectedArtistId)?.name || '',
      caption: artistCaption,
    });
    updateManualQueueItem(qId, { stage: 'Preparing…' });
    setIsGenerating(true);
    void (async () => {
      const failure = await trackCoverRender(qId, async () =>
        coverWorkflowApi.render({ ...input, ...(await coverDraftFor()) }),
      );
      if (
        failure &&
        backend === 'heartmula' &&
        useBackendStore.getState().activeBackendId === backend &&
        sourceKeyRef.current === renderSourceKey
      )
        setHeartmulaError(failure);
    })();
  };

  // The approved score is part of the source: a MusicXML import has no other identity.
  const buildLyricsSource = JSON.stringify([
    sourceMode,
    sourceAudioUrl,
    sourceSongId,
    sourceAssetId,
    approvedSheet?.abc ?? '',
  ]);

  const flashCoverBlock = () => {
    if (!token || sourceMode !== 'audio' || !sourceAssetId || !coverDraftId || !coverDraftRevision)
      return t('cover.flash.uploadRequired', 'Upload a source recording.');
    if (
      !confirmedPair ||
      !approvedSheet ||
      approvedSheet.key !== sourceKey ||
      structureHash(approvedSheet.abc) !== confirmedPair.structureHash
    )
      return t(
        'cover.flash.approveRequired',
        'Confirm the score and lyrics, then approve the score in Prepare.',
      );
    if (!artistCaption.trim()) return t('cover.flash.captionRequired', 'Enter a caption for the cover.');
    return '';
  };

  // Always allow queuing another cover — covers stack and run one at a time (#62).
  const canGenerate =
    !sourceChanging &&
    (flashMode
      ? !flashCoverBlock()
      : heartmulaMode
      ? !!token &&
        sourceMode === 'audio' &&
        !!sourceAssetId &&
        !!coverDraftId &&
        !!coverDraftRevision &&
        !!confirmedPair &&
        !!approvedSheet &&
        approvedSheet.key === sourceKey
      : mm3Mode
        ? !!sourceAudioUrl &&
          !!coverDraftId &&
          !!coverDraftRevision &&
          mm3CoverReady(mm3Cover, sourceAudioUrl)
        : audioTransformMode
          ? !!sourceAudioUrl && !!coverDraftId && !!coverDraftRevision && !!artistCaption.trim()
          : (!yue2Mode || sourceMode === 'audio'
              ? !!sourceAudioUrl &&
                !sourceDraftPending({ sourceMode, sourceAssetId, coverDraftId, coverDraftRevision })
              : true) &&
            (yue2Mode ? !!confirmedPair : !!lyrics.trim() || instrumental) &&
            (!yue2Mode ||
              (!!approvedSheet &&
                approvedSheet.key === sourceKey &&
                (renderMode === 'base' || (!!activeYue2Ar && !!activeYue2Nar)))));


  return {
    confirmedPair, prepareBlock, renderInstrumental, renderLyrics, resolvedCaption,
    selectCaptionSource, selectYue2Album, availableYue2Albums, activeYue2Ar, activeYue2Nar,
    targetYue2Artist, adapterOptions, coverDraftFor, coverRenderInput, trackCoverRender,
    submitCoverWorkflow, buildLyricsSource, canGenerate, flashCoverBlock,
  };
}
