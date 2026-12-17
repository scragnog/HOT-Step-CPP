// useCoverPersist.ts — Cover Studio: extracted from CoverStudio.tsx.

import { ApiError } from '../../../services/httpClient';
import { type AudioMetadata, type AudioAnalysis } from '@/components/cover-studio/source/coverStudioUtils';
import { useStudioDraftMirror } from '@/hooks/useStudioDraftMirror';
import type { CoverLeadSheetResult } from '../../../../../server/src/contracts/studioWorkflows';
import { readLeadSheetSource } from '../lyrics/leadSheetSource';
import { restoreMm3Cover } from '../mm3/mm3CoverState';
import { EMPTY_HEARTMULA_TAGS, type HeartmulaCoverTags } from '../mm3/heartmulaCoverState';
import { COVER_GUIDE_DEFAULT } from '../build/yue2CoverSettings';
import type { useCoverStudioState } from './useCoverStudioState';
import type { useCoverSheetPrep } from './useCoverSheetPrep';

type Deps = Pick<
  ReturnType<typeof useCoverStudioState> &
  ReturnType<typeof useCoverSheetPrep>,
  'token' | 'useOriginalRecording' | 'vocalOctave' | 'setVocalOctave' | 'mm3Cover' | 'setMm3Cover' | 'heartmulaTags' | 'setHeartmulaTags' | 'heartmulaSeed' | 'setHeartmulaSeed' | 'sa3Transform' | 'setSa3Transform' | 'sa3Seed' | 'setSa3Seed' | 'sa3Adapter' | 'setSa3Adapter' | 'sourceMode' | 'setSourceMode' | 'draftName' | 'setDraftName' | 'songArtist' | 'setSongArtist' | 'songTitle' | 'setSongTitle' | 'lyrics' | 'setLyrics' | 'lyricsSource' | 'setLyricsSource' | 'datasetAnalysis' | 'setDatasetAnalysis' | 'sheetScoreSource' | 'setSheetScoreSource' | 'chordQuality' | 'setChordQuality' | 'leadSheetSource' | 'setLeadSheetSource' | 'dettatoRepair' | 'setDettatoRepair' | 'sourceFileName' | 'setSourceFileName' | 'sourceAudioUrl' | 'setSourceAudioUrl' | 'sourceAssetId' | 'setSourceAssetId' | 'setCoverDraftId' | 'setCoverDraftRevision' | 'sourceSongId' | 'setSourceSongId' | 'metadata' | 'setMetadata' | 'analysis' | 'setAnalysis' | 'sourceLookupRef' | 'openUploadedAsset' | 'audioCoverStrength' | 'setAudioCoverStrength' | 'coverNoiseStrength' | 'setCoverNoiseStrength' | 'coverNoiseMethod' | 'setCoverNoiseMethod' | 'tempoScale' | 'setTempoScale' | 'pitchShift' | 'setPitchShift' | 'bpmCorrection' | 'setBpmCorrection' | 'bpmOverride' | 'setBpmOverride' | 'keyOverride' | 'setKeyOverride' | 'noFsq' | 'setNoFsq' | 'instrumental' | 'setInstrumental' | 'sourceLatentUrl' | 'setSourceLatentUrl' | 'vocalLanguage' | 'setVocalLanguage' | 'timbreOverridePath' | 'setTimbreOverridePath' | 'renderMode' | 'setRenderMode' | 'yue2Ar' | 'setYue2Ar' | 'yue2Nar' | 'setYue2Nar' | 'setModeChosen' | 'selectedArtistId' | 'setSelectedArtistId' | 'selectedPreset' | 'setSelectedPreset' | 'artistCaption' | 'setArtistCaption' | 'selectedYue2ArtistId' | 'setSelectedYue2ArtistId' | 'selectedYue2LyricsSetId' | 'setSelectedYue2LyricsSetId' | 'coveringBand' | 'setCoveringBand' | 'buildMode' | 'setBuildMode' | 'buildSessionId' | 'setBuildSessionId' | 'buildLyricsDraft' | 'setBuildLyricsDraft' | 'coverVoices' | 'setCoverVoices' | 'keepChords' | 'setKeepChords' | 'instrumentalMode' | 'setInstrumentalMode' | 'coverTempoMode' | 'setCoverTempoMode' | 'coverBpm' | 'setCoverBpm' | 'coverKeyShift' | 'setCoverKeyShift' | 'coverCfgScale' | 'setCoverCfgScale' | 'coverGuide' | 'setCoverGuide' | 'coverLyricSchedule' | 'setCoverLyricSchedule' | 'captionMode' | 'setCaptionMode' | 'sheetAbc' | 'setSheetAbc' | 'scoreSections' | 'setScoreSections' | 'scoreTempoScale' | 'setScoreTempoScale' | 'sheetAudioUrl' | 'setSheetAudioUrl' | 'approvedSheet' | 'setApprovedSheet' | 'advancedMode' | 'setAdvancedMode' | 'sepLevel' | 'setSepLevel' | 'sepJobId' | 'sepStems' | 'stemControls' | 'sourceKey' | 'setHeartmulaError' | 'skipSourceResetRef' | 'showToast' | 'captionRequestRef' | 'prep' | 'pendingDraftRef'
>;

export function useCoverPersist(st: Deps) {
  const {
  token, useOriginalRecording, vocalOctave, setVocalOctave, mm3Cover, setMm3Cover, heartmulaTags, setHeartmulaTags, heartmulaSeed,
  setHeartmulaSeed, sa3Transform, setSa3Transform, sa3Seed, setSa3Seed, sa3Adapter, setSa3Adapter,
  sourceMode, setSourceMode, draftName, setDraftName, songArtist, setSongArtist, songTitle,
  setSongTitle, lyrics, setLyrics, lyricsSource, setLyricsSource, datasetAnalysis,
  setDatasetAnalysis, sheetScoreSource, setSheetScoreSource, chordQuality, setChordQuality,
  leadSheetSource, setLeadSheetSource, dettatoRepair, setDettatoRepair, sourceFileName,
  setSourceFileName, sourceAudioUrl, setSourceAudioUrl, sourceAssetId, setSourceAssetId,
  setCoverDraftId, setCoverDraftRevision, sourceSongId, setSourceSongId, metadata, setMetadata,
  analysis, setAnalysis, sourceLookupRef, openUploadedAsset, audioCoverStrength,
  setAudioCoverStrength, coverNoiseStrength, setCoverNoiseStrength, coverNoiseMethod,
  setCoverNoiseMethod, tempoScale, setTempoScale, pitchShift, setPitchShift, bpmCorrection,
  setBpmCorrection, bpmOverride, setBpmOverride, keyOverride, setKeyOverride, noFsq, setNoFsq,
  instrumental, setInstrumental, sourceLatentUrl, setSourceLatentUrl, vocalLanguage,
  setVocalLanguage, timbreOverridePath, setTimbreOverridePath, renderMode, setRenderMode, yue2Ar,
  setYue2Ar, yue2Nar, setYue2Nar, setModeChosen, selectedArtistId, setSelectedArtistId,
  selectedPreset, setSelectedPreset, artistCaption, setArtistCaption, selectedYue2ArtistId,
  setSelectedYue2ArtistId, selectedYue2LyricsSetId, setSelectedYue2LyricsSetId, coveringBand,
  setCoveringBand, buildMode, setBuildMode, buildSessionId, setBuildSessionId, buildLyricsDraft,
  setBuildLyricsDraft, coverVoices, setCoverVoices, keepChords, setKeepChords, instrumentalMode,
  setInstrumentalMode, coverTempoMode, setCoverTempoMode, coverBpm, setCoverBpm, coverKeyShift,
  setCoverKeyShift, coverCfgScale, setCoverCfgScale, coverGuide, setCoverGuide, coverLyricSchedule,
  setCoverLyricSchedule, captionMode, setCaptionMode, sheetAbc, setSheetAbc, scoreSections,
  setScoreSections, scoreTempoScale, setScoreTempoScale, sheetAudioUrl, setSheetAudioUrl,
  approvedSheet, setApprovedSheet, advancedMode, setAdvancedMode, sepLevel, setSepLevel, sepJobId,
  sepStems, stemControls, sourceKey, setHeartmulaError, skipSourceResetRef, showToast,
  captionRequestRef, prep, pendingDraftRef,
  } = st;
  // ── Persist ──

  // The editing fields, mirrored into this browser's revisioned server draft.
  // coverDraftId/Revision stay local: they point at the workflow's cover-draft.
  const draft = useStudioDraftMirror(
    'cover',
    token,
    {
      'cover-studio-mm3Cover': mm3Cover,
      'cover-studio-leadSheetSource': leadSheetSource,
      'cover-studio-dettatoRepair': dettatoRepair,
      'cover-studio-sheetScoreSource': sheetScoreSource,
      'cover-studio-chordQuality': chordQuality,
      'cover-studio-heartmulaTags': heartmulaTags,
      'cover-studio-heartmulaSeed': heartmulaSeed,
      'cover-studio-sa3Transform': sa3Transform,
      'cover-studio-sa3Seed': sa3Seed,
      'cover-studio-sa3Adapter': sa3Adapter,
      'cover-studio-sourceFileName': sourceFileName,
      'cover-studio-sourceAudioUrl': sourceAudioUrl,
      'cover-studio-sourceAssetId': sourceAssetId,
      'cover-studio-sourceSongId': sourceSongId,
      'cover-studio-metadata': metadata,
      'cover-studio-analysis': analysis,
      'cover-studio-songArtist': songArtist,
      'cover-studio-songTitle': songTitle,
      'cover-studio-lyrics': lyrics,
      'cover-studio-lyricsSource': lyricsSource,
      'cover-studio-datasetAnalysis': datasetAnalysis,
      'cover-studio-selectedArtistId': selectedArtistId,
      'cover-studio-selectedPreset': selectedPreset,
      'cover-studio-artistCaption': artistCaption,
      'cover-studio-audioCoverStrength': audioCoverStrength,
      'cover-studio-coverNoiseStrength': coverNoiseStrength,
      'cover-studio-coverNoiseMethod': coverNoiseMethod,
      'cover-studio-tempoScale': tempoScale,
      'cover-studio-pitchShift': pitchShift,
      'cover-studio-bpmCorrection': bpmCorrection,
      'cover-studio-bpmOverride': bpmOverride,
      'cover-studio-keyOverride': keyOverride,
      'cover-studio-noFsq': noFsq,
      'cover-studio-coverInstrumental': instrumental,
      'cover-studio-sourceLatentUrl': sourceLatentUrl,
      'cover-studio-coverVocalLanguage': vocalLanguage,
      'cover-studio-coverTimbreOverride': timbreOverridePath,
      'cover-studio-sepLevel': sepLevel,
      'cover-studio-sourceMode': sourceMode,
      'cover-studio-advancedMode': advancedMode,
      'cover-studio-pairMode': renderMode,
      'cover-studio-yue2Ar': yue2Ar,
      'cover-studio-yue2Nar': yue2Nar,
      'cover-studio-coverVoices': coverVoices,
      'cover-studio-keepChords': keepChords,
      'cover-studio-instrumentalMode': instrumentalMode,
      'cover-studio-coverTempoMode': coverTempoMode,
      'cover-studio-coverBpm': coverBpm,
      'cover-studio-coverKeyShift': coverKeyShift,
      'cover-studio-flashVocalOctave': vocalOctave,
      'cover-studio-coverCfgScale': coverCfgScale,
      'cover-studio-coverGuide': coverGuide,
      'cover-studio-coverLyricSchedule': coverLyricSchedule,
      'cover-studio-captionMode': captionMode,
      'cover-studio-sheetAbc': sheetAbc,
      'cover-studio-scoreSections': scoreSections,
      ...prep.draftFields,
      'cover-studio-scoreTempoScale': scoreTempoScale,
      'cover-studio-sheetAudioUrl': sheetAudioUrl,
      'cover-studio-approvedSheet': approvedSheet,
      'cover-studio-selectedYue2ArtistId': selectedYue2ArtistId,
      'cover-studio-selectedYue2LyricsSetId': selectedYue2LyricsSetId,
      'cover-studio-coveringBand': coveringBand,
      'cover-studio-buildMode': buildMode,
      'cover-studio-buildSessionId': buildSessionId,
      'cover-studio-buildLyricsDraft': buildLyricsDraft,
      ...(draftName ? { 'cover-studio-draftName': draftName } : {}),
    },
    { ...(sourceAssetId ? { sourceAssetId } : {}), ...(sourceSongId ? { sourceSongId } : {}) },
  );
  // Loading a draft sets the same state the controls edit. Its uploaded source
  // gets a fresh cover-draft from the stored analysis (no re-analysis, no job
  // beyond opening the source); nothing is generated.
  const applyDraft = (body: { fields: Record<string, unknown> }) => {
    const f = body.fields;
    setCoverDraftId('');
    setCoverDraftRevision(0);
    const restoredSource = readLeadSheetSource(f['cover-studio-leadSheetSource']);
    setLeadSheetSource(restoredSource ?? null);
    setDettatoRepair(f['cover-studio-dettatoRepair'] !== false);
    setSheetScoreSource((f['cover-studio-sheetScoreSource'] as string) ?? null);
    setChordQuality(
      (f['cover-studio-chordQuality'] as CoverLeadSheetResult['chordQuality']) ?? null,
    );
    setSa3Transform(
      typeof f['cover-studio-sa3Transform'] === 'number'
        ? Math.max(0.1, Math.min(0.9, f['cover-studio-sa3Transform']))
        : 0.3,
    );
    setSa3Seed(typeof f['cover-studio-sa3Seed'] === 'number' ? f['cover-studio-sa3Seed'] : -1);
    setSa3Adapter(
      typeof f['cover-studio-sa3Adapter'] === 'string' ? f['cover-studio-sa3Adapter'] : '',
    );
    setDraftName(
      typeof f['cover-studio-draftName'] === 'string' ? f['cover-studio-draftName'] : '',
    );
    const nextSourceKey = JSON.stringify([
      f['cover-studio-sourceMode'] ?? 'audio',
      f['cover-studio-sourceAudioUrl'] ?? sourceAudioUrl,
      f['cover-studio-sourceSongId'] ?? sourceSongId,
      f['cover-studio-sourceAssetId'] ?? sourceAssetId,
      !useOriginalRecording && (f['cover-studio-advancedMode'] ?? advancedMode) && sepJobId,
      !useOriginalRecording && (f['cover-studio-advancedMode'] ?? advancedMode) && sepStems?.length,
      !useOriginalRecording && (f['cover-studio-advancedMode'] ?? advancedMode) && stemControls,
    ]);
    skipSourceResetRef.current = nextSourceKey !== sourceKey;
    setSourceMode(
      Object.hasOwn(f, 'cover-studio-sourceMode')
        ? (f['cover-studio-sourceMode'] as 'audio' | 'musicxml')
        : 'audio',
    );
    sourceLookupRef.current++;
    captionRequestRef.current++;
    setHeartmulaTags(
      (f['cover-studio-heartmulaTags'] as HeartmulaCoverTags) ?? EMPTY_HEARTMULA_TAGS,
    );
    setHeartmulaSeed((f['cover-studio-heartmulaSeed'] as number) ?? -1);
    if (Object.hasOwn(f, 'cover-studio-mm3Cover'))
      setMm3Cover(restoreMm3Cover(f['cover-studio-mm3Cover']));
    setHeartmulaError('');
    setCoverDraftId('');
    setCoverDraftRevision(0);
    if (Object.hasOwn(f, 'cover-studio-sourceFileName'))
      setSourceFileName(f['cover-studio-sourceFileName'] as never);
    if (Object.hasOwn(f, 'cover-studio-sourceAudioUrl'))
      setSourceAudioUrl(f['cover-studio-sourceAudioUrl'] as never);
    if (Object.hasOwn(f, 'cover-studio-sourceAssetId'))
      setSourceAssetId(f['cover-studio-sourceAssetId'] as never);
    if (Object.hasOwn(f, 'cover-studio-sourceSongId'))
      setSourceSongId(f['cover-studio-sourceSongId'] as never);
    if (Object.hasOwn(f, 'cover-studio-metadata')) setMetadata(f['cover-studio-metadata'] as never);
    if (Object.hasOwn(f, 'cover-studio-analysis')) setAnalysis(f['cover-studio-analysis'] as never);
    if (Object.hasOwn(f, 'cover-studio-songArtist'))
      setSongArtist(f['cover-studio-songArtist'] as never);
    if (Object.hasOwn(f, 'cover-studio-songTitle'))
      setSongTitle(f['cover-studio-songTitle'] as never);
    if (Object.hasOwn(f, 'cover-studio-lyrics')) setLyrics(f['cover-studio-lyrics'] as never);
    if (Object.hasOwn(f, 'cover-studio-lyricsSource'))
      setLyricsSource(f['cover-studio-lyricsSource'] as never);
    if (Object.hasOwn(f, 'cover-studio-datasetAnalysis'))
      setDatasetAnalysis(f['cover-studio-datasetAnalysis'] as never);
    if (Object.hasOwn(f, 'cover-studio-selectedArtistId'))
      setSelectedArtistId(f['cover-studio-selectedArtistId'] as never);
    if (Object.hasOwn(f, 'cover-studio-selectedPreset'))
      setSelectedPreset(f['cover-studio-selectedPreset'] as never);
    if (Object.hasOwn(f, 'cover-studio-artistCaption'))
      setArtistCaption(f['cover-studio-artistCaption'] as never);
    if (Object.hasOwn(f, 'cover-studio-audioCoverStrength'))
      setAudioCoverStrength(f['cover-studio-audioCoverStrength'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverNoiseStrength'))
      setCoverNoiseStrength(f['cover-studio-coverNoiseStrength'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverNoiseMethod'))
      setCoverNoiseMethod(f['cover-studio-coverNoiseMethod'] as never);
    if (Object.hasOwn(f, 'cover-studio-tempoScale'))
      setTempoScale(f['cover-studio-tempoScale'] as never);
    if (Object.hasOwn(f, 'cover-studio-pitchShift'))
      setPitchShift(f['cover-studio-pitchShift'] as never);
    if (Object.hasOwn(f, 'cover-studio-bpmCorrection'))
      setBpmCorrection(f['cover-studio-bpmCorrection'] as never);
    if (Object.hasOwn(f, 'cover-studio-bpmOverride'))
      setBpmOverride(f['cover-studio-bpmOverride'] as never);
    if (Object.hasOwn(f, 'cover-studio-keyOverride'))
      setKeyOverride(f['cover-studio-keyOverride'] as never);
    if (Object.hasOwn(f, 'cover-studio-noFsq')) setNoFsq(f['cover-studio-noFsq'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverInstrumental'))
      setInstrumental(f['cover-studio-coverInstrumental'] as never);
    if (Object.hasOwn(f, 'cover-studio-sourceLatentUrl'))
      setSourceLatentUrl(f['cover-studio-sourceLatentUrl'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverVocalLanguage'))
      setVocalLanguage(f['cover-studio-coverVocalLanguage'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverTimbreOverride'))
      setTimbreOverridePath(f['cover-studio-coverTimbreOverride'] as never);
    if (Object.hasOwn(f, 'cover-studio-sepLevel')) setSepLevel(f['cover-studio-sepLevel'] as never);
    if (Object.hasOwn(f, 'cover-studio-advancedMode'))
      setAdvancedMode(f['cover-studio-advancedMode'] as never);
    if (Object.hasOwn(f, 'cover-studio-pairMode')) {
      const mode = f['cover-studio-pairMode'];
      setModeChosen(true);
      setRenderMode(
        mode === 'pair' ? 'custom' : mode === 'artist' || mode === 'custom' ? mode : 'base',
      );
    }
    if (Object.hasOwn(f, 'cover-studio-yue2Ar')) setYue2Ar(f['cover-studio-yue2Ar'] as never);
    if (Object.hasOwn(f, 'cover-studio-yue2Nar')) setYue2Nar(f['cover-studio-yue2Nar'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverVoices'))
      setCoverVoices(f['cover-studio-coverVoices'] as never);
    if (Object.hasOwn(f, 'cover-studio-keepChords'))
      setKeepChords(f['cover-studio-keepChords'] as never);
    if (Object.hasOwn(f, 'cover-studio-instrumentalMode'))
      setInstrumentalMode(f['cover-studio-instrumentalMode'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverTempoMode'))
      setCoverTempoMode(f['cover-studio-coverTempoMode'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverBpm')) setCoverBpm(f['cover-studio-coverBpm'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverKeyShift'))
      setCoverKeyShift(f['cover-studio-coverKeyShift'] as never);
    const octave = f['cover-studio-flashVocalOctave'];
    if (typeof octave === 'number' && [-2, -1, 0, 1, 2].includes(octave)) setVocalOctave(octave);
    if (Object.hasOwn(f, 'cover-studio-coverCfgScale'))
      setCoverCfgScale(f['cover-studio-coverCfgScale'] as never);
    if (Object.hasOwn(f, 'cover-studio-coverGuide'))
      setCoverGuide({ ...COVER_GUIDE_DEFAULT, ...(f['cover-studio-coverGuide'] as object) });
    if (Object.hasOwn(f, 'cover-studio-coverLyricSchedule'))
      setCoverLyricSchedule(f['cover-studio-coverLyricSchedule'] as never);
    if (Object.hasOwn(f, 'cover-studio-captionMode'))
      setCaptionMode(f['cover-studio-captionMode'] as never);
    if (Object.hasOwn(f, 'cover-studio-sheetAbc')) setSheetAbc(f['cover-studio-sheetAbc'] as never);
    if (Object.hasOwn(f, 'cover-studio-scoreSections'))
      setScoreSections(f['cover-studio-scoreSections'] as never);
    // The Prepare document and its cuts come back with the draft. A draft from
    // before version 2 has none and migrates from its saved score and lyrics;
    // a cut saved before merge, relabel and split has no removedMusic flag and
    // counts as removing music. Their source key may arrive a render later.
    const restoring = {
      ...f,
      'cover-studio-sheetAbc': Object.hasOwn(f, 'cover-studio-sheetAbc')
        ? f['cover-studio-sheetAbc']
        : sheetAbc,
      'cover-studio-lyrics': Object.hasOwn(f, 'cover-studio-lyrics')
        ? f['cover-studio-lyrics']
        : lyrics,
    };
    if (nextSourceKey === sourceKey)
      prep.restoreDraft(restoring, { sourceKey, abc: sheetAbc, lyrics });
    else pendingDraftRef.current = restoring;
    if (Object.hasOwn(f, 'cover-studio-scoreTempoScale'))
      setScoreTempoScale(f['cover-studio-scoreTempoScale'] as never);
    if (Object.hasOwn(f, 'cover-studio-sheetAudioUrl'))
      setSheetAudioUrl(f['cover-studio-sheetAudioUrl'] as never);
    if (Object.hasOwn(f, 'cover-studio-approvedSheet'))
      setApprovedSheet(f['cover-studio-approvedSheet'] as never);
    if (Object.hasOwn(f, 'cover-studio-selectedYue2ArtistId'))
      setSelectedYue2ArtistId(f['cover-studio-selectedYue2ArtistId'] as never);
    if (Object.hasOwn(f, 'cover-studio-selectedYue2LyricsSetId'))
      setSelectedYue2LyricsSetId(f['cover-studio-selectedYue2LyricsSetId'] as never);
    if (Object.hasOwn(f, 'cover-studio-coveringBand'))
      setCoveringBand(f['cover-studio-coveringBand'] as never);
    setBuildMode((f['cover-studio-buildMode'] ?? false) as never);
    setBuildSessionId((f['cover-studio-buildSessionId'] ?? '') as never);
    setBuildLyricsDraft((f['cover-studio-buildLyricsDraft'] ?? null) as never);
    const assetId = f['cover-studio-sourceAssetId'];
    if (typeof assetId === 'string' && assetId) {
      // This browser snapshot opens a fresh workflow draft, so its score needs approval again.
      setApprovedSheet(null);
      const meta = f['cover-studio-metadata'] as AudioMetadata | null,
        found = f['cover-studio-analysis'] as AudioAnalysis | null;
      void openUploadedAsset(
        assetId,
        sourceLookupRef.current,
        meta && found ? { metadata: meta, analysis: found } : undefined,
        restoredSource,
      )
        // Transport failures already toast via the global handler.
        .catch((err) => {
          if (!(err instanceof ApiError)) showToast(String((err as Error).message));
        });
    }
  };


  return {
    draft, applyDraft,
  };
}
