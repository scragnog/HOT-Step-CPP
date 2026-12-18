// useCoverStudioState.ts — Cover Studio: extracted from CoverStudio.tsx.

import { useQuery } from '@tanstack/react-query';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import React, { useState, useEffect, useRef } from 'react';
import type { Song } from '@/types';
import { useTranslation } from 'react-i18next';
import { useAuth } from '../../../context/AuthContext';
import { useShallow } from 'zustand/react/shallow';
import { useGlobalParamsStore } from '../../../stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { DEFAULT_SETTINGS, type AppSettings } from '../../../app/appSettings';
import type { SeparationLevel } from '../../../services/supersepApi';
import { useCoverStemsStore } from '../../../stores/coverStemsStore';
import { restore } from '@/components/cover-studio/source/coverStudioUtils';
import { useCoverState } from './useCoverState';
import { useCoverSource } from './useCoverSource';
import { useCapabilities } from '@/hooks/useCapabilities';
import { stableStepAdaptersOptions } from '@/queries/global-models/options';
import { useBackendStore } from '@/stores/backendStore';
import { type Yue2SourceTrack } from '@/utils/lyrics/yue2CaptionSource';
import { type Yue2CoverReadiness, type Yue2ScoreSection } from '@/services/yue2CoverApi';
import type { CoverLeadSheetSource, CoverLeadSheetResult } from '../../../../../server/src/contracts/studioWorkflows';
import { readLeadSheetSource, selectedLeadSheetSource, leadSheetReadinessPath } from '../lyrics/leadSheetSource';
import { documentOptions } from '@/queries/cover-lyrics/workflows';
import { restoreMm3Cover, type Mm3CoverSettings } from '../mm3/mm3CoverState';
import { EMPTY_HEARTMULA_TAGS, type HeartmulaCoverTags } from '../mm3/heartmulaCoverState';
import { COVER_AR_DEFAULT, COVER_GUIDE_DEFAULT, type CoverGuideState } from '../build/yue2CoverSettings';
import { type Yue2RenderMode } from '../build/yue2RenderMode';
import { startDragResize } from '@/utils/dragResize';
import { type ScoreRange } from '../build/prepareView';
import { notify } from '@/components/shared/feedback/Toast';
import { restoreRenderMode } from '../model/coverArtists';
import { useCoverArtists } from './useCoverArtists';
import { useCoverBuild } from './useCoverBuild';
import { useLatest } from '@/hooks/useLatest';

export function useCoverStudioState(
  coverSource: { song: Song; timestamp: number } | null | undefined,
) {
  const { t } = useTranslation();
  const { token } = useAuth();
  // Only actions are used from here; a live subscription would re-render the
  // whole studio on every unrelated global knob change.
  const gp = useGlobalParamsStore.getState();
  const [settings] = usePersistedState<AppSettings>('ace-settings', DEFAULT_SETTINGS);
  const { capabilities } = useCapabilities();
  const audioTransformMode =
    capabilities?.features.cover === true && capabilities.features.coverAudioTransform === true;
  const yue2Mode = useBackendStore((s) => s.activeBackendId === 'yue2');
  const heartmulaMode = useBackendStore((s) => s.activeBackendId === 'heartmula');
  const flashMode = useBackendStore((s) => s.activeBackendId === 'flash');
  const leadSheetMode = yue2Mode || heartmulaMode || flashMode;
  const useOriginalRecording = heartmulaMode || flashMode;
  // MM3 covers replay the source's encoded codes (a plank): no score, no ACE settings.
  const mm3Mode =
    useBackendStore((s) => s.activeBackendId === 'minimax-m3') &&
    capabilities?.features.coverCodeForcing === true;
  const audioOnly = audioTransformMode || mm3Mode;
  const [mm3Cover, setMm3Cover] = useCoverState<Mm3CoverSettings>(
    'mm3Cover',
    restoreMm3Cover({}),
    restoreMm3Cover,
  );
  const [heartmulaTags, setHeartmulaTags] = useCoverState<HeartmulaCoverTags>('heartmulaTags', EMPTY_HEARTMULA_TAGS);
  const [heartmulaSeed, setHeartmulaSeed] = useCoverState('heartmulaSeed', -1);
  const [heartmulaErrorOf, setHeartmulaErrorOf] = useState<{
    sourceKey: string;
    message: string;
  } | null>(null);
  const sa3AdaptersQuery = useQuery({
    ...stableStepAdaptersOptions(),
    enabled: audioTransformMode,
  });
  const [sa3Transform, setSa3Transform] = useCoverState('sa3Transform', 0.3);
  const [sa3Seed, setSa3Seed] = useCoverState('sa3Seed', -1);
  const [sa3Adapter, setSa3Adapter] = useCoverState('sa3Adapter', '');
  const yue2Models = useBackendStore((s) => s.models.yue2);
  const [sourceMode, setSourceMode] = useCoverState<'audio' | 'musicxml'>('sourceMode', 'audio');
  const [draftName, setDraftName] = useCoverState('draftName', '');
  const [sourceWidth, setSourceWidth] = usePersistedState('hs-cover-source-width', 320);
  const [scoreWidth, setScoreWidth] = usePersistedState('hs-cover-score-width', 560);
  const [settingsWidth, setSettingsWidth] = usePersistedState('hs-cover-settings-width', 420);
  const [scoreHeight, setScoreHeight] = usePersistedState('hs-cover-score-height', 320);
  const startResize = (
    event: React.MouseEvent,
    width: number,
    setWidth: (value: number) => void,
    min: number,
    max: number,
  ) => startDragResize(event, 'x', width, setWidth, min, max);
  const startScoreResize = (event: React.MouseEvent) =>
    startDragResize(event, 'y', scoreHeight, setScoreHeight, 160, 900, -1);

  // ── Source audio state ──
  // The source's state, its refs and the document opener are
  // hooks/useCoverSource; the render job ref stays with the job machine.
  const coverRenderJobRef = useRef('');

  // ── Song details ──
  const [songArtist, setSongArtist] = useCoverState<string>('songArtist', '');
  const [songTitle, setSongTitle] = useCoverState<string>('songTitle', '');
  const [lyrics, setLyrics] = useCoverState<string>('lyrics', '');
  const [lyricsSource, setLyricsSource] = useCoverState<'dataset-sidecar' | null>('lyricsSource', null);
  const [datasetAnalysis, setDatasetAnalysis] = useCoverState('datasetAnalysis', false);
  const [sheetScoreSource, setSheetScoreSource] = useCoverState<string | null>('sheetScoreSource', null);
  const [chordQuality, setChordQuality] = useCoverState<CoverLeadSheetResult['chordQuality'] | null>('chordQuality', null);
  const [leadSheetSource, setLeadSheetSource] = useCoverState<CoverLeadSheetSource | null>(
    'leadSheetSource',
    null,
    (saved) => readLeadSheetSource(saved) ?? null,
  );
  // dettato's evidence repairer: on unless switched off; a saved draft without the field is on.
  const [dettatoRepair, setDettatoRepair] = useCoverState<boolean>(
    'dettatoRepair',
    true,
    (saved) => saved !== false,
  );
  const {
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
  } = useCoverSource({ onLeadSheetSource: setLeadSheetSource });


  // ── Cover settings ──
  const [audioCoverStrength, setAudioCoverStrength] = useCoverState<number>('audioCoverStrength', 0.5);
  const [coverNoiseStrength, setCoverNoiseStrength] = useCoverState<number>('coverNoiseStrength', 0);
  const [coverNoiseMethod, setCoverNoiseMethod] = useCoverState<string>('coverNoiseMethod', '');
  const [tempoScale, setTempoScale] = useCoverState<number>('tempoScale', 1.0);
  const [pitchShift, setPitchShift] = useCoverState<number>('pitchShift', 0);
  const [bpmCorrection, setBpmCorrection] = useCoverState<number>('bpmCorrection', 1);
  const [bpmOverride, setBpmOverride] = useCoverState<number | null>('bpmOverride', null);
  const [keyOverride, setKeyOverride] = useCoverState<string | null>('keyOverride', null);
  const [noFsq, setNoFsq] = useCoverState<boolean>('noFsq', false);
  const [instrumental, setInstrumental] = useCoverState<boolean>('coverInstrumental', false);
  const [sourceLatentUrl, setSourceLatentUrl] = useCoverState<string>('sourceLatentUrl', '');
  const [vocalLanguage, setVocalLanguage] = useCoverState<string>('coverVocalLanguage', 'en');
  const [timbreOverridePath, setTimbreOverridePath] = useCoverState<string>('coverTimbreOverride', '');
  const [renderMode, setRenderMode] = useCoverState<Yue2RenderMode>(
    'pairMode',
    'base',
    restoreRenderMode,
  );
  const [yue2Ar, setYue2Ar] = useCoverState('yue2Ar', '');
  const [yue2Nar, setYue2Nar] = useCoverState('yue2Nar', '');
  // #304: Base renders with no adapters, so a pair picked in the model picker
  // was silently dropped. Custom's empty slots take the picker's pair, and a
  // studio with no mode saved, loaded or clicked yet opens in Custom when the
  // picker holds both halves. A saved mode always wins.
  const [modeChosen, setModeChosen] = useState(
    () => restore<string | null>('pairMode', null) !== null,
  );
  const chooseRenderMode = (mode: Yue2RenderMode) => {
    setModeChosen(true);
    setRenderMode(mode);
  };
  const pickerAr = String(yue2Models?.defaults?.lmAdapterAr ?? '');
  const pickerNar = String(yue2Models?.defaults?.lmAdapterNar ?? '');
  // Render-time and self-converging: a slot only takes the picker's half while
  // it is empty, and the mode is auto-chosen at most once.
  if (pickerAr && !yue2Ar) setYue2Ar(pickerAr);
  if (pickerNar && !yue2Nar) setYue2Nar(pickerNar);
  if (pickerAr && pickerNar && !modeChosen) {
    setModeChosen(true);
    setRenderMode('custom');
  }
  // ── Target artist ──
  // The three snapshots, the artist and preset the controls edit, the YuE2
  // album list and both seeding blocks are hooks/useCoverArtists; it is called
  // here because the album list follows the render mode above.
  const {
    artists,
    allSets,
    allPresets,
    isLoadingArtists,
    isLoadingYue2Artists,
    selectedArtistId,
    setSelectedArtistId,
    selectedPreset,
    setSelectedPreset,
    artistCaption,
    setArtistCaption,
    artistPresets,
    yue2Artists,
    selectedYue2ArtistId,
    setSelectedYue2ArtistId,
    selectedYue2LyricsSetId,
    setSelectedYue2LyricsSetId,
    yue2AlbumsForArtistId,
    setYue2AlbumsForArtistId,
    yue2Albums,
    setYue2Albums,
  } = useCoverArtists({ leadSheetMode, audioTransformMode, yue2Mode, renderMode });
  const [coveringBand, setCoveringBand] = useCoverState<string>('coveringBand', '');
  // Build by section: the mode, the session and the lyrics draft it writes
  // before its first take are hooks/useCoverBuild.
  const {
    buildMode,
    setBuildMode,
    buildSessionId,
    setBuildSessionId,
    buildLyricsDraft,
    setBuildLyricsDraft,
  } = useCoverBuild();
  const [coverVoices, setCoverVoices] = useCoverState<'vocal' | 'both'>('coverVoices', 'both');
  const [keepChords, setKeepChords] = useCoverState('keepChords', false);
  const [instrumentalMode, setInstrumentalMode] = useCoverState<'overlap' | 'resting'>('instrumentalMode', 'overlap');
  const [coverTempoMode, setCoverTempoMode] = useCoverState<'free' | 'source' | 'set'>('coverTempoMode', 'free');
  const [coverBpm, setCoverBpm] = useCoverState('coverBpm', 120);
  const [coverKeyShift, setCoverKeyShift] = useCoverState('coverKeyShift', 0);
  const [vocalOctave, setVocalOctave] = useCoverState('flashVocalOctave', 0);
  const [coverCfgScale, setCoverCfgScale] = useCoverState('coverCfgScale', 1);
  const [coverGuide, setCoverGuide] = useCoverState<CoverGuideState>(
    'coverGuide',
    { ...COVER_GUIDE_DEFAULT },
    (saved) => ({ ...COVER_GUIDE_DEFAULT, ...saved }),
  );
  // Cover's own AR strength; it replaces the adapter picker's AR scale in every Cover request.
  const [coverArStrength, setCoverArStrength] = useState(COVER_AR_DEFAULT);
  const [coverLyricSchedule, setCoverLyricSchedule] = useCoverState<'off' | 'bias' | 'mask'>('coverLyricSchedule', 'off');
  const [captionMode, setCaptionMode] = useCoverState('captionMode', 'custom');
  // The dataset tracks, tagged with the adapter they came from: a pick whose
  // adapter is no longer the one on screen is not shown at all, which is what
  // clearing the list on every switch used to do.
  const [captionTrackSet, setCaptionTrackSet] = useState<{
    adapter: string;
    tracks: Yue2SourceTrack[];
  }>({ adapter: '', tracks: [] });
  const readinessQuery = useQuery({
    ...snapshotOptions<Yue2CoverReadiness>(
      'cover',
      leadSheetReadinessPath(leadSheetSource ?? undefined, dettatoRepair),
    ),
    enabled: leadSheetMode && !!token,
  });
  const readiness = readinessQuery.data ?? null;
  const selectedSource = selectedLeadSheetSource(leadSheetSource, readiness?.source);
  const coverDocumentQuery = useQuery({
    ...documentOptions(coverDraftId),
    enabled: leadSheetMode && !!token && !!coverDraftId,
  });
  useEffect(() => {
    const document = coverDocumentQuery.data?.document;
    if (document?.id !== coverDraftId || sourceHydratedRef.current === coverDraftId) return;
    sourceHydratedRef.current = coverDraftId;
    setLeadSheetSource(readLeadSheetSource(document.data.leadSheetSource) ?? null);
    setDettatoRepair(document.data.dettatoRepair !== false);
  }, [
    coverDocumentQuery.data,
    coverDraftId,
    setDettatoRepair,
    setLeadSheetSource,
    // A stable ref; listed because it now crosses the hook boundary.
    sourceHydratedRef,
  ]);
  const sheetRequestRef = useRef(0);
  const [sheetPreparing, setSheetPreparing] = useState(false);
  const [sheetError, setSheetError] = useState('');
  const [sheetAbc, setSheetAbc] = useCoverState('sheetAbc', '');
  const [scoreSections, setScoreSections] = useCoverState<Yue2ScoreSection[]>('scoreSections', []);
  // The score section playing or last picked, marked in Prepare's lyric rows.
  // Kept with the score it indexes, so a new score drops it.
  const [activeSectionOf, setActiveSectionOf] = useState<{ abc: string; index: number } | null>(
    null,
  );
  const activeSection = activeSectionOf?.abc === sheetAbc ? activeSectionOf.index : null;
  // Prepare's selection and playback in the score view (Hear score).
  const [scoreHighlight, setScoreHighlight] = useState<[number, number] | null>(null);
  const [scorePlay, setScorePlay] = useState<{ range: ScoreRange | null } | null>(null);
  const [scorePlaying, setScorePlaying] = useState(false);
  // Every start of the score player, so the recording can be silenced by any of them.
  const [scoreStarts, setScoreStarts] = useState(0);
  const onScorePlaying = (playing: boolean) => {
    setScorePlaying(playing);
    if (playing) setScoreStarts((n) => n + 1);
  };
  // A new object each call, so asking to stop is acted on even when nothing was playing from a range.
  const playScore = (range: ScoreRange | null) => setScorePlay({ range });
  // ½×/2× on the score tempo, for when the transcriber counted half or double time.
  const [scoreTempoScale, setScoreTempoScale] = useCoverState('scoreTempoScale', {
    abc: '',
    factor: 1,
  });
  const [scoreDetailsConfirm, setScoreDetailsConfirm] = useState(false);
  const [sheetAudioUrl, setSheetAudioUrl] = useCoverState('sheetAudioUrl', '');
  const [approvedSheet, setApprovedSheet] = useCoverState<{
    abc: string;
    sourceId: string;
    sourceLabel: string;
    audioUrl: string;
    key: string;
  } | null>('approvedSheet', null);

  // ── Generation ──
  const [isGenerating, setIsGenerating] = useState(false);
  // The render workflow reports no percentage; the queue item carries the engine's.
  const genProgress = 0;
  const [genStage, setGenStage] = useState('');
  const [, setActiveJobId] = useState<string | null>(null);
  const [queueItemId, setQueueItemId] = useState<string | null>(null);

  // ── Advanced Mode (SuperSep) ──
  // Split result, controls, job id and in-flight progress live in
  // coverStemsStore — component-local state here was destroyed by leaving
  // the tab, since that unmounts CoverStudio (#135).
  const [advancedMode, setAdvancedMode] = useCoverState('advancedMode', false);
  const [sepLevel, setSepLevel] = useCoverState<SeparationLevel>('sepLevel', 1);
  const {
    sepJobId,
    sepStems,
    stemControls,
    showMixer,
    isSeparating,
    sepProgress,
    sepMessage,
    setShowMixer,
    setStemControls,
    startSeparation: startStemSeparation,
    clearStems,
  } = useCoverStemsStore(
    useShallow((s) => ({
      sepJobId: s.sepJobId,
      sepStems: s.sepStems,
      stemControls: s.stemControls,
      showMixer: s.showMixer,
      isSeparating: s.isSeparating,
      sepProgress: s.sepProgress,
      sepMessage: s.sepMessage,
      setShowMixer: s.setShowMixer,
      setStemControls: s.setStemControls,
      startSeparation: s.startSeparation,
      clearStems: s.clearStems,
    })),
  );
  const sourceKey = JSON.stringify([
    sourceMode,
    sourceAudioUrl,
    sourceSongId,
    sourceAssetId,
    !useOriginalRecording && advancedMode && sepJobId,
    !useOriginalRecording && advancedMode && sepStems?.length,
    !useOriginalRecording && advancedMode && stemControls,
  ]);
  const heartmulaError = heartmulaErrorOf?.sourceKey === sourceKey ? heartmulaErrorOf.message : '';
  const setHeartmulaError = (message: string) =>
    setHeartmulaErrorOf(message ? { sourceKey, message } : null);
  const sourceKeyRef = useRef(sourceKey);
  const sourceResetKeyRef = useRef(sourceKey);
  const skipSourceResetRef = useRef(false);
  useEffect(() => {
    sourceKeyRef.current = sourceKey;
  });

  const showToast = notify;
  // `notify` is a mutable host binding; read it through a ref so callbacks that
  // toast do not list it as a dependency the compiler cannot preserve.
  const showToastRef = useLatest(showToast);

  return {
    coverSource, t, token, gp, settings, audioTransformMode, yue2Mode, heartmulaMode, flashMode,
    useOriginalRecording, vocalOctave, setVocalOctave, leadSheetMode, mm3Mode, audioOnly, mm3Cover, setMm3Cover, heartmulaTags, setHeartmulaTags,
    heartmulaSeed, setHeartmulaSeed, sa3AdaptersQuery, sa3Transform, setSa3Transform, sa3Seed,
    setSa3Seed, sa3Adapter, setSa3Adapter, yue2Models, sourceMode, setSourceMode, draftName,
    setDraftName, sourceWidth, setSourceWidth, scoreWidth, setScoreWidth, settingsWidth,
    setSettingsWidth, scoreHeight, startResize, startScoreResize, coverRenderJobRef, songArtist,
    setSongArtist, songTitle, setSongTitle, lyrics, setLyrics, lyricsSource, setLyricsSource,
    datasetAnalysis, setDatasetAnalysis, sheetScoreSource, setSheetScoreSource, chordQuality,
    setChordQuality, leadSheetSource, setLeadSheetSource, dettatoRepair, setDettatoRepair,
    sourceFileName, setSourceFileName, sourceAudioUrl, setSourceAudioUrl, sourceAssetId,
    setSourceAssetId, coverDraftId, setCoverDraftId, coverDraftRevision, setCoverDraftRevision,
    sourceSongId, setSourceSongId, metadata, setMetadata, analysis, setAnalysis,
    useDetectedDetails, setUseDetectedDetails, uploadMut, isUploading, isAnalyzing, setIsAnalyzing,
    sourceChanging, setSourceChanging, sourceChangeRef, sourceHydratedRef, sourceLookupRef,
    lyricEditRef, instrumentalEditRef, coverWorkflowJobRef, openUploadedAsset, audioCoverStrength,
    setAudioCoverStrength, coverNoiseStrength, setCoverNoiseStrength, coverNoiseMethod,
    setCoverNoiseMethod, tempoScale, setTempoScale, pitchShift, setPitchShift, bpmCorrection,
    setBpmCorrection, bpmOverride, setBpmOverride, keyOverride, setKeyOverride, noFsq, setNoFsq,
    instrumental, setInstrumental, sourceLatentUrl, setSourceLatentUrl, vocalLanguage,
    setVocalLanguage, timbreOverridePath, setTimbreOverridePath, renderMode, setRenderMode, yue2Ar,
    setYue2Ar, yue2Nar, setYue2Nar, setModeChosen, chooseRenderMode, pickerAr, pickerNar, artists,
    allSets, allPresets, isLoadingArtists, isLoadingYue2Artists, selectedArtistId,
    setSelectedArtistId, selectedPreset, setSelectedPreset, artistCaption, setArtistCaption,
    artistPresets, yue2Artists, selectedYue2ArtistId, setSelectedYue2ArtistId,
    selectedYue2LyricsSetId, setSelectedYue2LyricsSetId, yue2AlbumsForArtistId,
    setYue2AlbumsForArtistId, yue2Albums, setYue2Albums, coveringBand, setCoveringBand, buildMode,
    setBuildMode, buildSessionId, setBuildSessionId, buildLyricsDraft, setBuildLyricsDraft,
    coverVoices, setCoverVoices, keepChords, setKeepChords, instrumentalMode, setInstrumentalMode,
    coverTempoMode, setCoverTempoMode, coverBpm, setCoverBpm, coverKeyShift, setCoverKeyShift,
    coverCfgScale, setCoverCfgScale, coverGuide, setCoverGuide, coverArStrength,
    setCoverArStrength, coverLyricSchedule, setCoverLyricSchedule, captionMode, setCaptionMode,
    captionTrackSet, setCaptionTrackSet, readinessQuery, readiness, selectedSource,
    coverDocumentQuery, sheetRequestRef, sheetPreparing, setSheetPreparing, sheetError,
    setSheetError, sheetAbc, setSheetAbc, scoreSections, setScoreSections, setActiveSectionOf,
    activeSection, scoreHighlight, setScoreHighlight, scorePlay, scorePlaying, scoreStarts,
    onScorePlaying, playScore, scoreTempoScale, setScoreTempoScale, scoreDetailsConfirm,
    setScoreDetailsConfirm, sheetAudioUrl, setSheetAudioUrl, approvedSheet, setApprovedSheet,
    isGenerating, setIsGenerating, genProgress, genStage, setGenStage, setActiveJobId, queueItemId,
    setQueueItemId, advancedMode, setAdvancedMode, sepLevel, setSepLevel, sepJobId, sepStems,
    stemControls, showMixer, isSeparating, sepProgress, sepMessage, setShowMixer, setStemControls,
    startStemSeparation, clearStems, sourceKey, heartmulaError, setHeartmulaError, sourceKeyRef,
    sourceResetKeyRef, skipSourceResetRef, showToast, showToastRef,
  };
}
