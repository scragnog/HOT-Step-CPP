import { StylePresetSelect } from '@/components/create/StylePresetSelect';
import { StylePresetPool } from '@/components/create/StylePresetPool';
import type { StylePreset } from '@/components/create/stylePresetData';
import { coverStyleInputs } from './coverStylePool';
import { coverRefusal } from './coverCompatibility';
// CoverStudio.tsx — Main Cover Studio orchestrator
// Composes: SourcePanel, ArtistSettingsPanel

import { pollWhile } from '../../queries/contract';
import type { Yue2CoverResult } from '../../services/yue2CoverApi';
import { useMutation, useQuery } from '@tanstack/react-query';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import type { LyricsSet } from '@/services/lireekApi';
import React, { useState, useEffect, useCallback, useRef } from 'react';
import type { Song } from '@/types';
import { Search, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAuth } from '../../context/AuthContext';
import { useGlobalParamsStore } from '../../context/GlobalParamsContext';
import { flashRendererParams } from '@/stores/globalParamsStore';
import { usePersistedState } from '../../hooks/usePersistedState';
import { DEFAULT_SETTINGS, type AppSettings } from '../settings/SettingsPanel';
import { apiClient, ApiError } from '../../services/httpClient';
import { useUpload } from '../../queries/writes';
import { lireekApi, type Artist, type AlbumPreset } from '../../services/lireekApi';
import type { SeparationLevel } from '../../services/supersepApi';
import { SourcePanel } from '@/components/cover-studio/source/SourcePanel';
import { ArtistSettingsPanel } from '@/components/cover-studio/source/ArtistSettingsPanel';
import { BackendCapabilityGate } from '@/components/shared/status/BackendCapabilityGate';
import { StemMixer } from '../shared/StemMixer';
import { useCoverStemsStore } from '../../stores/coverStemsStore';
import {
  addManualQueueItem, updateManualQueueItem,
  completeManualQueueItem, failManualQueueItem,
} from '@/stores/audioGenQueueStore';
import {
  persist, restore, getTrackCache, saveTrackCacheEntry, transposeKey, yue2CoverContentMissing,
  type AudioMetadata, type AudioAnalysis,
  renderOwnsBusy, sourceDraftPending,
} from '@/components/cover-studio/source/coverStudioUtils';
import { VOCAL_LANGUAGES } from '@/constants/languages';
import { useStudioDraftMirror } from '../../services/studioDraftMirror';
import { studioDraftsApi } from '../../services/studioDraftsApi';
import { applyReopenedEngine } from './reopenEngine';
import type { Yue2Renderer } from '@/components/create/Yue2RendererSelect';
import { SavedCovers } from './SavedCovers';
import { exportPrepare, structureHash, withoutAlignment, type PrepareV2 } from '@/utils/lyrics/yue2Prepare';
import { normalizeAbc } from '../../../../server/src/contracts/yue2Prepare';
import { LyricsSectionHighlight } from './lyrics/LyricsSectionHighlight';
import type { LatentMetadata } from '@/components/shared/songs/LatentImport';
import { loadSelections, saveSelections } from '@/components/lyric-studio/write/ProviderSelector';
import { useCapabilities } from '@/hooks/useCapabilities';
import { stableStepAdaptersOptions } from '@/queries/global-models/options';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { useBackendStore } from '@/stores/backendStore';
import { fetchYue2CaptionSource, resolveYue2Caption, yue2PickAtEnqueue, type Yue2SourceTrack } from '@/utils/lyrics/yue2CaptionSource';
import { yue2CoverApi, type Yue2CoverDatasetMetadata, type Yue2CoverJob, type Yue2CoverReadiness,
  type Yue2ScoreSection } from '@/services/yue2CoverApi';
import type { CoverLeadSheetSource, CoverLeadSheetResult } from '../../../../server/src/contracts/studioWorkflows';
import { LeadSheetSourcePicker } from './lyrics/LeadSheetSourcePicker';
import { readLeadSheetSource, selectedLeadSheetSource, leadSheetReadinessPath, leadSheetScoreUpdate } from './lyrics/leadSheetSource';
import { documentOptions } from '@/queries/cover-lyrics/workflows';
import { HeartmulaCoverPanel } from './mm3/HeartmulaCoverPanel';
import { Mm3CoverPanel, type Mm3SourceFacts } from './mm3/Mm3CoverPanel';
import { restoreMm3Cover, mm3CoverInput, mm3CoverReady, type Mm3CoverSettings } from './mm3/mm3CoverState';
import { EMPTY_HEARTMULA_TAGS, heartmulaTagInputs, validHeartmulaTags, type HeartmulaCoverTags } from './mm3/heartmulaCoverState';
import { Yue2CoverPanel, COVER_AR_DEFAULT, clampCoverAr, COVER_GUIDE_DEFAULT, coverGuideBlock, type CoverGuideState } from './build/Yue2CoverPanel';
import { resolveYue2Render, type Yue2RenderMode } from './build/yue2RenderMode';
import { Yue2CoverScore } from './build/Yue2CoverScore';
import { CoverResizeHandle } from './source/CoverResizeHandle';
import { startDragResize } from './source/startDragResize';
import { MusicXmlImport } from './lyrics/MusicXmlImport';
import { PrepareStructure } from './lyrics/PrepareStructure';
import { mainMeter, type ScoreRange } from './build/prepareView';
import { PrepareLyrics } from './lyrics/PrepareLyrics';
import { useYue2Prepare, PREPARE_DRAFT_KEY, type PrepareCut } from './build/useYue2Prepare';
import { Yue2BuildPage, buildCaption, buildNext, draftText, finishSavedBuild, onBuildSaved, useYue2Build, type BuildSettings } from './build/Yue2Build';
import { barRanges } from '@/utils/abc/abcSectionMove';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';
import { Toggle } from '@/components/shared/controls/Toggle';
import { notify } from '@/components/shared/feedback/Toast';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { AbcChart } from './lyrics/AbcChart';
import { coverWorkflowApi, waitForCoverJob, type CoverDraftResult } from '@/services/coverWorkflowApi';
import { coverLyricWorkflowApi as workflowApi } from '@/queries/cover-lyrics/workflows';
import { errorMessage } from '@/utils/format/errorMessage';
import { plural } from '@/utils/format/plural';

/** Builds with a Save song queued or rendering: Delete build waits, because the render reads the build's files. */
const _savingBuilds = new Map<string, number>();
// Survives Cover Studio remounts (it unmounts when you leave the tab) so a
// previously-sent library track isn't re-applied every time you revisit (#61).
let _lastConsumedCoverTs = 0;
const coverSourceConsumed = (ts: number) => ts === _lastConsumedCoverTs;
const noteCoverSourceConsumed = (ts: number) => { _lastConsumedCoverTs = ts; };
// ABC mode suffixes SheetSage2-Refined's key_mode writes (K:Ddor, K:Gmix, ...).
const KEY_MODES: Record<string, string> = { dor: 'dorian', phr: 'phrygian', lyd: 'lydian', mix: 'mixolydian', loc: 'locrian' };

function coverScoreKeyLabel(abc: string): string {
  const key = abc.match(/^K:\s*([A-Ga-g][#b]?)(mix|dor|phr|lyd|loc|m)?(?:\s+(minor|major|maj))?(?=\s|$)/m);
  if (!key) return '';
  if (key[2] && KEY_MODES[key[2]]) return `${key[1]} ${KEY_MODES[key[2]]}`;
  return `${key[1]} ${key[2] || key[3]?.toLowerCase() === 'minor' ? 'minor' : 'major'}`;
}

/** The score choices params.yue2Cover carries for `s`, its key moved from score `abc`'s. */
function coverChoicesFor(abc: string, s: Omit<BuildSettings, 'arStrength'>) {
  const sourceKey = coverScoreKeyLabel(abc);
  const movedKey = s.keyShift && sourceKey ? transposeKey(sourceKey, s.keyShift) : '';
  const abcMode = (label: string) => Object.entries(KEY_MODES).reduce(
    (text, [suffix, name]) => text.replace(new RegExp(` ${name}$`), suffix), label);
  const key = movedKey ? abcMode(movedKey.replace(/ major$/, '').replace(/ minor$/, 'm')) : 'source';
  return { voices: s.voices, tempo: s.tempo, key, ...(movedKey ? { keyShift: s.keyShift } : {}), cfgScale: s.cfgScale };
}

/** A build's settings, read back from its params. */
function buildSettingsOf(params: Record<string, unknown>): BuildSettings {
  const cover = (params.yue2Cover ?? {}) as Record<string, unknown>;
  const ar = Number((params.yue2Pick as Record<string, unknown> | undefined)?.lmAdapterArScale);
  return { voices: cover.voices === 'vocal' ? 'vocal' : 'both',
    tempo: typeof cover.tempo === 'number' || cover.tempo === 'source' ? cover.tempo : 'free',
    keyShift: Number(cover.keyShift ?? 0), cfgScale: Number(params.yue2CfgScale ?? cover.cfgScale ?? 1),
    arStrength: Number.isFinite(ar) ? ar : COVER_AR_DEFAULT };
}

interface CoverStudioProps {
  /** A library track from the song menu: to cover ("Use as cover source", #61), or with `reopen`
   *  to open the setup that made it (#531). */
  coverSource?: { song: Song; timestamp: number; reopen?: boolean } | null;
}

export const CoverStudio: React.FC<CoverStudioProps> = ({ coverSource }) => {
  const { t } = useTranslation();
  const { token } = useAuth();
  // Only actions are used from here; a live subscription would re-render the
  // whole studio on every unrelated global knob change.
  const gp = useGlobalParamsStore.getState();
  const [settings] = usePersistedState<AppSettings>('ace-settings', DEFAULT_SETTINGS);
  const { capabilities } = useCapabilities();
  const backendId = useBackendStore(s => s.activeBackendId);
  const audioTransformMode = capabilities?.features.cover === true && capabilities.features.coverAudioTransform === true;
  const yue2Mode = useBackendStore(s => s.activeBackendId === 'yue2');
  const heartmulaMode = useBackendStore(s => s.activeBackendId === 'heartmula');
  const flashMode = useBackendStore(s => s.activeBackendId === 'flash');
  const leadSheetMode = yue2Mode || heartmulaMode || flashMode;
  const useOriginalRecording = heartmulaMode || flashMode;
  // MM3 covers replay the source's encoded codes (a plank): no score, no ACE settings.
  const mm3Mode = useBackendStore(s => s.activeBackendId === 'minimax-m3') && capabilities?.features.coverCodeForcing === true;
  const audioOnly = audioTransformMode || mm3Mode;
  const [mm3Cover, setMm3Cover] = useState<Mm3CoverSettings>(() => restoreMm3Cover(restore('mm3Cover', {})));
  useEffect(() => { persist('mm3Cover', mm3Cover); }, [mm3Cover]);
  const [heartmulaTags, setHeartmulaTags] = useState(() => restore<HeartmulaCoverTags>('heartmulaTags', EMPTY_HEARTMULA_TAGS));
  const [heartmulaSeed, setHeartmulaSeed] = useState(() => restore('heartmulaSeed', -1));
  const [heartmulaErrorOf, setHeartmulaErrorOf] = useState<{ sourceKey: string; message: string } | null>(null);
  useEffect(() => { persist('heartmulaTags', heartmulaTags); }, [heartmulaTags]);
  useEffect(() => { persist('heartmulaSeed', heartmulaSeed); }, [heartmulaSeed]);
  const sa3AdaptersQuery = useQuery({ ...stableStepAdaptersOptions(), enabled: audioTransformMode });
  const [sa3Transform, setSa3Transform] = useState(() => restore('sa3Transform', 0.3));
  const [sa3Seed, setSa3Seed] = useState(() => restore('sa3Seed', -1));
  const [sa3Adapter, setSa3Adapter] = useState(() => restore('sa3Adapter', ''));
  useEffect(() => { persist('sa3Transform', sa3Transform); }, [sa3Transform]);
  useEffect(() => { persist('sa3Seed', sa3Seed); }, [sa3Seed]);
  useEffect(() => { persist('sa3Adapter', sa3Adapter); }, [sa3Adapter]);
  const yue2Models = useBackendStore(s => s.models.yue2);
  const [sourceMode, setSourceMode] = useState<'audio' | 'musicxml'>(() => restore('sourceMode', 'audio'));
  const [sourceWidth, setSourceWidth] = usePersistedState('hs-cover-source-width', 320);
  const [scoreWidth, setScoreWidth] = usePersistedState('hs-cover-score-width', 560);
  const [settingsWidth, setSettingsWidth] = usePersistedState('hs-cover-settings-width', 420);
  const [scoreHeight, setScoreHeight] = usePersistedState('hs-cover-score-height', 320);
  const startResize = (event: React.MouseEvent, width: number, setWidth: (value: number) => void, min: number, max: number) =>
    startDragResize(event, 'x', width, setWidth, min, max);
  const startScoreResize = (event: React.MouseEvent) => startDragResize(event, 'y', scoreHeight, setScoreHeight, 160, 900, -1);

  // ── Source audio state ──
  const [sourceFileName, setSourceFileName] = useState(() => restore<string>('sourceFileName', ''));
  const [sourceAudioUrl, setSourceAudioUrl] = useState(() => restore<string>('sourceAudioUrl', ''));
  const [sourceAssetId, setSourceAssetId] = useState(() => restore<string>('sourceAssetId', ''));
  const [coverDraftId, setCoverDraftId] = useState(() => restore<string>('coverDraftId', ''));
  const [coverDraftRevision, setCoverDraftRevision] = useState(() => restore<number>('coverDraftRevision', 0));
  const coverWorkflowJobRef = useRef('');
  const coverRenderJobRef = useRef('');
  const [sourceSongId, setSourceSongId] = useState(() => restore<string>('sourceSongId', ''));
  const [metadata, setMetadata] = useState<AudioMetadata | null>(() => restore('metadata', null));
  const [analysis, setAnalysis] = useState<AudioAnalysis | null>(() => restore('analysis', null));
  const [useDetectedDetails, setUseDetectedDetails] = usePersistedState('hs-cover-use-detected-details', true);
  const uploadMut = useUpload<{ audio_url?: string; asset_id?: string }>();
  const isUploading = uploadMut.isPending;
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // ── Song details ──
  const [songArtist, setSongArtist] = useState(() => restore<string>('songArtist', ''));
  const [songTitle, setSongTitle] = useState(() => restore<string>('songTitle', ''));
  const [lyrics, setLyrics] = useState(() => restore<string>('lyrics', ''));
  const [lyricsSource, setLyricsSource] = useState<'dataset-sidecar' | null>(() => restore('lyricsSource', null));
  const [datasetAnalysis, setDatasetAnalysis] = useState(() => restore('datasetAnalysis', false));
  const [sheetScoreSource, setSheetScoreSource] = useState<string | null>(() => restore('sheetScoreSource', null));
  const [chordQuality, setChordQuality] = useState<CoverLeadSheetResult['chordQuality'] | null>(() => restore('chordQuality', null));
  const [leadSheetSource, setLeadSheetSource] = useState<CoverLeadSheetSource | undefined>(() => readLeadSheetSource(restore('leadSheetSource', null)));
  // dettato's evidence repairer: on unless switched off; a saved draft without the field is on.
  const [dettatoRepair, setDettatoRepair] = useState<boolean>(() => restore<boolean>('dettatoRepair', true) !== false);
  const [sourceChanging, setSourceChanging] = useState(false);
  const sourceChangeRef = useRef(false);
  const sourceHydratedRef = useRef('');
  const sourceLookupRef = useRef(0);
  const lyricEditRef = useRef(0);
  const instrumentalEditRef = useRef(0);

  // ── Target artist ──
  const artistsQuery = useQuery(snapshotOptions<Artist[]>('lireek', '/lireek/artists'));
  const setsQuery = useQuery(snapshotOptions<LyricsSet[]>('lireek', '/lireek/lyrics-sets'));
  const presetsQuery = useQuery(snapshotOptions<{ presets: AlbumPreset[] }>('lireek', '/lireek/presets'));
  const artists = artistsQuery.data ?? [];
  const allSets = setsQuery.data ?? [];
  const allPresets = presetsQuery.data?.presets ?? [];
  const isLoadingArtists = artistsQuery.isPending;
  const isLoadingYue2Artists = setsQuery.isPending || presetsQuery.isPending;
  const [selectedArtistId, setSelectedArtistId] = useState<number | null>(() => restore('selectedArtistId', null));
  const [selectedPreset, setSelectedPreset] = useState<AlbumPreset | null>(() => restore('selectedPreset', null));
  const [artistCaption, setArtistCaption] = useState(() => restore<string>('artistCaption', ''));
  const artistPresets = allSets.filter(ls => ls.artist_id === selectedArtistId).map(ls => ({
    lsId: ls.id, album: ls.album || String(ls.id), preset: allPresets.find(p => p.lyrics_set_id === ls.id) ?? null,
  }));

  // ── Cover caption LLM ──
  const [coverCaptionProvider, setCoverCaptionProvider] = useState(() => loadSelections().coverCaption.provider);
  const [coverCaptionModel, setCoverCaptionModel] = useState(() => loadSelections().coverCaption.model);
  // The background preset waterfall's caption leg; the manual regenerate is a
  // mutation — the button spins on either (see isGeneratingCaption below).
  const [bgCaptionPending, setBgCaptionPending] = useState(false);
  const captionRequestRef = useRef(0);
  const captionJobRef = useRef('');

  // ── Cover settings ──
  const [audioCoverStrength, setAudioCoverStrength] = useState(() => restore<number>('audioCoverStrength', 0.5));
  const [coverNoiseStrength, setCoverNoiseStrength] = useState(() => restore<number>('coverNoiseStrength', 0));
  const [coverNoiseMethod, setCoverNoiseMethod] = useState(() => restore<string>('coverNoiseMethod', ''));
  const [tempoScale, setTempoScale] = useState(() => restore<number>('tempoScale', 1.0));
  const [pitchShift, setPitchShift] = useState(() => restore<number>('pitchShift', 0));
  const [bpmCorrection, setBpmCorrection] = useState(() => restore<number>('bpmCorrection', 1));
  const [bpmOverride, setBpmOverride] = useState<number | null>(() => restore<number | null>('bpmOverride', null));
  const [keyOverride, setKeyOverride] = useState<string | null>(() => restore<string | null>('keyOverride', null));
  const [noFsq, setNoFsq] = useState(() => restore<boolean>('noFsq', false));
  const [instrumental, setInstrumental] = useState(() => restore<boolean>('coverInstrumental', false));
  const [sourceLatentUrl, setSourceLatentUrl] = useState(() => restore<string>('sourceLatentUrl', ''));
  const [vocalLanguage, setVocalLanguage] = useState(() => restore<string>('coverVocalLanguage', 'en'));
  const [timbreOverridePath, setTimbreOverridePath] = useState(() => restore<string>('coverTimbreOverride', ''));
  const [renderMode, setRenderMode] = useState<Yue2RenderMode>(() => {
    const saved = restore<string>('pairMode', 'base');
    return saved === 'pair' ? 'custom' : saved === 'artist' || saved === 'custom' ? saved : 'base';
  });
  const [yue2Ar, setYue2Ar] = useState(() => restore('yue2Ar', ''));
  const [yue2Nar, setYue2Nar] = useState(() => restore('yue2Nar', ''));
  // #304: Base renders with no adapters, so a pair picked in the model picker
  // was silently dropped. Custom's empty slots take the picker's pair, and a
  // studio with no mode saved, loaded or clicked yet opens in Custom when the
  // picker holds both halves. A saved mode always wins.
  const modeChosen = useRef(restore<string | null>('pairMode', null) !== null);
  const chooseRenderMode = (mode: Yue2RenderMode) => { modeChosen.current = true; setRenderMode(mode); };
  const pickerAr = String(yue2Models?.defaults?.lmAdapterAr ?? '');
  const pickerNar = String(yue2Models?.defaults?.lmAdapterNar ?? '');
  useEffect(() => {
    if (pickerAr) setYue2Ar(v => v || pickerAr);
    if (pickerNar) setYue2Nar(v => v || pickerNar);
    if (pickerAr && pickerNar && !modeChosen.current) { modeChosen.current = true; setRenderMode('custom'); }
  }, [pickerAr, pickerNar]);
  const [selectedYue2ArtistId, setSelectedYue2ArtistId] = useState<number | null>(() => restore('selectedYue2ArtistId', null));
  const [selectedYue2LyricsSetId, setSelectedYue2LyricsSetId] = useState<number | null>(() => restore('selectedYue2LyricsSetId', null));
  const eligibleIds = new Set(allPresets.filter(p => p.yue2_ar_adapter_path && p.yue2_nar_adapter_path).map(p => p.lyrics_set_id));
  const yue2Artists = artists.filter(a => allSets.some(ls => ls.artist_id === a.id && eligibleIds.has(ls.id)));
  const [yue2AlbumsForArtistId, setYue2AlbumsForArtistId] = useState<number | null>(null);
  const [yue2Albums, setYue2Albums] = useState<{ lsId: number; album: string; preset: AlbumPreset | null }[]>([]);
  const [coveringBand, setCoveringBand] = useState(() => restore<string>('coveringBand', ''));
  // Build by section: compose a few sections at a time and keep the best take.
  // The Build page (true) or the Prepare page (false).
  const [buildMode, setBuildMode] = useState(() => restore<boolean>('buildMode', false));
  const [buildSessionId, setBuildSessionId] = useState(() => restore<string>('buildSessionId', ''));
  useEffect(() => onBuildSaved(id => setBuildSessionId(cur => cur === id ? '' : cur)), []);
  // The build's own lyrics before its first session, tied to the source they
  // were written for. Prepare's lyrics and the dataset are never changed by it.
  const [buildLyricsDraft, setBuildLyricsDraft] = useState<{ source: string; text: string } | null>(() => restore('buildLyricsDraft', null));
  const [coverVoices, setCoverVoices] = useState<'vocal' | 'both'>(() => restore('coverVoices', 'both'));
  const [keepChords, setKeepChords] = useState(() => restore('keepChords', false));
  const [instrumentalMode, setInstrumentalMode] = useState<'overlap' | 'resting'>(() => restore('instrumentalMode', 'overlap'));
  const [coverTempoMode, setCoverTempoMode] = useState<'free' | 'source' | 'set'>(() => restore('coverTempoMode', 'free'));
  const [coverBpm, setCoverBpm] = useState(() => restore('coverBpm', 120));
  const [coverKeyShift, setCoverKeyShift] = useState(() => restore('coverKeyShift', 0));
  const [flashLanguage, setFlashLanguage] = useState(() => restore('flashLanguage', ''));
  const [flashKeyShift, setFlashKeyShift] = useState(() => restore('flashKeyShift', 0));
  const [vocalOctave, setVocalOctave] = useState(() => restore('flashVocalOctave', 0));
  const [coverCfgScale, setCoverCfgScale] = useState(() => restore('coverCfgScale', 1));
  const [coverGuide, setCoverGuide] = useState<CoverGuideState>(() => ({ ...COVER_GUIDE_DEFAULT, ...restore('coverGuide', {}) }));
  // Cover's own AR strength; it replaces the adapter picker's AR scale in every Cover request.
  const [coverArStrength, setCoverArStrength] = useState(COVER_AR_DEFAULT);
  const [coverLyricSchedule, setCoverLyricSchedule] = useState<'off' | 'bias' | 'mask'>(() => restore('coverLyricSchedule', 'off'));
  const [coverRenderer, setCoverRenderer] = useState<Yue2Renderer>(() => restore('coverRenderer', 'yue2'));
  const [captionMode, setCaptionMode] = useState(() => restore('captionMode', 'custom'));
  const [captionTracks, setCaptionTracks] = useState<Yue2SourceTrack[]>([]);
  const readinessQuery = useQuery({ ...snapshotOptions<Yue2CoverReadiness>('cover', leadSheetReadinessPath(leadSheetSource, dettatoRepair)), enabled: leadSheetMode && !!token });
  const readiness = readinessQuery.data ?? null;
  const selectedSource = selectedLeadSheetSource(leadSheetSource, readiness?.source);
  const coverDocumentQuery = useQuery({ ...documentOptions(coverDraftId), enabled: leadSheetMode && !!token && !!coverDraftId });
  useEffect(() => {
    const document = coverDocumentQuery.data?.document;
    if (document?.id !== coverDraftId || sourceHydratedRef.current === coverDraftId) return;
    sourceHydratedRef.current = coverDraftId;
    setLeadSheetSource(readLeadSheetSource(document.data.leadSheetSource));
    setDettatoRepair(document.data.dettatoRepair !== false);
  }, [coverDocumentQuery.data, coverDraftId]);
  const [sheetJob, setSheetJob] = useState<Yue2CoverJob | null>(null);
  const [sheetJobId, setSheetJobId] = useState('');
  const sheetJobRef = useRef('');
  const sheetRequestRef = useRef(0);
  const [sheetActivity, setSheetActivity] = useState<'transcribe' | 'approve' | null>(null);
  const sheetPreparing = sheetActivity !== null;
  const [pendingTranscription, setPendingTranscription] = useState<number | null>(null);
  const [sheetError, setSheetError] = useState('');
  const [sheetAbc, setSheetAbc] = useState(() => restore('sheetAbc', ''));
  const [scoreSections, setScoreSections] = useState<Yue2ScoreSection[]>(() => restore('scoreSections', []));
  // The score section playing or last picked, marked in Prepare's lyric rows.
  // Kept with the score it indexes, so a new score drops it.
  const [activeSectionOf, setActiveSectionOf] = useState<{ abc: string; index: number } | null>(null);
  const activeSection = activeSectionOf?.abc === sheetAbc ? activeSectionOf.index : null;
  // Prepare's selection and playback in the score view (Hear score).
  const [scoreHighlight, setScoreHighlight] = useState<[number, number] | null>(null);
  const [scorePlay, setScorePlay] = useState<{ range: ScoreRange | null } | null>(null);
  const [scorePlaying, setScorePlaying] = useState(false);
  // Every start of the score player, so the recording can be silenced by any of them.
  const [scoreStarts, setScoreStarts] = useState(0);
  const onScorePlaying = (playing: boolean) => { setScorePlaying(playing); if (playing) setScoreStarts(n => n + 1); };
  // A new object each call, so asking to stop is acted on even when nothing was playing from a range.
  const playScore = (range: ScoreRange | null) => setScorePlay({ range });
  // ½×/2× on the score tempo, for when the transcriber counted half or double time.
  const [scoreTempoScale, setScoreTempoScale] = useState(() => restore('scoreTempoScale', { abc: '', factor: 1 }));
  const [scoreDetailsConfirm, setScoreDetailsConfirm] = useState(false);
  const [sheetAudioUrl, setSheetAudioUrl] = useState(() => restore('sheetAudioUrl', ''));
  const [approvedSheet, setApprovedSheet] = useState<{ abc: string; sourceId: string; sourceLabel: string; audioUrl: string; key: string } | null>(() => restore('approvedSheet', null));

  // ── Generation ──
  const [isGenerating, setIsGenerating] = useState(false);
  const [completedSource, setCompletedSource] = useState<string | null>(null);
  const coverOpenRef = useRef(0);
  // Renders still reading the open cover (their draft is not made yet).
  const [preparingRenders, setPreparingRenders] = useState(0);
  // The render workflow reports no percentage; the queue item carries the engine's.
  const genProgress = 0;
  const [genStage, setGenStage] = useState('');
  const [, setActiveJobId] = useState<string | null>(null);
  const [queueItemId, setQueueItemId] = useState<string | null>(null);


  // ── Advanced Mode (SuperSep) ──
  // Split result, controls, job id and in-flight progress live in
  // coverStemsStore — component-local state here was destroyed by leaving
  // the tab, since that unmounts CoverStudio (#135).
  const [advancedMode, setAdvancedMode] = useState(() => restore('advancedMode', false));
  const [sepLevel, setSepLevel] = useState<SeparationLevel>(() => restore('sepLevel', 1) as SeparationLevel);
  const {
    sepJobId, sepStems, stemControls, showMixer, isSeparating, sepProgress, sepMessage,
    setShowMixer, setStemControls, startSeparation: startStemSeparation, clearStems,
  } = useCoverStemsStore();
  const sourceKey = JSON.stringify([sourceMode, sourceAudioUrl, sourceSongId, sourceAssetId, !useOriginalRecording && advancedMode && sepJobId,
    !useOriginalRecording && advancedMode && sepStems?.length, !useOriginalRecording && advancedMode && stemControls]);
  const heartmulaError = heartmulaErrorOf?.sourceKey === sourceKey ? heartmulaErrorOf.message : '';
  const setHeartmulaError = (message: string) => setHeartmulaErrorOf(message ? { sourceKey, message } : null);
  const sourceKeyRef = useRef(sourceKey);
  const sourceResetKeyRef = useRef(sourceKey);
  const skipSourceResetRef = useRef(false);
  sourceKeyRef.current = sourceKey;
  // Prepare's document: the score's structure, then the lyrics assigned to
  // its sections. It owns the score while it is edited (sheetAbc follows it);
  // a score that arrives from elsewhere (a transcription, an import, a
  // dataset sidecar) starts a new document. Cuts live in the document's hook.
  const prep = useYue2Prepare({ sourceKey, abc: sheetAbc, lyrics,
    hasRecording: sourceMode === 'audio' && !!sourceAudioUrl });
  const docAbc = prep.doc.abc;
  // A transcription result becomes the score only when it arrives: a retry that fails or is cancelled
  // leaves the current preparation alone. A different score replaces the document (recoverable below)
  // and needs approving again; the same one changes nothing.
  const acceptTranscript = (abc: string, sections: Yue2ScoreSection[]) => {
    if (normalizeAbc(abc) !== docAbc) setApprovedSheet(null);
    setSheetAbc(abc); setScoreSections(sections);
  };
  // The preparation a replacing score pushed aside, to bring back.
  const [replaced, setReplaced] = useState<{ doc: PrepareV2; cuts: PrepareCut[]; sourceKey: string } | null>(null);
  const lastDocAbc = useRef(docAbc);
  useEffect(() => {
    // A second syllable move can reach Prepare before the previous sheet
    // update commits. Never load that echo as a replacement transcription.
    const incoming = normalizeAbc(sheetAbc);
    if (incoming === docAbc || incoming === lastDocAbc.current) return;
    if (sheetAbc.trim() && docAbc) setReplaced({ doc: prep.doc, cuts: prep.cuts, sourceKey });
    prep.restoreDraft({}, { sourceKey, abc: sheetAbc, lyrics });
  }, [sheetAbc]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    // An edit, undo or redo of the document's score reaches the rest of the studio.
    if (lastDocAbc.current === docAbc) return;
    lastDocAbc.current = docAbc;
    if (normalizeAbc(sheetAbc) !== docAbc) changeSheetAbc(docAbc);
  }, [docAbc]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (sourceResetKeyRef.current === sourceKey) return;
    sourceResetKeyRef.current = sourceKey;
    if (skipSourceResetRef.current) { skipSourceResetRef.current = false; return; }
    sheetRequestRef.current += 1;
    setApprovedSheet(null); setSheetAbc(''); setScoreSections([]);
    setSheetAudioUrl(''); setSheetError(''); setSheetJob(null); setSheetActivity(null);
    setSheetScoreSource(null); setChordQuality(null);
    if (sheetJobRef.current && token) void yue2CoverApi.cancel(sheetJobRef.current).catch(() => {});
    sheetJobRef.current = ''; setSheetJobId('');
  }, [sourceKey, token]);

  useEffect(() => {
    if (!yue2Mode || !token) return;
    void useBackendStore.getState().fetchModels('yue2');
  }, [yue2Mode, token]);

  useEffect(() => {
    if (!yue2Mode || renderMode === 'base') { setCaptionTracks([]); return; }
    const album = yue2Albums.find(a => a.lsId === selectedYue2LyricsSetId) || yue2Albums[0];
    const adapter = renderMode === 'artist' ? album?.preset?.yue2_ar_adapter_path || album?.preset?.yue2_nar_adapter_path || '' : yue2Ar || yue2Nar;
    if (!adapter) { setCaptionTracks([]); return; }
    let live = true;
    void fetchYue2CaptionSource({ adapter }).then(result => { if (live) setCaptionTracks(result.tracks); });
    return () => { live = false; };
  }, [yue2Mode, renderMode, yue2Ar, yue2Nar, yue2Albums, selectedYue2LyricsSetId]);

  const sheetSnapshot = useQuery({
    ...snapshotOptions<Yue2CoverResult>('cover', `/yue2-cover/transcriptions/${encodeURIComponent(sheetJobId)}`),
    enabled: !!sheetJobId && !!token,
    refetchInterval: pollWhile<Yue2CoverResult>(data => !data || !!data.job && ['queued', 'running'].includes(data.job.status)),
  });
  useEffect(() => {
    if (!sheetJobId || sheetJobRef.current !== sheetJobId) return;
    const result = sheetSnapshot.data;
    if (!result) return;
    setSheetJob(result.job ?? null);
    if (result.job?.status === 'done') {
      acceptTranscript(result.abc || '', result.sections || []);
      setSheetJobId(''); sheetJobRef.current = '';
    } else if (result.job?.status === 'failed' || result.job?.status === 'cancelled') {
      setSheetError(result.job.error || `Transcription ${result.job.status}`);
      setSheetJobId(''); sheetJobRef.current = '';
    }
  }, [sheetJobId, sheetSnapshot.data]);

  useEffect(() => {
    if (!leadSheetMode || !token || !sheetAbc.trim()) return;
    let live = true;
    const timer = setTimeout(() => {
      // The sections only: the lyrics are paired with them by Prepare's own check.
      void yue2CoverApi.reviewSections(sheetAbc, '').then(review => {
        if (live) setScoreSections(review.sections);
      }).catch(() => {});
    }, 250);
    return () => { live = false; clearTimeout(timer); };
  }, [leadSheetMode, token, sheetAbc]);


  // ── Persist ──
  useEffect(() => { persist('sourceFileName', sourceFileName); }, [sourceFileName]);
  useEffect(() => { persist('sourceAudioUrl', sourceAudioUrl); }, [sourceAudioUrl]);
  useEffect(() => { persist('sourceAssetId', sourceAssetId); }, [sourceAssetId]);
  useEffect(() => { persist('coverDraftId', coverDraftId); }, [coverDraftId]);
  useEffect(() => { persist('coverDraftRevision', coverDraftRevision); }, [coverDraftRevision]);
  useEffect(() => { persist('leadSheetSource', leadSheetSource ?? null); }, [leadSheetSource]);
  useEffect(() => { persist('dettatoRepair', dettatoRepair); }, [dettatoRepair]);
  useEffect(() => { persist('sheetScoreSource', sheetScoreSource); }, [sheetScoreSource]);
  useEffect(() => { persist('chordQuality', chordQuality); }, [chordQuality]);
  useEffect(() => { persist('sourceSongId', sourceSongId); }, [sourceSongId]);
  useEffect(() => { persist('metadata', metadata); }, [metadata]);
  useEffect(() => { persist('analysis', analysis); }, [analysis]);
  useEffect(() => { persist('songArtist', songArtist); }, [songArtist]);
  useEffect(() => { persist('songTitle', songTitle); }, [songTitle]);
  useEffect(() => { persist('lyrics', lyrics); }, [lyrics]);
  useEffect(() => { persist('lyricsSource', lyricsSource); }, [lyricsSource]);
  useEffect(() => { persist('datasetAnalysis', datasetAnalysis); }, [datasetAnalysis]);
  useEffect(() => { persist('selectedArtistId', selectedArtistId); }, [selectedArtistId]);
  useEffect(() => { persist('selectedPreset', selectedPreset); }, [selectedPreset]);
  useEffect(() => { persist('artistCaption', artistCaption); }, [artistCaption]);
  useEffect(() => { persist('audioCoverStrength', audioCoverStrength); }, [audioCoverStrength]);
  useEffect(() => { persist('coverNoiseStrength', coverNoiseStrength); }, [coverNoiseStrength]);
  useEffect(() => { persist('coverNoiseMethod', coverNoiseMethod); }, [coverNoiseMethod]);
  useEffect(() => { persist('tempoScale', tempoScale); }, [tempoScale]);
  useEffect(() => { persist('pitchShift', pitchShift); }, [pitchShift]);
  useEffect(() => { persist('bpmCorrection', bpmCorrection); }, [bpmCorrection]);
  useEffect(() => { persist('bpmOverride', bpmOverride); }, [bpmOverride]);
  useEffect(() => { persist('keyOverride', keyOverride); }, [keyOverride]);
  useEffect(() => { persist('noFsq', noFsq); }, [noFsq]);
  useEffect(() => { persist('coverInstrumental', instrumental); }, [instrumental]);
  useEffect(() => { persist('sourceLatentUrl', sourceLatentUrl); }, [sourceLatentUrl]);
  useEffect(() => { persist('coverVocalLanguage', vocalLanguage); }, [vocalLanguage]);
  useEffect(() => { persist('coverTimbreOverride', timbreOverridePath); }, [timbreOverridePath]);
  useEffect(() => { persist('sepLevel', sepLevel); }, [sepLevel]);
  useEffect(() => { persist('sourceMode', sourceMode); }, [sourceMode]);
  useEffect(() => { persist('selectedYue2ArtistId', selectedYue2ArtistId); }, [selectedYue2ArtistId]);
  useEffect(() => { persist('selectedYue2LyricsSetId', selectedYue2LyricsSetId); }, [selectedYue2LyricsSetId]);
  useEffect(() => { persist('coveringBand', coveringBand); }, [coveringBand]);
  useEffect(() => { persist('buildMode', buildMode); }, [buildMode]);
  useEffect(() => { persist('buildSessionId', buildSessionId); }, [buildSessionId]);
  useEffect(() => { persist('buildLyricsDraft', buildLyricsDraft); }, [buildLyricsDraft]);
  useEffect(() => { persist('advancedMode', advancedMode); }, [advancedMode]);
  useEffect(() => { persist('pairMode', renderMode); }, [renderMode]);
  useEffect(() => { persist('yue2Ar', yue2Ar); }, [yue2Ar]);
  useEffect(() => { persist('yue2Nar', yue2Nar); }, [yue2Nar]);
  useEffect(() => { persist('coverVoices', coverVoices); }, [coverVoices]);
  useEffect(() => { persist('keepChords', keepChords); }, [keepChords]);
  useEffect(() => { persist('instrumentalMode', instrumentalMode); }, [instrumentalMode]);
  useEffect(() => { persist('coverTempoMode', coverTempoMode); }, [coverTempoMode]);
  useEffect(() => { persist('coverBpm', coverBpm); }, [coverBpm]);
  useEffect(() => { persist('coverKeyShift', coverKeyShift); }, [coverKeyShift]);
  useEffect(() => { persist('flashLanguage', flashLanguage); }, [flashLanguage]);
  useEffect(() => { persist('flashKeyShift', flashKeyShift); }, [flashKeyShift]);
  useEffect(() => { persist('flashVocalOctave', vocalOctave); }, [vocalOctave]);
  useEffect(() => { persist('coverCfgScale', coverCfgScale); }, [coverCfgScale]);
  useEffect(() => { persist('coverGuide', coverGuide); }, [coverGuide]);
  useEffect(() => { persist('coverLyricSchedule', coverLyricSchedule); }, [coverLyricSchedule]);
  useEffect(() => { persist('coverRenderer', coverRenderer); }, [coverRenderer]);
  useEffect(() => { persist('captionMode', captionMode); }, [captionMode]);
  useEffect(() => { persist('sheetAbc', sheetAbc); }, [sheetAbc]);
  useEffect(() => { persist('scoreSections', scoreSections); }, [scoreSections]);
  useEffect(() => { persist('scoreTempoScale', scoreTempoScale); }, [scoreTempoScale]);
  useEffect(() => { persist('sheetAudioUrl', sheetAudioUrl); }, [sheetAudioUrl]);
  useEffect(() => { persist('approvedSheet', approvedSheet); }, [approvedSheet]);
  // The editing fields, mirrored into this browser's revisioned server draft.
  // coverDraftId/Revision stay local: they point at the workflow's cover-draft.
  const hasCover = !!(sourceFileName || sourceAudioUrl || sourceLatentUrl || songTitle || songArtist || lyrics ||
    sheetAbc || docAbc || buildSessionId || artistCaption || mm3Cover.plank);
  const draft = useStudioDraftMirror('cover', token, { 'cover-studio-mm3Cover': mm3Cover, 'cover-studio-leadSheetSource': leadSheetSource, 'cover-studio-dettatoRepair': dettatoRepair, 'cover-studio-sheetScoreSource': sheetScoreSource, 'cover-studio-chordQuality': chordQuality, 'cover-studio-heartmulaTags': heartmulaTags, 'cover-studio-heartmulaSeed': heartmulaSeed, 'cover-studio-sa3Transform': sa3Transform, 'cover-studio-sa3Seed': sa3Seed, 'cover-studio-sa3Adapter': sa3Adapter, 'cover-studio-sourceFileName': sourceFileName, 'cover-studio-sourceAudioUrl': sourceAudioUrl, 'cover-studio-sourceAssetId': sourceAssetId, 'cover-studio-sourceSongId': sourceSongId, 'cover-studio-metadata': metadata, 'cover-studio-analysis': analysis, 'cover-studio-songArtist': songArtist, 'cover-studio-songTitle': songTitle, 'cover-studio-lyrics': lyrics, 'cover-studio-lyricsSource': lyricsSource, 'cover-studio-datasetAnalysis': datasetAnalysis, 'cover-studio-selectedArtistId': selectedArtistId, 'cover-studio-selectedPreset': selectedPreset, 'cover-studio-artistCaption': artistCaption, 'cover-studio-audioCoverStrength': audioCoverStrength, 'cover-studio-coverNoiseStrength': coverNoiseStrength, 'cover-studio-coverNoiseMethod': coverNoiseMethod, 'cover-studio-tempoScale': tempoScale, 'cover-studio-pitchShift': pitchShift, 'cover-studio-bpmCorrection': bpmCorrection, 'cover-studio-bpmOverride': bpmOverride, 'cover-studio-keyOverride': keyOverride, 'cover-studio-noFsq': noFsq, 'cover-studio-coverInstrumental': instrumental, 'cover-studio-sourceLatentUrl': sourceLatentUrl, 'cover-studio-coverVocalLanguage': leadSheetMode ? flashLanguage : vocalLanguage, 'cover-studio-coverTimbreOverride': timbreOverridePath, 'cover-studio-sepLevel': sepLevel,
    'cover-studio-sourceMode': sourceMode, 'cover-studio-advancedMode': advancedMode, 'cover-studio-pairMode': renderMode, 'cover-studio-yue2Ar': yue2Ar, 'cover-studio-yue2Nar': yue2Nar, 'cover-studio-coverVoices': coverVoices, 'cover-studio-keepChords': keepChords, 'cover-studio-instrumentalMode': instrumentalMode, 'cover-studio-coverTempoMode': coverTempoMode, 'cover-studio-coverBpm': coverBpm, 'cover-studio-coverKeyShift': coverKeyShift, 'cover-studio-flashKeyShift': flashKeyShift, 'cover-studio-flashVocalOctave': vocalOctave, 'cover-studio-coverCfgScale': coverCfgScale, 'cover-studio-coverGuide': coverGuide, 'cover-studio-coverLyricSchedule': coverLyricSchedule, 'cover-studio-coverRenderer': coverRenderer, 'cover-studio-captionMode': captionMode, 'cover-studio-sheetAbc': sheetAbc, 'cover-studio-scoreSections': scoreSections, ...prep.draftFields, 'cover-studio-scoreTempoScale': scoreTempoScale, 'cover-studio-sheetAudioUrl': sheetAudioUrl, 'cover-studio-approvedSheet': approvedSheet, 'cover-studio-selectedYue2ArtistId': selectedYue2ArtistId, 'cover-studio-selectedYue2LyricsSetId': selectedYue2LyricsSetId, 'cover-studio-coveringBand': coveringBand, 'cover-studio-buildMode': buildMode, 'cover-studio-buildSessionId': buildSessionId, 'cover-studio-buildLyricsDraft': buildLyricsDraft },
    { ...(backendId ? { backendId } : {}), ...(sourceAssetId ? { sourceAssetId } : {}), ...(sourceSongId ? { sourceSongId } : {}) }, hasCover);
  const resetCoverActivity = () => {
    coverOpenRef.current++;
    sourceLookupRef.current++;
    captionRequestRef.current++;
    presetRequestRef.current++;
    if (captionJobRef.current && token) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    handleCancelSheet(true);
    setBgCaptionPending(false);
    setHeartmulaErrorOf(null);
    setCompletedSource(null);
    setScoreHighlight(null); setActiveSectionOf(null); playScore(null);
    setScoreDetailsConfirm(false);
    setReplaced(null);
    scoreDraftRef.current = null;
  };
  // Loading a draft sets the same state the controls edit. Its uploaded source
  // gets a fresh cover-draft from the stored analysis (no re-analysis, no job
  // beyond opening the source); nothing is generated.
  const applyDraft = (body: { backendId?: string; fields: Record<string, unknown> }) => {
    const f = body.fields;
    resetCoverActivity();
    clearStems();
    setCoverDraftId(''); setCoverDraftRevision(0);
    const restoredSource = readLeadSheetSource(f['cover-studio-leadSheetSource']);
    setLeadSheetSource(restoredSource);
    setDettatoRepair(f['cover-studio-dettatoRepair'] !== false);
    setSheetScoreSource((f['cover-studio-sheetScoreSource'] as string) ?? null);
    setChordQuality((f['cover-studio-chordQuality'] as CoverLeadSheetResult['chordQuality']) ?? null);
    setSa3Transform(typeof f['cover-studio-sa3Transform'] === 'number' ? Math.max(0.1, Math.min(0.9, f['cover-studio-sa3Transform'])) : 0.3);
    setSa3Seed(typeof f['cover-studio-sa3Seed'] === 'number' ? f['cover-studio-sa3Seed'] : -1);
    setSa3Adapter(typeof f['cover-studio-sa3Adapter'] === 'string' ? f['cover-studio-sa3Adapter'] : '');
    const nextAdvanced = !useOriginalRecording && f['cover-studio-advancedMode'] === true;
    const nextSourceKey = JSON.stringify([
      f['cover-studio-sourceMode'] ?? 'audio', f['cover-studio-sourceAudioUrl'] ?? '',
      f['cover-studio-sourceSongId'] ?? '', f['cover-studio-sourceAssetId'] ?? '',
      nextAdvanced ? null : false, nextAdvanced ? undefined : false, nextAdvanced ? [] : false,
    ]);
    skipSourceResetRef.current = nextSourceKey !== sourceKeyRef.current;
    setSourceMode(Object.hasOwn(f, 'cover-studio-sourceMode') ? f['cover-studio-sourceMode'] as 'audio' | 'musicxml' : 'audio');
    setHeartmulaTags((f['cover-studio-heartmulaTags'] as HeartmulaCoverTags) ?? EMPTY_HEARTMULA_TAGS);
    setHeartmulaSeed((f['cover-studio-heartmulaSeed'] as number) ?? -1);
    setMm3Cover(restoreMm3Cover(f['cover-studio-mm3Cover']));
    setSourceFileName((f['cover-studio-sourceFileName'] as string) ?? '');
    setSourceAudioUrl((f['cover-studio-sourceAudioUrl'] as string) ?? '');
    setSourceAssetId((f['cover-studio-sourceAssetId'] as string) ?? '');
    setSourceSongId((f['cover-studio-sourceSongId'] as string) ?? '');
    setMetadata((f['cover-studio-metadata'] as AudioMetadata) ?? null);
    setAnalysis((f['cover-studio-analysis'] as AudioAnalysis) ?? null);
    setSongArtist((f['cover-studio-songArtist'] as string) ?? '');
    setSongTitle((f['cover-studio-songTitle'] as string) ?? '');
    const savedLyrics = (f['cover-studio-lyrics'] as string) ?? '';
    setLyrics(savedLyrics);
    setLyricsSource(f['cover-studio-lyricsSource'] === 'dataset-sidecar' ? 'dataset-sidecar' : null);
    setDatasetAnalysis(f['cover-studio-datasetAnalysis'] === true);
    setSelectedArtistId((f['cover-studio-selectedArtistId'] ?? null) as never);
    setSelectedPreset((f['cover-studio-selectedPreset'] ?? null) as never);
    setArtistCaption((f['cover-studio-artistCaption'] as string) ?? '');
    setAudioCoverStrength((f['cover-studio-audioCoverStrength'] ?? 0.5) as never);
    setCoverNoiseStrength((f['cover-studio-coverNoiseStrength'] ?? 0) as never);
    setCoverNoiseMethod((f['cover-studio-coverNoiseMethod'] ?? '') as never);
    setTempoScale((f['cover-studio-tempoScale'] ?? 1) as never);
    setPitchShift((f['cover-studio-pitchShift'] ?? 0) as never);
    setBpmCorrection((f['cover-studio-bpmCorrection'] as number) ?? 1);
    setBpmOverride((f['cover-studio-bpmOverride'] as number) ?? null);
    setKeyOverride((f['cover-studio-keyOverride'] as string) ?? null);
    setNoFsq((f['cover-studio-noFsq'] ?? false) as never);
    setInstrumental(f['cover-studio-coverInstrumental'] === true);
    setSourceLatentUrl((f['cover-studio-sourceLatentUrl'] as string) ?? '');
    const language = f['cover-studio-coverVocalLanguage'];
    if (leadSheetMode) setFlashLanguage(typeof language === 'string' ? language : '');
    else setVocalLanguage(typeof language === 'string' ? language : 'en');
    setTimbreOverridePath((f['cover-studio-coverTimbreOverride'] ?? '') as never);
    setSepLevel((f['cover-studio-sepLevel'] ?? 1) as never);
    setAdvancedMode(f['cover-studio-advancedMode'] === true);
    {
      const mode = f['cover-studio-pairMode'];
      modeChosen.current = true;
      setRenderMode(mode === 'pair' ? 'custom' : mode === 'artist' || mode === 'custom' ? mode : 'base');
    }
    setYue2Ar((f['cover-studio-yue2Ar'] ?? '') as never);
    setYue2Nar((f['cover-studio-yue2Nar'] ?? '') as never);
    setCoverVoices((f['cover-studio-coverVoices'] ?? 'both') as never);
    setKeepChords((f['cover-studio-keepChords'] ?? false) as never);
    setInstrumentalMode((f['cover-studio-instrumentalMode'] ?? 'overlap') as never);
    setCoverTempoMode((f['cover-studio-coverTempoMode'] ?? 'free') as never);
    setCoverBpm((f['cover-studio-coverBpm'] ?? 120) as never);
    setCoverKeyShift((f['cover-studio-coverKeyShift'] ?? 0) as never);
    setFlashKeyShift((f['cover-studio-flashKeyShift'] ?? (body.backendId === 'flash' ? f['cover-studio-coverKeyShift'] : 0) ?? 0) as never);
    const octave = f['cover-studio-flashVocalOctave'];
    setVocalOctave(typeof octave === 'number' && Number.isInteger(octave) && Math.abs(octave) <= 2 ? octave : 0);
    setCoverCfgScale((f['cover-studio-coverCfgScale'] ?? 1) as never);
    setCoverGuide({ ...COVER_GUIDE_DEFAULT, ...((f['cover-studio-coverGuide'] ?? {}) as object) });
    setCoverLyricSchedule((f['cover-studio-coverLyricSchedule'] ?? 'off') as never);
    setCoverRenderer(f['cover-studio-coverRenderer'] === 'flash' ? 'flash' : 'yue2');
    setCaptionMode((f['cover-studio-captionMode'] ?? 'custom') as never);
    const savedPrepare = f[PREPARE_DRAFT_KEY] as PrepareV2 | undefined;
    const savedAbc = (f['cover-studio-sheetAbc'] as string) ?? savedPrepare?.abc ?? '';
    setSheetAbc(savedAbc);
    setScoreSections((f['cover-studio-scoreSections'] as Yue2ScoreSection[]) ?? []);
    // The Prepare document and its cuts come back with the draft. A draft from
    // before version 2 has none and migrates from its saved score and lyrics;
    // a cut saved before merge, relabel and split has no removedMusic flag and
    // counts as removing music. The loaded document becomes the new source's owner.
    const restoring = { ...f, 'cover-studio-sheetAbc': savedAbc, 'cover-studio-lyrics': savedLyrics,
      ...(savedPrepare ? { [PREPARE_DRAFT_KEY]: { ...savedPrepare, sourceKey: nextSourceKey } } : {}) };
    prep.restoreDraft(restoring, { sourceKey: nextSourceKey, abc: savedAbc, lyrics: savedLyrics });
    setScoreTempoScale((f['cover-studio-scoreTempoScale'] as typeof scoreTempoScale) ?? { abc: '', factor: 1 });
    setSheetAudioUrl((f['cover-studio-sheetAudioUrl'] as string) ?? '');
    setApprovedSheet((f['cover-studio-approvedSheet'] as typeof approvedSheet) ?? null);
    setSelectedYue2ArtistId((f['cover-studio-selectedYue2ArtistId'] ?? null) as never);
    setSelectedYue2LyricsSetId((f['cover-studio-selectedYue2LyricsSetId'] ?? null) as never);
    setCoveringBand((f['cover-studio-coveringBand'] as string) ?? '');
    setBuildMode((f['cover-studio-buildMode'] ?? false) as never);
    setBuildSessionId((f['cover-studio-buildSessionId'] ?? '') as never);
    setBuildLyricsDraft((f['cover-studio-buildLyricsDraft'] ?? null) as never);
    const assetId = f['cover-studio-sourceAssetId'];
    if (typeof assetId === 'string' && assetId) {
      // This browser snapshot opens a fresh workflow draft, so its score needs approval again.
      setApprovedSheet(null);
      const meta = f['cover-studio-metadata'] as AudioMetadata | null, found = f['cover-studio-analysis'] as AudioAnalysis | null;
      void openUploadedAsset(assetId, sourceLookupRef.current, meta && found ? { metadata: meta, analysis: found } : undefined, restoredSource)
        // Transport failures already toast via the global handler.
        .catch(err => { if (!(err instanceof ApiError)) showToast(String((err as Error).message)); });
    }
  };

  const showToast = notify;

  const applyDatasetMetadata = (data: Yue2CoverDatasetMetadata, lyricEdit: number, instrumentalEdit: number): boolean => {
    if (!data.matched) return false;
    if (data.abc) { setSheetAbc(data.abc); setScoreSections(data.sections || []); setSheetScoreSource('dataset'); setChordQuality('provided'); }
    if (!data.metadataAvailable || data.bpm == null || !data.key) return false;
    if (lyricEditRef.current === lyricEdit) {
      setLyrics(data.lyrics || '');
      setLyricsSource(instrumentalEditRef.current === instrumentalEdit ? 'dataset-sidecar' : null);
    }
    if (instrumentalEditRef.current === instrumentalEdit) setInstrumental(data.isInstrumental === true);
    if (useDetectedDetails) {
      setAnalysis({ bpm: data.bpm, key: data.key, scale: data.key.split(' ')[1] });
      setDatasetAnalysis(true);
    }
    return true;
  };

  const lookupDatasetMetadata = async (input: { songId?: string; sourceAudioUrl?: string }) => {
    if (!token) return null;
    try { return await yue2CoverApi.sourceMetadata(input); }
    catch { return null; }
  };

  const prepareMm3Source = async (signal: AbortSignal): Promise<Mm3SourceFacts> => {
    const lookup = sourceLookupRef.current;
    const data = await yue2CoverApi.sourceMetadata(sourceSongId ? { songId: sourceSongId } : { sourceAudioUrl });
    signal.throwIfAborted();
    let facts = data.metadataAvailable && data.bpm && data.key
      ? { bpm: data.bpm, key: data.key, scale: data.key.split(' ')[1] } : analysis;
    if (!facts) {
      const found = await apiClient.post<{ bpm: number; key: string; scale?: string }>('/analyze', { audioUrl: sourceAudioUrl });
      signal.throwIfAborted();
      facts = { bpm: found.bpm, key: `${found.key} ${found.scale || 'major'}`, scale: found.scale };
    }
    if (lookup !== sourceLookupRef.current) throw new DOMException('Source changed', 'AbortError');
    // Library sends and older drafts need the same asset-backed render document as uploads.
    if (!coverDraftId || !coverDraftRevision) {
      let assetId = sourceAssetId;
      if (!assetId) {
        const audio = await apiClient.get<Blob>(sourceAudioUrl, { baseURL: '', responseType: 'blob', signal });
        const uploaded = await uploadMut.mutateAsync({ path: '/upload/audio', files: [{ field: 'audio', file: audio,
          name: sourceAudioUrl.split('/').pop() || 'cover-source.wav' }] });
        signal.throwIfAborted();
        if (lookup !== sourceLookupRef.current) throw new DOMException('Source changed', 'AbortError');
        assetId = uploaded.asset_id || '';
        setSourceAssetId(assetId);
      }
      if (!assetId) throw new Error(t('cover.mm3.assetMissing', 'Source upload did not return an asset. Retry.'));
      await openUploadedAsset(assetId, lookup, metadata ? { metadata, analysis: facts } : undefined);
      signal.throwIfAborted();
    }
    setAnalysis(facts);
    setDatasetAnalysis(!!data.metadataAvailable);
    setLyrics(data.lyrics || '');
    return { ...facts, lyrics: data.lyrics || '', mm3Caption: data.mm3Caption || '',
      instrumental: data.isInstrumental === true,
      origin: data.metadataAvailable ? 'dataset' : 'analysis' };
  };

  // A cover being reopened from the library: fetched, then waiting for its engine.
  const [reopening, setReopening] = useState<{ setup: Awaited<ReturnType<typeof studioDraftsApi.coverSetup>>;
    params: Record<string, any>; ready: boolean } | null>(null);

  // ── "Use as cover source" — load a library track as the cover source (#61) ──
  useEffect(() => {
    if (!coverSource || coverSourceConsumed(coverSource.timestamp)) return;
    noteCoverSourceConsumed(coverSource.timestamp);
    if (coverSource.reopen) {
      const song: any = coverSource.song;
      void studioDraftsApi.coverSetup(String(song.id))
        .then(setup => setReopening({ setup, params: song.generationParams || song.generation_params || {}, ready: false }))
        // Transport failures already toast via the global handler.
        .catch(() => {});
      return;
    }
    // Another track is another cover: it must not become the next Save of the saved one.
    if (draft.named && !draft.reset(() => {},
      t('cover.projects.resetPrompt', 'Start a new cover and discard the unsaved changes to this cover?'))) return;
    coverOpenRef.current++;
    setCompletedSource(null);
    setSourceMode('audio');
    const s = coverSource.song;
    captionRequestRef.current++;
    if (captionJobRef.current && token) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    if (coverWorkflowJobRef.current && token) void workflowApi.cancel(coverWorkflowJobRef.current).catch(() => {});
    const gpData: any = s.generationParams || s.generation_params || {};
    const audioUrl = s.audioUrl || s.audio_url || '';
    setSourceAssetId(''); setCoverDraftId(''); setCoverDraftRevision(0);
    setSourceSongId(String(s.id));
    const lookup = ++sourceLookupRef.current;
    const lyricEdit = lyricEditRef.current, instrumentalEdit = instrumentalEditRef.current;
    setLyricsSource(null); setDatasetAnalysis(false); setSheetScoreSource(null);
    clearStems();

    // Source audio — reuse the track's server URL directly (loadSourceAudio
    // resolves /audio/ paths server-side), so no re-upload is needed.
    setSourceAudioUrl(audioUrl);
    setSourceFileName(s.title || 'Library track');
    setMetadata({
      artist: s.artistName || '', title: s.title || '', album: '',
      duration: typeof s.duration === 'number' ? s.duration : null,
    });

    // Text + style descriptions
    setSongTitle(s.title || '');
    // Cleared when the song has none: the last cover's artist is not this one's.
    setSongArtist(s.artistName || '');
    setLyrics(s.lyrics || gpData.lyrics || '');
    setArtistCaption(mm3Mode ? '' : s.style || s.caption || gpData.caption || '');

    // Instrumental / vocal intent
    const lyr = (s.lyrics || gpData.lyrics || '').trim().toLowerCase();
    setInstrumental(gpData.instrumental === true || lyr === '' || lyr === '[instrumental]');

    // Reset transforms/overrides from any previous source
    // Detection off: the new source starts at the 120 / C major default, never the old song's values.
    setAnalysis(useDetectedDetails ? null : { bpm: 120, key: 'C major' });
    setBpmCorrection(1); setKeyOverride(null); setBpmOverride(null);
    setTempoScale(1.0); setPitchShift(0);

    // BPM/key — (A) use the track's stored metadata, else (B) analyze the source.
    const storedBpm = s.bpm ?? gpData.bpm;
    const storedKey = s.key_scale || gpData.keyScale;
    void (async () => {
      const dataset = await lookupDatasetMetadata({ songId: String(s.id) });
      if (sourceLookupRef.current !== lookup) return;
      if (leadSheetMode && !dataset?.abc) setPendingTranscription(lookup);
      if (applyDatasetMetadata(dataset || { matched: false }, lyricEdit, instrumentalEdit)) return;
      if (!useDetectedDetails) return;
      if (storedBpm && storedKey) {
        setAnalysis({ bpm: Number(storedBpm), key: String(storedKey), scale: String(storedKey).split(' ')[1] });
      } else if (audioUrl) {
        setIsAnalyzing(true);
        try {
          // Silent: a failed analysis just leaves the 120 / C major defaults.
          const d = await apiClient.post<{ bpm?: number; key?: string; scale?: string }>('/analyze', { audioUrl }, { silent: true });
          if (sourceLookupRef.current === lookup) setAnalysis({ bpm: d.bpm || 120, key: `${d.key || 'C'} ${d.scale || 'major'}`, scale: d.scale });
        } catch { /* leave defaults; user can override */ }
        // Unconditional: a guarded reset stuck the spinner forever when the
        // source switched to one that needed no analysis (stored bpm/key).
        finally { setIsAnalyzing(false); }
      }
    })();
    showToast(t('cover.loadedFromLibrary', 'Loaded source from library'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [coverSource?.timestamp]);

  // Reopen a cover (#531): give up the open one (asking first), select its
  // engine, then fill the form on the next render, when that engine is live.
  useEffect(() => {
    if (!reopening) return;
    const { setup, params, ready } = reopening;
    const backend = setup.body.backendId ?? 'ace';
    if (!ready) {
      if (!newCover()) { setReopening(null); return; }
      void (async () => {
        if (useBackendStore.getState().activeBackendId !== backend) await useBackendStore.getState().switchBackend(backend);
        if (useBackendStore.getState().activeBackendId === backend) { setReopening({ ...reopening, ready: true }); return; }
        setReopening(null);
        showToast(t('cover.projects.switchEngine', 'Select {{engine}} before opening this cover.', { engine: backend }));
      })();
      return;
    }
    setReopening(null);
    applyReopenedEngine(params, backend);
    applyDraft(setup.body);
    const arScale = Number(params.yue2Pick?.lmAdapterArScale);
    if (Number.isFinite(arScale)) setCoverArStrength(clampCoverAr(arScale));
    if (setup.sourceMissing) showToast(t('cover.reopen.sourceGone', 'The source recording is gone. The rest of the cover is open; load the recording again to render it.'));
    else if (setup.stemsDropped) showToast(t('cover.reopen.stemsDropped', 'This cover used a stem mix, which is not stored. The whole recording is loaded as the source.'));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reopening]);

  // ── Load artists on mount ──
  // Bulk snapshots avoid a per-artist and per-album request fan-out.
  const restoredPresetLoaded = useRef(false);
  useEffect(() => {
    if (restoredPresetLoaded.current || !setsQuery.data || !presetsQuery.data) return;
    restoredPresetLoaded.current = true;
    if (!leadSheetMode && !audioTransformMode && selectedArtistId && !selectedPreset) {
      const ids = new Set(setsQuery.data.filter(ls => ls.artist_id === selectedArtistId).map(ls => ls.id));
      const preset = presetsQuery.data.presets.find(p => ids.has(p.lyrics_set_id) && p.adapter_path);
      if (preset) setSelectedPreset(preset);
    }
  }, [leadSheetMode, audioTransformMode, setsQuery.data, presetsQuery.data, selectedArtistId]);

  useEffect(() => {
    if (!yue2Mode || renderMode !== 'artist' || selectedYue2ArtistId == null || !setsQuery.data || !presetsQuery.data) return;
    const presets = new Map(presetsQuery.data.presets.map(p => [p.lyrics_set_id, p]));
    const available = setsQuery.data.filter(ls => ls.artist_id === selectedYue2ArtistId)
      .map(ls => ({ lsId: ls.id, album: ls.album || String(ls.id), preset: presets.get(ls.id) ?? null }))
      .filter(a => a.preset?.yue2_ar_adapter_path && a.preset?.yue2_nar_adapter_path);
    setYue2Albums(available);
    setYue2AlbumsForArtistId(selectedYue2ArtistId);
    const chosen = available.find(a => a.lsId === selectedYue2LyricsSetId) || available[0];
    if (chosen && chosen.lsId !== selectedYue2LyricsSetId) setSelectedYue2LyricsSetId(chosen.lsId);
  }, [yue2Mode, renderMode, selectedYue2ArtistId, setsQuery.data, presetsQuery.data, selectedYue2LyricsSetId]);

  const changeLeadSheetSource = async (choice: CoverLeadSheetSource) => {
    if (sourceChangeRef.current || sheetPreparing || choice === selectedSource) return;
    if (!coverDraftId || !coverDraftRevision) { setLeadSheetSource(choice); return; }
    sourceChangeRef.current = true; setSourceChanging(true);
    const lookup = sourceLookupRef.current;
    const request = ++sheetRequestRef.current;
    setSheetError('');
    try {
      const { job } = await coverWorkflowApi.source(coverDraftId, coverDraftRevision, choice);
      const done = await waitForCoverJob(job.id, () => sourceLookupRef.current !== lookup || sheetRequestRef.current !== request);
      if (sourceLookupRef.current !== lookup || sheetRequestRef.current !== request) return;
      const result = done.result as CoverDraftResult;
      sourceHydratedRef.current = result.documentId;
      setCoverDraftRevision(result.revision); setLeadSheetSource(result.leadSheetSource ?? choice);
      setApprovedSheet(null); setSheetAudioUrl('');
      // An imported score (dataset or MusicXML) is the user's own notation: only the transcriber label moves.
      if (sheetScoreSource === 'dataset' || sheetScoreSource === 'musicxml') return;
      const score = leadSheetScoreUpdate(result);
      setSheetAbc(score.abc); setScoreSections([]);
      setSheetScoreSource(score.scoreSource); setChordQuality(score.chordQuality);
    } catch (err) { if (sourceLookupRef.current === lookup) setSheetError((err as Error).message); }
    finally { sourceChangeRef.current = false; setSourceChanging(false); }
  };

  const openUploadedAsset = async (assetId: string, lookup: number, cached?: {
    metadata: AudioMetadata; analysis: AudioAnalysis;
  }, choice?: CoverLeadSheetSource, existing?: { documentId: string; revision: number }): Promise<CoverDraftResult | null> => {
    if (!token || !assetId) return null;
    if (existing && !choice) {
      const { document } = await workflowApi.getDocument(existing.documentId);
      choice = readLeadSheetSource(document.data.leadSheetSource)
        ?? (await yue2CoverApi.readiness()).source;
      if (!choice) throw new Error('The lead-sheet source is still loading');
    }
    const { job } = existing && choice
      ? await coverWorkflowApi.source(existing.documentId, existing.revision, choice, assetId)
      : await coverWorkflowApi.open(assetId, cached, choice);
    if (sourceLookupRef.current !== lookup) {
      void workflowApi.cancel(job.id).catch(() => {});
      return null;
    }
    coverWorkflowJobRef.current = job.id;
    try {
      const done = await waitForCoverJob(job.id, () => sourceLookupRef.current !== lookup);
      if (sourceLookupRef.current !== lookup) return null;
      const result = done.result as CoverDraftResult;
      sourceHydratedRef.current = result.documentId;
      setCoverDraftId(result.documentId);
      setCoverDraftRevision(result.revision);
      setLeadSheetSource(result.leadSheetSource);
      return result;
    } finally {
      if (coverWorkflowJobRef.current === job.id) coverWorkflowJobRef.current = '';
    }
  };

  const handleFileSelected = async (file: File) => {
    if (!token) { showToast(t('cover.signInFirst')); return; }
    if (sourceChangeRef.current || sheetPreparing) return;
    coverOpenRef.current++;
    setCompletedSource(null);
    const existing = coverDraftId && coverDraftRevision
      ? { documentId: coverDraftId, revision: coverDraftRevision } : undefined;
    const choice = existing ? selectedSource : leadSheetSource;
    sourceChangeRef.current = true; setSourceChanging(true);
    setSourceMode('audio');
    const lookup = ++sourceLookupRef.current;
    if (coverWorkflowJobRef.current) void workflowApi.cancel(coverWorkflowJobRef.current).catch(() => {});
    captionRequestRef.current++;
    if (captionJobRef.current) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    setSourceAssetId(''); setCoverDraftId(''); setCoverDraftRevision(0);
    const lyricEdit = lyricEditRef.current, instrumentalEdit = instrumentalEditRef.current;
    // The last source's lyrics never carry over: the sidecar, cache or a search fills them.
    setLyrics(''); setLyricsSource(null); setDatasetAnalysis(false); setSheetScoreSource(null);
    setSourceAudioUrl(''); setSourceSongId(''); clearStems();
    setSourceFileName(file.name);
    setAnalysis(useDetectedDetails ? null : { bpm: 120, key: 'C major' });
    setBpmCorrection(1);
    setBpmOverride(null);
    setKeyOverride(null);

    // Check track cache
    const cached = getTrackCache()[file.name];
    if (cached) {
      showToast(t('cover.loadedFromCache'));
      if (cached.artist) setSongArtist(cached.artist);
      if (cached.title) setSongTitle(cached.title);
      if (cached.lyrics) setLyrics(cached.lyrics);
      setMetadata({ artist: cached.artist || '', title: cached.title || '', album: cached.album || '', duration: cached.duration });
      if (useDetectedDetails && Number.isFinite(cached.bpm) && cached.key) setAnalysis({ bpm: cached.bpm, key: cached.key, scale: cached.scale });
      // Still upload the file
      try {
        const d = await uploadMut.mutateAsync({ path: '/upload/audio', files: [{ field: 'audio', file }] });
        if (sourceLookupRef.current !== lookup) return;
        setSourceAudioUrl(d.audio_url || '');
        setSourceAssetId(d.asset_id || '');
        setIsAnalyzing(true);
        const opened = await openUploadedAsset(d.asset_id || '', lookup,
          Number.isFinite(cached.bpm) && cached.key ? {
          metadata: { artist: cached.artist || '', title: cached.title || '',
            album: cached.album || '', duration: cached.duration ?? null },
          analysis: { bpm: cached.bpm, key: cached.key, scale: cached.scale },
        } : undefined, choice, existing);
        if (useDetectedDetails && opened?.analysis) setAnalysis(opened.analysis);
        const dataset = await lookupDatasetMetadata({ sourceAudioUrl: d.audio_url });
        if (sourceLookupRef.current !== lookup) return;
        if (leadSheetMode && !dataset?.abc) setPendingTranscription(lookup);
        if (dataset) applyDatasetMetadata(dataset, lyricEdit, instrumentalEdit);
      } catch (err) {
        // Transport failures already toast via the global handler; surface only
        // domain errors (a failed cover-draft job throws a plain Error).
        if (!(err instanceof ApiError)) showToast(errorMessage(err));
      } finally { sourceChangeRef.current = false; setSourceChanging(false); if (sourceLookupRef.current === lookup) { setIsAnalyzing(false); } }
      return;
    }

    // Full pipeline
    let extractedArtist = '', extractedTitle = '', extractedAlbum = '';
    let extractedDuration: number | null = null;
    try {
      // Upload once; the Node workflow reads metadata and analyses that asset.
      const upData = await uploadMut.mutateAsync({ path: '/upload/audio', files: [{ field: 'audio', file }] });
      if (sourceLookupRef.current !== lookup) return;
      const audioUrl = upData.audio_url || '';
      setSourceAudioUrl(audioUrl);
      setSourceAssetId(upData.asset_id || '');
      setIsAnalyzing(true);

      const opened = await openUploadedAsset(upData.asset_id || '', lookup, undefined, choice, existing);
      if (sourceLookupRef.current !== lookup) return;
      if (opened?.metadata) {
        setMetadata(opened.metadata);
        extractedArtist = opened.metadata.artist;
        extractedTitle = opened.metadata.title;
        extractedAlbum = opened.metadata.album;
        extractedDuration = opened.metadata.duration;
        if (extractedArtist) setSongArtist(extractedArtist);
        if (extractedTitle) setSongTitle(extractedTitle);
      }

      const dataset = await lookupDatasetMetadata({ sourceAudioUrl: audioUrl });
      if (sourceLookupRef.current !== lookup) return;
      if (leadSheetMode && !dataset?.abc) setPendingTranscription(lookup);
      if (dataset && applyDatasetMetadata(dataset, lyricEdit, instrumentalEdit)) return;

      // 3. Essentia analysis
      let bpm = 120, key = 'C major', scale: string | undefined;
      let analysed = false;
      if (opened?.analysis) {
        const d = opened.analysis;
        bpm = d.bpm; key = d.key; scale = d.scale;
        analysed = true;
        if (useDetectedDetails && sourceLookupRef.current === lookup) setAnalysis({ bpm, key, scale });
      }
      // 4. Cache. Only a real analysis goes in: with Essentia unavailable the
      // 120 / C major fallback was cached and came back labelled "detected" on
      // every later load of the same file (#131).
      saveTrackCacheEntry(file.name, {
        artist: extractedArtist, title: extractedTitle, album: extractedAlbum, duration: extractedDuration,
        ...(analysed ? { bpm, key, scale } : {}),
      });
    } catch (err) {
      // Transport failures already toast via the global handler; surface only
      // domain errors (a failed cover-draft job throws a plain Error).
      if (!(err instanceof ApiError)) showToast(`Error: ${errorMessage(err)}`);
    } finally { sourceChangeRef.current = false; setSourceChanging(false); if (sourceLookupRef.current === lookup) { setIsAnalyzing(false); } }
  };

  // ── Lyrics search ──
  const searchLyricsMut = useMutation({
    mutationFn: ({ artist, title }: { artist: string; title: string }) => lireekApi.searchSongLyrics(artist, title),
    onSuccess: (result, vars) => {
      setLyrics(result.lyrics);
      setLyricsSource(null);
      if (result.title) setSongTitle(result.title);
      showToast(t('cover.lyricsFound'));
      if (sourceFileName) saveTrackCacheEntry(sourceFileName, { lyrics: result.lyrics, artist: vars.artist, title: result.title || vars.title });
    },
    onError: (err: any) => {
      // Transport failures already toast via the global handler; surface only
      // domain errors (no lyrics found, etc.).
      if (!(err instanceof ApiError)) showToast(err.message || t('cover.noLyricsFound'));
    },
  });
  const isSearchingLyrics = searchLyricsMut.isPending;
  const handleSearchLyrics = () => {
    if (!songArtist.trim() || !songTitle.trim()) { showToast(t('cover.enterArtistTitle')); return; }
    lyricEditRef.current++;
    searchLyricsMut.mutate({ artist: songArtist.trim(), title: songTitle.trim() });
  };

  // ── Apply preset to global UI (adapter bar + mastering reference) ──
  const applyPresetToGlobal = (preset: AlbumPreset | null) => {
    // Only sync the adapter path — never override user's manual scale/group-scale settings
    if (preset?.adapter_path) {
      gp.setAdapter(preset.adapter_path);
    }
    if (preset?.reference_track_path) {
      gp.setMasteringReference(preset.reference_track_path);
    }
  };

  const resolveCaptionOnNode = async (artistId: number, force: boolean): Promise<string | null> => {
    if (!token || !coverDraftId || !coverDraftRevision) return null;
    const request = ++captionRequestRef.current;
    const key = sourceKey;
    const { provider, model } = loadSelections().coverCaption;
    const { job } = await coverWorkflowApi.caption(coverDraftId, coverDraftRevision,
      artistId, provider, model || '', force);
    captionJobRef.current = job.id;
    try {
      const done = await waitForCoverJob(job.id, () =>
        captionRequestRef.current !== request || sourceKeyRef.current !== key);
      if (captionRequestRef.current !== request || sourceKeyRef.current !== key) return null;
      const result = done.result as CoverDraftResult;
      setCoverDraftRevision(result.revision);
      return result.caption || '';
    } finally {
      if (captionJobRef.current === job.id) captionJobRef.current = '';
    }
  };

  // ── Artist preset loading ──
  const presetRequestRef = useRef(0);
  useEffect(() => () => { presetRequestRef.current++; }, []);
  const loadArtistPresets = async (artist: Artist) => {
    const request = ++presetRequestRef.current;
    const source = sourceKeyRef.current;
    const current = () => request === presetRequestRef.current && sourceKeyRef.current === source;
    try {
      const [{ lyrics_sets: allSets }, { presets }] = await Promise.all([lireekApi.listLyricsSets(), lireekApi.listAllPresets()]);
      const lyrics_sets = allSets.filter(ls => ls.artist_id === artist.id);
      const bySet = new Map(presets.map(p => [p.lyrics_set_id, p]));
      const results = lyrics_sets.map(ls => ({ lsId: ls.id, album: ls.album || String(ls.id), preset: bySet.get(ls.id) ?? null }));
      if (!current()) return;
      // Find caption — waterfall: generations → profiles → LLM
      if (token && sourceAssetId && coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        setBgCaptionPending(true);
        const pending = resolveCaptionOnNode(artist.id, false);
        const request = captionRequestRef.current;
        void pending
          .then(caption => { if (caption !== null) setArtistCaption(caption); })
          .catch(err => console.warn('[CoverStudio] Caption generation failed:', err))
          .finally(() => { if (captionRequestRef.current === request) setBgCaptionPending(false); });
      } else {
      let caption = '';
      // Step 1: Try generation captions
      for (const ls of lyrics_sets) {
        try {
          const { generations } = await lireekApi.listGenerations(undefined, ls.id);
          const wc = generations.find(g => g.caption?.trim());
          if (wc?.caption) { caption = wc.caption; break; }
        } catch {}
      }
      // Step 2: Try profile style_caption
      if (!caption) {
        for (const ls of lyrics_sets) {
          try {
            const profiles = await lireekApi.listProfiles(ls.id);
            for (const p of profiles.profiles) {
              const full = await lireekApi.getProfile(p.id);
              if (full.profile_data?.style_caption) {
                caption = full.profile_data.style_caption;
                break;
              }
            }
            if (caption) break;
          } catch {}
        }
      }
      if (!current()) return;
      setArtistCaption(caption);
      // Step 3: On-demand LLM generation (async, non-blocking)
      if (!caption) {
        const sel = loadSelections();
        const { provider, model } = sel.coverCaption;
        if (provider) {
          setBgCaptionPending(true);
          lireekApi.generateCaption(artist.id, { provider, model: model || undefined })
            .then(res => { if (current() && res.caption) setArtistCaption(res.caption); })
            .catch(err => console.warn('[CoverStudio] Caption generation failed:', err))
            .finally(() => setBgCaptionPending(false));
        }
      }
      }
      if (!current()) return;
      // Pick adapter preset — use first album with adapter (don't override cover settings)
      const withAdapter = results.find(p => p.preset?.adapter_path);
      if (withAdapter?.preset) {
        setSelectedPreset(withAdapter.preset);
        applyPresetToGlobal(withAdapter.preset);
      } else { setSelectedPreset(results[0]?.preset || null); }
    } catch { if (current()) { setSelectedPreset(null); setArtistCaption(''); } }
  };

  const handleSelectArtist = async (artist: Artist) => {
    captionRequestRef.current++;
    if (captionJobRef.current && token) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    setSelectedArtistId(artist.id);
    await loadArtistPresets(artist);
  };

  // ── Cover caption LLM handlers ──
  const handleCoverProviderChange = (provider: string) => {
    setCoverCaptionProvider(provider);
    const sel = loadSelections();
    sel.coverCaption = { ...sel.coverCaption, provider };
    saveSelections(sel);
  };
  const handleCoverModelChange = (model: string) => {
    setCoverCaptionModel(model);
    const sel = loadSelections();
    sel.coverCaption = { ...sel.coverCaption, model };
    saveSelections(sel);
  };
  const captionMut = useMutation({
    mutationFn: async ({ artistId, provider, model }: { artistId: number; provider: string; model: string }) => {
      if (token && sourceAssetId && coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        return (await resolveCaptionOnNode(artistId, true)) || '';
      }
      const res = await lireekApi.generateCaption(artistId, { provider, model: model || undefined, force: true });
      return res.caption;
    },
    onSuccess: caption => { if (caption) setArtistCaption(caption); },
    onError: (err: any) => {
      // Transport failures already toast via the global handler; surface only
      // domain errors (a failed caption job throws a plain Error).
      if (!(err instanceof ApiError)) showToast(`Caption generation failed: ${err.message}`);
    },
  });
  const isGeneratingCaption = bgCaptionPending || captionMut.isPending;
  const handleRegenerateCaption = () => {
    if (!selectedArtistId) return;
    const sel = loadSelections();
    const { provider, model } = sel.coverCaption;
    if (!provider) { showToast('Select a Caption LLM provider first'); return; }
    captionMut.mutate({ artistId: selectedArtistId, provider, model });
  };

  const prepareYue2Source = async (wait = (id: string) => waitForCoverJob(id, () => false)): Promise<{ sourceAudioUrl?: string; songId?: string; audioUrl: string; assetId?: string }> => {
    if (!useOriginalRecording && advancedMode && sepStems?.length && sepJobId) {
      const { job } = await coverWorkflowApi.stems(sepJobId, stemControls.map(c => ({ index: c.index, volume: c.volume, muted: c.muted })));
      const mixed = (await wait(job.id)).result as { assetId: string; audioUrl: string };
      return { sourceAudioUrl: mixed.audioUrl, audioUrl: mixed.audioUrl, assetId: mixed.assetId };
    }
    if (sourceSongId) return { songId: sourceSongId, audioUrl: sourceAudioUrl };
    return { sourceAudioUrl, audioUrl: sourceAudioUrl };
  };

  const handleTranscribe = async () => {
    if (!token || !sourceAudioUrl || sourceChangeRef.current) return;
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) {
      setSheetError('Source is still being prepared'); return;
    }
    const key = sourceKey;
    const request = ++sheetRequestRef.current;
    let workflowId = '';
    const stale = () => sourceKeyRef.current !== key || sheetRequestRef.current !== request;
    const wait = (id: string) => {
      // Submission may finish after another cover has already started a job.
      if (stale()) {
        void workflowApi.cancel(id).catch(() => {});
        throw new Error('Cover operation cancelled');
      }
      workflowId = id;
      coverWorkflowJobRef.current = id;
      return waitForCoverJob(id, stale);
    };
    setSheetError(''); setSheetActivity('transcribe'); setPendingTranscription(null);
    try {
      if (coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        const { job } = await coverWorkflowApi.transcribe(coverDraftId, coverDraftRevision, !!sheetAbc, dettatoRepair);
        const done = await wait(job.id);
        if (stale()) return;
        const result = done.result as CoverDraftResult;
        setCoverDraftRevision(result.revision);
        const score = leadSheetScoreUpdate(result);
        setApprovedSheet(score.approved);
        acceptTranscript(score.abc, []);
        setSheetScoreSource(score.scoreSource); setChordQuality(score.chordQuality);
        setSheetAudioUrl(sourceAudioUrl);
        return;
      }
      const source = await prepareYue2Source(wait);
      if (stale()) return;
      // Library and stem-mix sources need an asset before the same stored-source workflow can run.
      let assetId = source.assetId;
      if (!assetId) {
        const audio = await apiClient.get<Blob>(source.audioUrl, { baseURL: '', responseType: 'blob' });
        if (stale()) return;
        const uploaded = await uploadMut.mutateAsync({ path: '/upload/audio', files: [{ field: 'audio', file: audio,
          name: source.audioUrl.split('/').pop() || 'cover-source.wav' }] });
        assetId = uploaded.asset_id;
      }
      if (stale()) return;
      if (!assetId) throw new Error('Source upload did not return an asset');
      const opened = await coverWorkflowApi.open(assetId, undefined, selectedSource);
      const initial = await wait(opened.job.id);
      if (stale()) return;
      const draft = initial.result as CoverDraftResult;
      sourceHydratedRef.current = draft.documentId;
      setCoverDraftId(draft.documentId); setCoverDraftRevision(draft.revision);
      setLeadSheetSource(draft.leadSheetSource);
      const { job } = await coverWorkflowApi.transcribe(draft.documentId, draft.revision, !!sheetAbc, dettatoRepair);
      const done = await wait(job.id);
      if (stale()) return;
      const result = done.result as CoverDraftResult;
      setCoverDraftRevision(result.revision);
      const score = leadSheetScoreUpdate(result);
      setApprovedSheet(score.approved); acceptTranscript(score.abc, []);
      setSheetScoreSource(score.scoreSource); setChordQuality(score.chordQuality);
      setLeadSheetSource(draft.leadSheetSource);
      setSheetAudioUrl(source.audioUrl);
    } catch (err: any) { if (sourceKeyRef.current === key && sheetRequestRef.current === request) setSheetError(err.message); }
    finally {
      if (workflowId && coverWorkflowJobRef.current === workflowId) coverWorkflowJobRef.current = '';
      if (sheetRequestRef.current === request) setSheetActivity(null);
    }
  };

  // Only an upload or a Library send requests transcription. Restoring a
  // draft or changing the engine or mixer can also change the source key.
  useEffect(() => {
    if (pendingTranscription !== sourceLookupRef.current) return;
    if (!leadSheetMode || !token || sourceMode !== 'audio' || !sourceAudioUrl || isUploading || isAnalyzing || sourceChanging) return;
    if (sheetAbc.trim() || sheetPreparing || sheetJobId || !readiness?.ready) return;
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) return;
    void handleTranscribe();
  }); // Every render: it acts once per source, when that source is ready.

  const handleCancelSheet = (silent = false) => {
    // Invalidate even a same-source response before starting any network cancellation.
    sheetRequestRef.current++;
    setPendingTranscription(null);
    const workflowId = coverWorkflowJobRef.current;
    coverWorkflowJobRef.current = '';
    const id = sheetJobRef.current;
    sheetJobRef.current = '';
    setSheetJobId(''); setSheetActivity(null); setSheetJob(null);
    setSheetError(silent ? '' : 'Transcription cancelled');
    if (workflowId && token) void workflowApi.cancel(workflowId).catch(() => {});
    if (id && token) void yue2CoverApi.cancel(id).catch(() => {});
  };

  const handleApproveSheet = async () => {
    if (!token || !sheetAbc.trim() || (sourceMode === 'audio' && !sourceAudioUrl)) return;
    if (sourceMode === 'musicxml') {
      setSheetError('');
      setApprovedSheet({ abc: sheetAbc.trim(), sourceId: '', sourceLabel: '', audioUrl: '', key: sourceKey });
      return;
    }
    if (sourceAssetId && (!coverDraftId || !coverDraftRevision)) {
      setSheetError('Source is still being prepared'); return;
    }
    const key = sourceKey;
    const request = ++sheetRequestRef.current;
    setSheetError(''); setSheetActivity('approve');
    try {
      // Advanced mode's draft is the stem mix's, made when the score was transcribed (sheetAudioUrl is that mix).
      if (coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording || sheetAudioUrl)) {
        const result = await coverWorkflowApi.approveScore(coverDraftId, coverDraftRevision, sheetAbc);
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        setCoverDraftRevision(result.document.revision);
        setApprovedSheet({ abc: result.abc || sheetAbc.trim(), sourceId: result.sourceId,
          sourceLabel: result.sourceLabel, audioUrl: sourceAudioUrl, key });
        setSheetAudioUrl(sourceAudioUrl);
        return;
      }
      const source = sheetAudioUrl
        ? { audioUrl: sheetAudioUrl, ...(sheetAudioUrl === sourceAudioUrl && sourceSongId ? { songId: sourceSongId } : { sourceAudioUrl: sheetAudioUrl }) }
        : await prepareYue2Source();
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      if (source.assetId) {
        // A stem mix made now: open its draft and approve on it, so the render reads an approved draft.
        const { job } = await coverWorkflowApi.open(source.assetId, undefined, selectedSource);
        const draft = (await waitForCoverJob(job.id, () => sourceKeyRef.current !== key || sheetRequestRef.current !== request)).result as CoverDraftResult;
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        sourceHydratedRef.current = draft.documentId;
        setCoverDraftId(draft.documentId); setLeadSheetSource(draft.leadSheetSource);
        const approved = await coverWorkflowApi.approveScore(draft.documentId, draft.revision, sheetAbc);
        if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
        setCoverDraftRevision(approved.document.revision);
        setApprovedSheet({ abc: approved.abc || sheetAbc.trim(), sourceId: approved.sourceId,
          sourceLabel: approved.sourceLabel, audioUrl: source.audioUrl, key });
        setSheetAudioUrl(source.audioUrl);
        return;
      }
      const result = await yue2CoverApi.start({ ...source, sourceLabel: sourceFileName.slice(0, 120), abc: sheetAbc });
      if (sourceKeyRef.current !== key || sheetRequestRef.current !== request) return;
      setApprovedSheet({ abc: result.abc || sheetAbc.trim(), sourceId: result.sourceId,
        sourceLabel: result.sourceLabel, audioUrl: source.audioUrl, key });
      setScoreSections(result.sections || []);
      setSheetAudioUrl(source.audioUrl);
    } catch (err: any) { if (sourceKeyRef.current === key && sheetRequestRef.current === request) setSheetError(err.message); }
    finally { if (sheetRequestRef.current === request) setSheetActivity(null); }
  };

  // The score change, as the Prepare document's edits make it: the rest of the
  // studio follows (the score needs approving again, its sections are re-read).
  const changeSheetAbc = (value: string) => {
    setSheetAbc(value);
    // Keep approval across syllable moves, undo and redo. The workflow draft
    // gets the final w: lines once, at submission.
    if (withoutAlignment(sheetAbc) === withoutAlignment(value)) return;
    sheetRequestRef.current += 1; setSheetActivity(null);
    setScoreSections([]); setSheetScoreSource(null); setApprovedSheet(null);
  };

  // 2/4 to 4/4: the server rewrites the score for a preview. Applying it is one
  // more edit of the Prepare document (undoable there), so the structure has
  // to be confirmed again.
  const [remeter, setRemeter] = useState<{ from: string; pickup: boolean; abc?: string; twoFourBars?: number; error?: string } | null>(null);
  const remeterOpen = remeter?.from === sheetAbc ? remeter : null;
  // No silent filter here: remeterScore is silent, so this popover's error line
  // is the sole notifier and must show every failure.
  const remeterMut = useMutation({
    mutationFn: ({ from, pickup }: { from: string; pickup: boolean }) => yue2CoverApi.remeterScore(from, pickup),
    onSuccess: (data, vars) => setRemeter(current =>
      current?.from === vars.from && current.pickup === vars.pickup ? { ...current, ...data } : current),
    onError: (err, vars) => setRemeter(current =>
      current?.from === vars.from && current.pickup === vars.pickup
        ? { ...current, error: errorMessage(err) } : current),
  });
  const previewRemeter = (pickup: boolean) => {
    if (!token) return;
    setRemeter({ from: sheetAbc, pickup });
    remeterMut.mutate({ from: sheetAbc, pickup });
  };
  const applyRemeter = () => {
    if (remeterOpen?.abc && prep.applyStructuralOp({ kind: 'replace', abc: remeterOpen.abc })) setRemeter(null);
  };
  // Bar lines a beat or more off the song's downbeats: the same preview, then one edit.
  const [barShift, setBarShift] = useState<{ from: string; beats: number; abc?: string; error?: string } | null>(null);
  const barShiftOpen = barShift?.from === sheetAbc ? barShift : null;
  const previewBarShift = async (beats: number) => {
    if (!token) return;
    const from = sheetAbc;
    const settle = (result: object) => setBarShift(current =>
      current?.from === from && current.beats === beats ? { ...current, ...result } : current);
    setBarShift({ from, beats });
    try { settle(await yue2CoverApi.shiftBars(from, beats)); }
    catch (err) { settle({ error: (err as Error).message }); }
  };
  const applyBarShift = () => {
    if (barShiftOpen?.abc && prep.applyStructuralOp({ kind: 'replace', abc: barShiftOpen.abc })) setBarShift(null);
  };

  // The original source, never a recombined mix: its vocal stem is what the
  // aligner reads, and its path is what finds the dataset song.
  const sectionSource = () => sourceSongId ? { songId: sourceSongId } : { sourceAudioUrl };
  /** Lyric assignment proposals for the current document; the recording only when asked for. */
  const suggestAssignments = (useRecording: boolean) => token
    ? yue2CoverApi.suggestAssignments({ ...(useRecording ? sectionSource() : {}), prepare: prep.doc, useRecording })
    : Promise.reject(new Error('Sign in first.'));

  // The score's tempo and key, offered for a dataset song whose .txt differs.
  const scoreBpm = Math.round(Number(sheetAbc.match(/^Q:[^=\r\n]*=\s*(\d+(?:\.\d+)?)/m)?.[1]) || 0);
  const scoreTempoFactor = scoreTempoScale.abc === sheetAbc ? scoreTempoScale.factor : 1;
  const scaledScoreBpm = Math.round(scoreBpm * scoreTempoFactor);
  const scaleScoreTempo = (by: number) => setScoreTempoScale({ abc: sheetAbc, factor: scoreTempoFactor * by });
  const scoreKey = coverScoreKeyLabel(sheetAbc).replace(/(major|minor|dorian|phrygian|lydian|mixolydian|locrian)$/, m => m[0].toUpperCase() + m.slice(1));
  const scoreDetailsDiffer = leadSheetMode && datasetAnalysis && !!analysis && scoreBpm > 0 && !!scoreKey &&
    (Math.round(analysis.bpm) !== scoreBpm || analysis.key.toLowerCase() !== scoreKey.toLowerCase());
  // Both legs are silent — the sheet's "Save to dataset:" line is the sole
  // notifier, so onError shows every failure. The source key travels as a
  // variable: if the source changed while the save was in flight, the write
  // still succeeded but its bpm/key belong to the old source, so only the
  // toast applies — not the analysis state.
  const scoreDetailsMut = useMutation({
    mutationFn: async (key: string) => {
      let bpm = scaledScoreBpm, musicalKey = scoreKey;
      if (sourceAssetId && coverDraftId && coverDraftRevision && (!advancedMode || useOriginalRecording)) {
        const saved = await coverWorkflowApi.saveScoreDetails(coverDraftId,
          coverDraftRevision, sheetAbc, scoreTempoFactor);
        bpm = saved.bpm; musicalKey = saved.key;
      } else {
        await yue2CoverApi.saveDatasetDetails({ ...sectionSource(), bpm, key: musicalKey });
      }
      return { bpm, key: musicalKey, stale: sourceKeyRef.current !== key };
    },
    onSuccess: ({ bpm, key, stale }) => {
      if (!stale) {
        setAnalysis({ bpm, key, scale: key.split(' ')[1] });
        setBpmOverride(null); setKeyOverride(null);
      }
      showToast('Tempo and key saved to the dataset');
    },
    onError: (err: any) => setSheetError(`Save to dataset: ${err.message}`),
  });
  const scoreDetailsSaving = scoreDetailsMut.isPending;
  const saveScoreDetails = () => {
    if (!token || !scoreDetailsDiffer) return;
    scoreDetailsMut.mutate(sourceKey);
  };

  // ── Generation ──
  // A lead-sheet render sends the Prepare document's confirmed pair: the score and the
  // lyrics tagged in its order. Instrumental mode comes from the document too
  // (every section marked Instrumental); the server refuses a mismatch.
  const preparedResult = leadSheetMode ? exportPrepare(prep.doc) : null;
  const confirmedPair = preparedResult && !('error' in preparedResult) ? preparedResult : null;
  const prepareBlock = preparedResult && 'error' in preparedResult ? preparedResult.error : '';
  const renderInstrumental = leadSheetMode ? !!confirmedPair?.instrumental : instrumental;
  const renderLyrics = leadSheetMode ? confirmedPair?.lyrics ?? '' : lyrics;
  // The dataset sidecar's lyrics are marked as such only while the pair still sends them as they are.
  const renderLyricsSource = !leadSheetMode || (confirmedPair && confirmedPair.lyrics === normalizeAbc(lyrics)) ? lyricsSource : null;
  const resolvedCaption = artistCaption.trim();
  const selectCaptionSource = (mode: string) => {
    setCaptionMode(mode);
    if (mode !== 'custom') {
      const selection = mode === 'auto' ? { mode: 'auto' as const }
        : { mode: 'track' as const, selectedName: mode.slice(6) };
      setArtistCaption(resolveYue2Caption(artistCaption, analysis?.bpm, captionTracks, selection).caption);
    }
  };
  const selectYue2Album = (lyricsSetId: number) => {
    const album = availableYue2Albums.find(a => a.lsId === lyricsSetId);
    if (!album?.preset) return;
    setSelectedYue2LyricsSetId(lyricsSetId);

  };
  const availableYue2Albums = yue2AlbumsForArtistId === selectedYue2ArtistId ? yue2Albums : [];
  const selectedYue2Album = availableYue2Albums.find(a => a.lsId === selectedYue2LyricsSetId) || availableYue2Albums[0];
  const renderSelection = resolveYue2Render(renderMode,
    { ar: yue2Ar, nar: yue2Nar, artist: coveringBand },
    { ar: selectedYue2Album?.preset?.yue2_ar_adapter_path, nar: selectedYue2Album?.preset?.yue2_nar_adapter_path,
      artist: yue2Artists.find(a => a.id === selectedYue2ArtistId)?.name });
  const activeYue2Ar = renderSelection.lmAdapterAr;
  const activeYue2Nar = renderSelection.lmAdapterNar;
  const targetYue2Artist = renderSelection.artist;
  const adapterOptions = (kind: 'ar' | 'nar') => [
    { value: '', label: `Base ${kind.toUpperCase()}` },
    ...(yue2Models?.lmAdapters || []).filter(path =>
      (yue2Models?.lmAdapterMeta?.[path] as { kind?: string } | undefined)?.kind === kind,
    ).map(path => ({ value: path, label: yue2Models?.lmAdapterMeta?.[path]?.label || path.split(/[\\/]/).pop() || path })),
    ...((kind === 'ar' ? yue2Ar : yue2Nar) && !(yue2Models?.lmAdapters || []).includes(kind === 'ar' ? yue2Ar : yue2Nar)
      ? [{ value: kind === 'ar' ? yue2Ar : yue2Nar, label: (kind === 'ar' ? yue2Ar : yue2Nar).split(/[\\/]/).pop() || 'Album adapter' }]
      : []),
  ];

  /** The draft a render or Build reads: the source's own, or for an imported MusicXML score a score-only
   *  draft made now (the score is its whole source, and it comes approved). */
  const scoreDraftRef = useRef<{ abc: string; documentId: string; revision: number } | null>(null);
  const scoreOnly = yue2Mode && sourceMode === 'musicxml';
  const approvedStructure = approvedSheet?.key === sourceKey && confirmedPair
    && withoutAlignment(approvedSheet.abc) === withoutAlignment(confirmedPair.abc);
  const renderAbc = approvedStructure ? confirmedPair.abc : approvedSheet?.abc ?? '';

  // Audio workflows read approvedAbc from the server draft. Bind that draft
  // to the captured score before either Generate or Build uses its revision.
  const approveRenderScore = async (documentId: string, revision: number) => {
    const lookup = sourceLookupRef.current;
    const key = sourceKeyRef.current;
    const result = await coverWorkflowApi.approveScore(documentId, revision, renderAbc);
    if (lookup !== sourceLookupRef.current || key !== sourceKeyRef.current) throw new Error('Source changed');
    setCoverDraftRevision(result.document.revision);
    setApprovedSheet(current => current && current === approvedSheet ? { ...current, abc: result.abc || renderAbc } : current);
    return { documentId, revision: result.document.revision };
  };
  /** A library send, or a restored source whose draft is gone, has no asset or draft: upload it and open one
   *  now. For YuE2 the approved score is approved on the new draft too. */
  const registerSourceDraft = async (): Promise<{ documentId: string; revision: number }> => {
    const lookup = sourceLookupRef.current;
    let assetId = sourceAssetId;
    if (!assetId) {
      const audio = await apiClient.get<Blob>(sourceAudioUrl, { baseURL: '', responseType: 'blob' });
      const uploaded = await uploadMut.mutateAsync({ path: '/upload/audio', files: [{ field: 'audio', file: audio,
        name: sourceAudioUrl.split('/').pop() || 'cover-source.wav' }] });
      if (lookup !== sourceLookupRef.current) throw new Error('Source changed');
      assetId = uploaded.asset_id || '';
      setSourceAssetId(assetId);
    }
    if (!assetId) throw new Error('Source upload did not return an asset. Retry.');
    const opened = await openUploadedAsset(assetId, lookup);
    if (!opened) throw new Error('Source changed');
    if (!leadSheetMode || !approvedSheet) return { documentId: opened.documentId, revision: opened.revision };
    return approveRenderScore(opened.documentId, opened.revision);
  };
  const coverDraftFor = async (): Promise<{ documentId: string; revision: number }> => {
    if (!scoreOnly) {
      if (!coverDraftId || !coverDraftRevision) return registerSourceDraft();
      if (approvedSheet && approvedStructure && normalizeAbc(approvedSheet.abc) !== renderAbc)
        return approveRenderScore(coverDraftId, coverDraftRevision);
      return { documentId: coverDraftId, revision: coverDraftRevision };
    }
    const abc = renderAbc;
    const held = scoreDraftRef.current;
    if (held?.abc === abc) return held;
    const { job } = await coverWorkflowApi.openScore(abc);
    const opened = (await waitForCoverJob(job.id, () => false)).result as CoverDraftResult;
    const made = { abc, documentId: opened.documentId, revision: opened.revision };
    scoreDraftRef.current = made;
    return made;
  };

  /** The studio's choices for a render or a Build; the draft reference is added by the caller. */
  const coverRenderInput = (batchPreset?: AlbumPreset) => {
    // The workflow's yue2* engine params reach the render; the instrumental melody mode rides with them.
    const preset = batchPreset ?? selectedPreset;
    // The server prefers loraStack over loraPath, so capture both from the same preset.
    const overrides = batchPreset ? {
      adapter: batchPreset.adapter_path,
      advancedAdapters: false,
      masteringReference: batchPreset.reference_track_path || '',
    } : undefined;
    const engineParams = { ...gp.getGlobalParams(overrides) as Record<string, unknown>,
      ...(renderInstrumental ? { yue2InstrumentalMode: instrumentalMode } : {}),
      ...(yue2Mode && coverRenderer === 'flash' ? flashRendererParams() : {}) };
    const aceMode = !leadSheetMode && !mm3Mode && !audioTransformMode;
    return {
      expectedBackend: useBackendStore.getState().activeBackendId, engineParams,
      // Advanced mode: the server mixes the stems down and covers the mix.
      ...(aceMode && advancedMode && sepStems?.length && sepJobId
        ? { stems: { separationId: sepJobId, controls: stemControls.map(c => ({ index: c.index, volume: c.volume, muted: c.muted })) } } : {}),
      ...(audioTransformMode ? { strength: sa3Transform, seed: sa3Seed,
        ...(sa3Adapter ? { adapter: `${sa3Adapter}:1` } : {}) } : {}),
      ...(heartmulaMode ? { heartmulaTags: { ...heartmulaTags }, seed: heartmulaSeed } : {}),
      ...(mm3Mode ? { seed: mm3Cover.seed, mm3Cover: mm3CoverInput(mm3Cover) } : {}),
      title: songTitle, artistName: songArtist,
      targetArtistName: audioTransformMode || useOriginalRecording || mm3Mode ? '' : yue2Mode ? targetYue2Artist : artists.find(a => a.id === selectedArtistId)?.name || '',
      lyrics: audioTransformMode ? '' : renderLyrics, caption: artistCaption,
      instrumental: audioTransformMode || (mm3Mode ? !lyrics.trim() : renderInstrumental), lyricsSource: audioTransformMode ? null : renderLyricsSource, scoreSource: audioTransformMode ? null : sheetScoreSource, analysis,
      ...(leadSheetMode ? { prepare: prep.doc } : {}),
      settings: { coResident: settings.coResident, cacheLmCodes: settings.cacheLmCodes,
        parallelWhisper: settings.parallelWhisper, parallelQualityEval: settings.parallelQualityEval,
        parallelCoverArt: settings.parallelCoverArt },
      controls: {
        bpmOverride, bpmCorrection, keyOverride, tempoScale, pitchShift, noFsq,
        audioCoverStrength, coverNoiseStrength, coverNoiseMethod, vocalLanguage: flashMode ? flashLanguage : vocalLanguage,
        sourceLatentUrl, timbreOverridePath,
        presetAdapterPath: preset?.adapter_path || '',
        presetReferencePath: preset?.reference_track_path || '',
        triggerUseFilename: settings.triggerUseFilename,
        triggerPlacement: settings.triggerPlacement || 'prepend',
        voices: coverVoices, keepChords, tempoMode: coverTempoMode, coverBpm,
        keyShift: flashMode ? flashKeyShift : coverKeyShift, ...(flashMode ? { vocalOctave } : {}), cfgScale: coverCfgScale, lyricSchedule: coverLyricSchedule,
        lmAdapterAr: activeYue2Ar, lmAdapterNar: activeYue2Nar,
        pairMode: renderMode === 'base' ? 'base' : 'pair',
        yue2Pick: yue2PickAtEnqueue(null, { lmAdapterAr: activeYue2Ar, lmAdapterNar: activeYue2Nar, lmAdapterArScale: clampCoverAr(coverArStrength) }),
        captionMode: yue2Mode ? 'custom' : captionMode, captionTracks: renderMode === 'base' ? [] : captionTracks,
        ...(yue2Mode && sourceMode === 'audio' && coverGuide.on && !coverGuideBlock(coverKeyShift, coverTempoMode)
          ? { guide: (({ on: _on, ...rest }) => rest)(coverGuide) } : {}),
      },
    };
  };

  /** Runs a render workflow job under its queue item: names its stage as it moves, then completes or
   *  fails the item. Resolves null on success, else the failure message. */
  const trackCoverRender = async (qId: string, start: () => Promise<{ job: { id: string } }>,
    opened = coverOpenRef.current): Promise<string | null> => {
    let workflowId = '';
    try {
      if (!token) throw new Error('Sign in first');
      const { job } = await start();
      workflowId = job.id;
      coverRenderJobRef.current = job.id;
      setIsGenerating(true);
      setActiveJobId(job.id); setQueueItemId(qId);
      updateManualQueueItem(qId, { workflowJob: { id: job.id, token }, stage: 'Queued…', status: 'pending' });
      // Name the workflow's state only when it changes: the queue store follows
      // the render itself and fills in the engine's stage and progress.
      let shown = '';
      const done = await waitForCoverJob(job.id, () => false, current => {
        const running = current.status === 'running';
        const stage = running ? 'Generating…' : 'Queued…';
        if (stage !== shown) { setGenStage(stage); updateManualQueueItem(qId, { stage: shown = stage, status: running ? 'generating' : 'pending' }); }
      });
      const result = done.result as { audio?: { audioUrls?: string[]; songIds?: string[];
        masteredAudioUrl?: string; noAdapterAudioUrl?: string; duration?: number };
        elapsedSeconds?: number | null };
      const audio = result.audio || {};
      completeManualQueueItem(qId, { audioUrl: audio.audioUrls?.[0] || '', songId: audio.songIds?.[0],
        masteredAudioUrl: audio.masteredAudioUrl, noAdapterAudioUrl: audio.noAdapterAudioUrl,
        audioDuration: audio.duration, elapsedSeconds: result.elapsedSeconds });
      if (audio.songIds?.length && opened === coverOpenRef.current) {
        setCompletedSource(sourceKeyRef.current);
      }
      showToast(t('cover.coverGenerated'));
      return null;
    } catch (err: any) {
      failManualQueueItem(qId, err.message || 'Generation failed');
      return err.message || 'Generation failed';
    } finally {
      if (renderOwnsBusy(workflowId, coverRenderJobRef.current)) {
        setIsGenerating(false); setActiveJobId(null); setQueueItemId(null); setGenStage('');
        coverRenderJobRef.current = '';
      }
    }
  };

  const submitCoverWorkflow = (batchPresets?: readonly AlbumPreset[], styles?: readonly StylePreset[], tags?: readonly HeartmulaCoverTags[]) => {
    if (!token) return;
    const backend = useBackendStore.getState().activeBackendId;
    const renderSourceKey = sourceKey;
    // The cover this render belongs to: a later preset is submitted after another may be open.
    const opened = coverOpenRef.current;
    setHeartmulaError('');
    const queueTitle = songArtist ? `${songTitle || 'Cover'} (${songArtist} Cover)` : (songTitle || 'Cover');
    const queueArtist = audioTransformMode || useOriginalRecording ? ''
      : yue2Mode ? targetYue2Artist : artists.find(a => a.id === selectedArtistId)?.name || '';
    const inputs = tags ? heartmulaTagInputs(coverRenderInput(), tags)
      : styles ? coverStyleInputs(coverRenderInput(), styles) : batchPresets
      ? batchPresets.map(preset => structuredClone(coverRenderInput(preset)))
      : [coverRenderInput()];
    if (!inputs.length) return;
    const submissions = inputs.map(input => {
      const qId = addManualQueueItem({ title: queueTitle, artistName: queueArtist, caption: input.caption });
      updateManualQueueItem(qId, { stage: 'Preparing…' });
      return { qId, input };
    });
    setIsGenerating(true);
    void (async () => {
      setPreparingRenders(n => n + 1);
      const draft = coverDraftFor();
      void draft.catch(() => {}).then(() => setPreparingRenders(n => n - 1));
      for (const { qId, input } of submissions) {
        const submitted = draft.then(ref => coverWorkflowApi.render({ ...input, ...ref }));
        void trackCoverRender(qId, () => submitted, opened).then(failure => {
          if (failure && backend === 'heartmula' && useBackendStore.getState().activeBackendId === backend && sourceKeyRef.current === renderSourceKey && opened === coverOpenRef.current) setHeartmulaError(failure);
        });
        // Wait for the queue acknowledgement before submitting the next preset.
        await submitted.catch(() => {});
      }
    })();
  };

  // The approved score is part of the source: a MusicXML import has no other identity.
  const buildLyricsSource = JSON.stringify([sourceMode, sourceAudioUrl, sourceSongId, sourceAssetId, renderAbc]);
  // A build starts from the confirmed pair, so a lyrics draft written before its first session has nowhere to go
  // (the server refuses lyrics that differ from the confirmed ones); the session's own lyrics are edited after it starts.
  const buildLyrics = renderInstrumental || yue2Mode ? null : draftText(buildLyricsDraft, buildLyricsSource);
  const build = useYue2Build(yue2Mode ? token : null, yue2Mode ? buildSessionId : '', setBuildSessionId, { text: buildLyrics,
    set: text => setBuildLyricsDraft(text === null || text === lyrics ? null : { source: buildLyricsSource, text }) });
  const buildSession = build.session && build.session.id === buildSessionId ? build.session : null;
  const nextBuild = buildNext(buildSession);
  /** Build-page lyric edits go to the session; before one exists the build follows the confirmed pair. */
  const applyBuildLyrics = async (text: string) => {
    if (!buildSession && !build.loading) { showToast('Start the build first, then edit its lyrics. Until then it uses the lyrics confirmed on the Prepare page.'); return false; }
    return build.applyLyrics(text);
  };
  /** What a Build starts from: the Prepare page's choices as a cover input (the server writes the params
   *  and checks them as a render would), or null with a toast when it cannot start yet. The session's own
   *  params stand in once there is a session (the hook only starts one when it has none). */
  const buildStart = async (): Promise<Record<string, unknown> | null> => {
    if (buildSession) return buildSession.params;
    const block = yue2CoverBlock();
    if (block) { showToast(block); return null; }
    try { return { cover: { ...coverRenderInput(), ...await coverDraftFor() } }; }
    catch (err) { showToast((err as Error).message); return null; }
  };
  const generateBuildTakes = async (to: number, count: number, caption: string, lyrics: Record<string, string>, newChords: boolean) => {
    const start = await buildStart();
    return start ? build.generate(start, to, count, caption, lyrics, newChords).then(Boolean) : false;
  };
  const setPrepareSettings = (s: BuildSettings) => {
    setCoverVoices(s.voices);
    if (typeof s.tempo === 'number') { setCoverTempoMode('set'); setCoverBpm(s.tempo); } else setCoverTempoMode(s.tempo);
    setCoverKeyShift(s.keyShift); setCoverCfgScale(s.cfgScale); setCoverArStrength(clampCoverAr(s.arStrength));
  };
  // The Build page's settings row: the Prepare page's settings until a build
  // exists, the build's until its first keep, then a fresh build. The Prepare
  // page follows every applied change, so it and a fresh build agree.
  const applyBuildSettings = async (s: BuildSettings) => {
    if (buildSession && !buildSession.kept.length) {
      const choices = coverChoicesFor(String(buildSession.params.yue2Abc ?? ''), s);
      if (!await build.settings({ ...choices, arStrength: clampCoverAr(s.arStrength) })) return;
    }
    setPrepareSettings(s);
    if (buildSession?.kept.length) build.startOver();
  };
  const planBuild = async (upcoming: string[], finished: boolean) => {
    const start = await buildStart();
    if (start) void build.plan(start, upcoming, finished);
  };
  // Save song: an ordinary render of the kept codec stream, so it gets the
  // usual post-processing and library save. The server renders it from the
  // session's own params; the studio only names the session.
  const saveBuild = () => {
    if (!token || !buildSession?.kept.length) return;
    const sessionId = buildSession.id;
    const title = String(buildSession.params.title || 'Cover');
    const qId = addManualQueueItem({ title, artistName: String(buildSession.params.artistName || ''), caption: String(buildSession.params.caption || '') });
    updateManualQueueItem(qId, { stage: 'Preparing…' });
    setIsGenerating(true);
    _savingBuilds.set(sessionId, (_savingBuilds.get(sessionId) ?? 0) + 1);
    void (async () => {
      // Only a saved song starts the next build, and only if this build is
      // still the open one; any other outcome keeps it for a retry.
      if (await trackCoverRender(qId, () => coverWorkflowApi.buildSave(sessionId)) === null) finishSavedBuild(sessionId);
      const left = (_savingBuilds.get(sessionId) ?? 1) - 1;
      if (left > 0) _savingBuilds.set(sessionId, left); else _savingBuilds.delete(sessionId);
    })();
    showToast('Saving the build as a song: it is in the queue');
  };
  // The Build page's view of what is being built: the session's own settings
  // once it exists, the Prepare page's until then.
  const renderBuildPage = () => {
    const draftBlock = buildSession ? '' : yue2CoverBlock();
    const params = buildSession?.params ?? null;
    const abc = String(params?.yue2Abc ?? (renderAbc || sheetAbc));
    const sections = buildSession?.sections ?? scoreSections.map(x => ({ label: x.label, startBar: x.startBar }));
    return <Yue2BuildPage session={buildSession} sections={sections}
      totalBars={barRanges(abc).reduce((n, r) => Math.max(n, r.bar), 0)}
      lyrics={buildSession ? String(buildSession.params.lyrics ?? '') : buildLyrics ?? renderLyrics}
      prepareLyrics={renderLyrics} onApplyLyrics={applyBuildLyrics} loading={build.loading}
      settings={buildSession ? buildSettingsOf(buildSession.params) : { voices: coverVoices,
        tempo: coverTempoMode === 'set' ? coverBpm : coverTempoMode, keyShift: coverKeyShift, cfgScale: coverCfgScale, arStrength: coverArStrength }}
      onSettings={s => void applyBuildSettings(s)} keyLabel={coverScoreKeyLabel(abc)}
      sourceBpm={Number(abc.match(/^Q:[^=\r\n]*=\s*(\d+(?:\.\d+)?)/m)?.[1] ?? 120)}
      title={[params ? params.artist : targetYue2Artist, params?.title
        ?? (songArtist ? `${songTitle || 'Cover'} (${songArtist} Cover)` : (songTitle || 'Cover'))].filter(Boolean).join(' - ')}
      scoreAbc={abc} recordingUrl={sourceMode === 'audio' && prep.recordingSeekAvailable ? sourceAudioUrl : ''}
      blocked={buildSession ? '' : draftBlock ? `${draftBlock} on the Prepare page.` : !canGenerate ? 'Finish the Prepare page first.' : ''}
      busy={build.busy} error={build.error} caption={params ? buildCaption(params) : draftBlock ? '' : artistCaption}
      onOccurrenceLyrics={edits => void build.occurrenceLyrics(edits)}
      onOccurrenceOctave={edits => build.occurrenceOctave(edits)}
      onGenerate={generateBuildTakes} onPlan={(u, f) => void planBuild(u, f)} onCancel={() => void build.cancel()} onKeep={(take, crop, count) => void build.keep(take, crop, count)} onDelete={take => void build.remove(take)}
      onUndo={section => void build.undo(section)} onStartOver={build.startOver} onDeleteBuild={() => buildSession && _savingBuilds.has(buildSession.id) ? showToast('A Save song render is queued for this build; delete it once that finishes.') : void build.deleteBuild()} onSave={saveBuild}
      onCrop={(take, frame, mode) => void build.crop(take, frame, mode)} onTrim={(take, seconds) => void build.trim(take, seconds)} onPreview={() => void build.preview()}
      onBack={() => setBuildMode(false)} />;
  };

  /** Why a YuE2 cover of the approved score cannot start yet, or '' when it can. */
  const yue2CoverBlock = (caption = resolvedCaption): string => {
    if (!confirmedPair) return prepareBlock || 'Confirm the score structure and lyrics first';
    if (!approvedStructure)
      return 'Approve the confirmed score first';
    return yue2CoverContentMissing({ caption, lyrics: renderLyrics, instrumental: renderInstrumental }) || '';
  };

  const flashCoverBlock = (caption = artistCaption) => {
    if (!token || sourceMode !== 'audio' || !sourceAssetId || !coverDraftId || !coverDraftRevision)
      return t('cover.flash.uploadRequired', 'Upload a source recording.');
    if (!approvedStructure)
      return t('cover.flash.approveRequired', 'Confirm the score and lyrics, then approve the score in Prepare.');
    if (!caption.trim()) return t('cover.flash.captionRequired', 'Enter a caption for the cover.');
    return '';
  };

  const heartmulaCoverBlock = (tags: HeartmulaCoverTags) => {
    if (sourceChanging || !token || !coverDraftId || !coverDraftRevision || !sourceAssetId || sourceMode !== 'audio')
      return t('cover.heartmula.uploadRequired', 'Upload a source recording before submitting a HeartMuLa cover.');
    if (!confirmedPair || !approvedSheet || approvedSheet.key !== sourceKey)
      return prepareBlock || t('cover.heartmula.approveRequired', 'Confirm the score and lyrics, then approve the score in Prepare.');
    if (!validHeartmulaTags(tags))
      return t('cover.heartmula.invalidTags', 'Use up to 512 characters per tag field, without brackets, semicolons or line breaks.');
    return '';
  };

  const handleGenerate = () => {
    if (flashMode) {
      const block = flashCoverBlock();
      if (block) { showToast(block); return; }
      submitCoverWorkflow();
      return;
    }
    if (heartmulaMode) {
      setHeartmulaError('');
      const block = heartmulaCoverBlock(heartmulaTags);
      if (block) { setHeartmulaError(block); return; }
      submitCoverWorkflow(); return;
    }
    if (mm3Mode) {
      if (!token || !sourceAudioUrl || !coverDraftId || !coverDraftRevision || !mm3CoverReady(mm3Cover, sourceAudioUrl)) return;
      submitCoverWorkflow();
      return;
    }
    if (audioTransformMode) {
      if (!token || !sourceAudioUrl || !coverDraftId || !coverDraftRevision || !artistCaption.trim()) return;
      submitCoverWorkflow();
      return;
    }
    if (!token || (sourceMode === 'audio' && !sourceAudioUrl)) { showToast(t('cover.missingSrcOrLyrics')); return; }
    if (sourceDraftPending({ sourceMode, sourceAssetId, coverDraftId, coverDraftRevision })) {
      showToast('Source is still being prepared'); return;
    }
    if (yue2Mode && !confirmedPair) { showToast(prepareBlock || 'Confirm the score structure and lyrics first'); return; }
    if (!yue2Mode && !instrumental && !lyrics.trim()) { showToast('Enter lyrics or enable Instrumental mode'); return; }
    if (yue2Mode && renderMode !== 'base' && (!activeYue2Ar || !activeYue2Nar)) {
      showToast('Choose both YuE2 adapter halves'); return;
    }
    if (yue2Mode) {
      const block = yue2CoverBlock();
      if (block) { showToast(block); return; }
    }
    submitCoverWorkflow();
  };

  const stylePoolBlock = (pool: readonly StylePreset[]) => {
    if (!pool.length) return '';
    if (sourceChanging || !token) return t('cover.missingSrcOrLyrics');
    if (flashMode) return flashCoverBlock(pool[0].value);
    if (mm3Mode) return sourceAudioUrl && coverDraftId && coverDraftRevision && mm3CoverReady(mm3Cover, sourceAudioUrl) ? '' : t('cover.missingSrcOrLyrics');
    if (audioTransformMode) return sourceAudioUrl && coverDraftId && coverDraftRevision ? '' : t('cover.missingSrcOrLyrics');
    if (sourceMode === 'audio' && !sourceAudioUrl) return t('cover.missingSrcOrLyrics');
    if (sourceDraftPending({ sourceMode, sourceAssetId, coverDraftId, coverDraftRevision })) return 'Source is still being prepared';
    if (yue2Mode) {
      if (renderMode !== 'base' && (!activeYue2Ar || !activeYue2Nar)) return 'Choose both YuE2 adapter halves';
      return yue2CoverBlock(pool[0].value);
    }
    return !instrumental && !lyrics.trim() ? 'Enter lyrics or enable Instrumental mode' : '';
  };
  const stylePool = (onCaptionChange: (value: string) => void) => <StylePresetPool
    onCaptionChange={onCaptionChange} queueBlockReason={stylePoolBlock}
    onQueue={pool => { if (!stylePoolBlock(pool)) submitCoverWorkflow(undefined, pool); }} />;

  // Cancel the currently-running cover. The poll sees the cancelled status,
  // resolves, and the queue advances to the next item.
  const handleCancel = async () => {
    let cancelled = false;
    if (coverRenderJobRef.current && token) {
      try { await workflowApi.cancel(coverRenderJobRef.current); cancelled = true; } catch {}
    }
    // Only claim cancellation when the server confirmed it — a failed cancel
    // leaves the job running, and the queue item must stay in flight.
    if (queueItemId && cancelled) failManualQueueItem(queueItemId, 'Cancelled by user');
  };

  const clearSourceFields = () => {
    setSourceAssetId(''); setCoverDraftId(''); setCoverDraftRevision(0);
    setLeadSheetSource(undefined); setChordQuality(null);
    setSourceFileName(''); setSourceAudioUrl(''); setSourceSongId('');
    setMetadata(null); setAnalysis(null);
    setSongArtist(''); setSongTitle(''); setLyrics('');
    setLyricsSource(null); setDatasetAnalysis(false); setSheetScoreSource(null);
    setBpmCorrection(1); setBpmOverride(null); setKeyOverride(null);
    // Clear stems too — releases the split job server-side.
    clearStems();
  };

  const handleClearSource = () => {
    coverOpenRef.current++;
    sourceLookupRef.current++;
    captionRequestRef.current++;
    if (captionJobRef.current && token) void workflowApi.cancel(captionJobRef.current).catch(() => {});
    handleCancelSheet(true);
    setCompletedSource(null);
    clearSourceFields();
  };

  const selectSourceMode = (mode: 'audio' | 'musicxml') => {
    if (mode === sourceMode) return;
    handleClearSource();
    setApprovedSheet(null); setSheetAbc(''); setScoreSections([]); setSheetAudioUrl('');
    setSourceMode(mode);
  };

  const newCover = () => draft.reset(() => {
    resetCoverActivity();
    clearSourceFields();
    setSourceMode('audio');
    setSourceLatentUrl('');
    setApprovedSheet(null); setSheetAbc(''); setScoreSections([]); setSheetAudioUrl('');
    setScoreTempoScale({ abc: '', factor: 1 });
    prep.restoreDraft({}, { sourceKey, abc: '', lyrics: '' });
    setBuildMode(false); setBuildSessionId(''); setBuildLyricsDraft(null);
    setArtistCaption(''); setCaptionMode('custom');
    setInstrumental(false);
    setHeartmulaTags(EMPTY_HEARTMULA_TAGS);
    setHeartmulaSeed(-1); setSa3Seed(-1); setFlashLanguage('');
    setMm3Cover(restoreMm3Cover(null));
  }, t('cover.projects.resetPrompt', 'Start a new cover and discard the unsaved changes to this cover?'));

  const refuseCover = (body: { backendId?: string; fields: Record<string, unknown> }) => {
    const reason = coverRefusal(backendId, body);
    if (reason === 'musicxml') return t('cover.projects.scoreOnlyYue2', 'MusicXML covers without a recording can only be rendered in YuE2.');
    if (!reason) return '';
    const engine = useBackendStore.getState().backends.find(item => item.id === body.backendId)?.displayName ?? body.backendId;
    return t('cover.projects.switchEngine', 'Select {{engine}} before opening this cover.', { engine });
  };

  const handleClearArtist = () => {
    presetRequestRef.current++;
    setSelectedArtistId(null);
    setSelectedPreset(null);

    setArtistCaption('');
  };

  // Always allow queuing another cover — covers stack and run one at a time (#62).
  const canGenerate = !sourceChanging && (flashMode ? !flashCoverBlock() : heartmulaMode
    ? !!token && sourceMode === 'audio' && !!sourceAssetId && !!coverDraftId && !!coverDraftRevision
      && !!confirmedPair && !!approvedSheet && approvedSheet.key === sourceKey
    : mm3Mode
    ? !!sourceAudioUrl && !!coverDraftId && !!coverDraftRevision && mm3CoverReady(mm3Cover, sourceAudioUrl)
    : audioTransformMode
    ? !!sourceAudioUrl && !!coverDraftId && !!coverDraftRevision && !!artistCaption.trim()
    : (!yue2Mode || sourceMode === 'audio' ? !!sourceAudioUrl && !sourceDraftPending({ sourceMode, sourceAssetId, coverDraftId, coverDraftRevision }) : true)
    && (yue2Mode ? !!confirmedPair : (!!lyrics.trim() || instrumental))
    && (!yue2Mode || (!!approvedSheet && approvedSheet.key === sourceKey && (renderMode === 'base' || (!!activeYue2Ar && !!activeYue2Nar)))));

  // ── SuperSep handlers ──
  // Split + poll now runs inside coverStemsStore.startSeparation, so it keeps
  // going to completion even if the user leaves Cover Studio mid-split (#135).
  const handleSeparate = useCallback(async () => {
    if (!sourceAudioUrl) { showToast(t('cover.uploadAudioFirst')); return; }
    try {
      await startStemSeparation(sourceAudioUrl, sepLevel);
      const count = useCoverStemsStore.getState().sepStems?.length ?? 0;
      showToast(t('cover.separatedIntoStems', { count }));
    } catch (err: any) {
      showToast(`Separation failed: ${err.message}`);
    }
  }, [sourceAudioUrl, sepLevel, startStemSeparation]);



  const renderAudioTransformPanel = () => (
    <div className="flex-1 min-w-[300px] overflow-y-auto p-4 space-y-4">
      <h2 className="text-sm font-semibold text-zinc-700 dark:text-zinc-300">{t('cover.sa3.title', 'Audio transform')}</h2>
      <p className="text-xs text-zinc-500">{t('cover.sa3.description', "Instrumental only. Follows the source's feel, with no melody guarantee.")}</p>
      {sourceAudioUrl && !sourceAssetId && <p className="text-xs text-amber-600 dark:text-amber-400">{t('cover.sa3.uploadRequired', 'Upload the source audio to prepare an audio transform.')}</p>}
      <label className="block space-y-2">
        <ParamLabel label={t('cover.sa3.songTitle', 'Title')} info={t('cover.sa3.songTitleInfo', 'Name the transformed track saved in the Library.')} />
        <input value={songTitle} onChange={e => setSongTitle(e.target.value)}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white" />
      </label>
      <div className="block space-y-2">
        <ParamLabel label={t('cover.sa3.caption', 'Caption')} info={t('cover.sa3.captionInfo', 'Describe the instruments, genre, mood and production you want the transform to use.')} />
        <div className="relative z-10 flex flex-wrap items-center justify-end gap-1.5 [container-type:inline-size]"><StylePresetSelect caption={artistCaption} onCaptionChange={setArtistCaption} /></div>
        <textarea aria-label={t('cover.sa3.caption', 'Caption')} value={artistCaption} onChange={e => setArtistCaption(e.target.value)} rows={5}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-3 text-sm text-zinc-900 dark:text-white" />
        {stylePool(setArtistCaption)}
      </div>
      <ParamLabel label={t('cover.targetArtist')} info={t('cover.sa3.artistInfo', 'Choose an artist from Lyric Studio to draft a caption with the Caption LLM. This does not load an ACE adapter.')} />
      <StyledSelect accent="cyan" value={selectedArtistId == null ? '' : String(selectedArtistId)}
        onChange={value => setSelectedArtistId(value ? Number(value) : null)}
        options={[{ value: '', label: t('cover.sa3.customCaption', 'Custom caption') }, ...artists.map(artist => ({ value: String(artist.id), label: artist.name }))]} />
      <button type="button" onClick={handleRegenerateCaption} disabled={!selectedArtistId || isGeneratingCaption || isAnalyzing}
        className="rounded-lg bg-cyan-500/10 px-3 py-2 text-xs text-cyan-600 dark:text-cyan-300 disabled:opacity-50">
        {t('cover.sa3.draftCaption', 'Draft caption')}
      </button>
      <EditableSlider label={t('cover.sa3.transform', 'Transform')} value={sa3Transform} onChange={setSa3Transform}
        min={0.1} max={0.9} step={0.01} defaultValue={0.3}
        tooltip={t('cover.sa3.transformInfo', 'Lower values keep closer to the source. Higher values allow a looser transform guided by your caption. Default 0.3; range 0.1 to 0.9.')}
        helpText={t('cover.sa3.transformRange', '0.1 close / 0.9 loose')} />
      <label className="block space-y-2">
        <ParamLabel label={t('cover.sa3.seed', 'Seed')} info={t('cover.sa3.seedInfo', 'Use -1 for a random seed, or a fixed whole number to repeat a transform with the same settings.')} />
        <input type="number" min={-1} step={1} value={sa3Seed} onChange={e => setSa3Seed(Math.max(-1, Math.trunc(Number(e.target.value))))}
          className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white" />
      </label>
      <ParamLabel label={t('cover.sa3.adapter', 'Adapter')} info={t('cover.sa3.adapterInfo', 'Optional SA3 DoRA adapter from models/sa3-adapters, applied at strength 1. This selection is separate from StableStep.')} />
      {sa3AdaptersQuery.isError ? <QueryError error={sa3AdaptersQuery.error} onRetry={() => void sa3AdaptersQuery.refetch()} compact /> :
        <StyledSelect accent="cyan" value={sa3Adapter} onChange={setSa3Adapter}
          options={[{ value: '', label: t('cover.sa3.noAdapter', 'No adapter') }, ...(sa3AdaptersQuery.data?.adapters ?? []).map(a => ({ value: a.name, label: a.name }))]} />}
      <p className="text-xs text-zinc-500">{t('cover.sa3.fullSource', 'Transforms the full uploaded source. Stem separation is available for inspection; mixer changes do not alter this transform.')}</p>
      <button type="button" onClick={handleGenerate} disabled={!canGenerate}
        className="rounded-lg bg-cyan-500/20 px-4 py-2 text-sm font-medium text-cyan-700 dark:text-cyan-300 disabled:opacity-50">
        {t('cover.sa3.generate', 'Transform audio')}
      </button>
      {isGenerating && <button type="button" onClick={handleCancel} className="ml-3 text-xs text-zinc-500">{t('cover.sa3.cancel', 'Cancel')}</button>}
    </div>
  );

  // ── Render ──
  return (
    <BackendCapabilityGate feature="cover">
    <div className="flex flex-col w-full h-full bg-zinc-50 dark:bg-suno overflow-hidden">
      {/* Toast */}

      <div className="shrink-0 border-b border-zinc-200 dark:border-white/10">
        {yue2Mode && <div className="flex items-center gap-1 border-b border-zinc-200 px-4 pt-1 dark:border-white/10">
          {([[false, t('cover.projects.prepare', 'Prepare')], [true, t('cover.projects.build', 'Build')]] as const).map(([on, label]) =>
            <button key={label} type="button" aria-pressed={buildMode === on} onClick={() => setBuildMode(on)}
              className={`-mb-px border-b-2 px-3 py-2 text-xs font-semibold ${buildMode === on
                ? 'border-pink-500 text-pink-700 dark:text-pink-300' : 'border-transparent text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200'}`}>{label}</button>)}
        </div>}
        <SavedCovers control={draft} signedIn={!!token}
          locked={sourceChanging || (isUploading && sheetActivity !== 'transcribe') || preparingRenders > 0 || sheetActivity === 'approve' || scoreDetailsSaving || build.busy}
          saveLocked={sheetPreparing}
          complete={completedSource === sourceKey} onNew={newCover} apply={applyDraft} refuse={refuseCover} />
      </div>
      {yue2Mode && buildMode && renderBuildPage()}

      {/* Main workspace */}
      {/* Scrolls sideways when the three panels' minimum widths don't fit.
          Hidden, not unmounted, on the Build page, so the lead sheet keeps its state. */}
      <div className={`flex-1 flex overflow-x-auto overflow-y-hidden ${yue2Mode && buildMode ? 'hidden' : ''}`}>
        {/* Left: source choice */}
        <div className="min-w-[240px] flex-shrink-0 flex flex-col min-h-0" style={{ width: sourceWidth }}>
        {leadSheetMode && <div className="border-r border-zinc-200 dark:border-white/5 p-4 space-y-3 overflow-y-auto">
          <LeadSheetSourcePicker value={selectedSource} disabled={sourceChanging || sheetPreparing || isUploading || isAnalyzing || bgCaptionPending || captionMut.isPending || (!!coverDraftId && coverDocumentQuery.isPending)}
            onChange={value => void changeLeadSheetSource(value)} />
          {selectedSource === 'dettato' && <Toggle size="sm" accent="cyan" checked={dettatoRepair} onChange={setDettatoRepair}
            disabled={sheetPreparing || sourceChanging} label={t('cover.dettatoRepair', 'Evidence repairer')}
            info={t('cover.dettatoRepairInfo', 'The second dettato pass drops stray notes and tightens note times. On by default; applies to the next transcription. Turn it off to use the notes from the first pass as they are.')} />}
          {readinessQuery.isError && <QueryError error={readinessQuery.error} onRetry={() => void readinessQuery.refetch()} />}
          {(yue2Mode || (!leadSheetMode && !flashMode) || sourceMode === 'musicxml') && <div className="flex gap-2" role="group" aria-label={t('cover.sourceMode.label')}>
            <button type="button" onClick={() => selectSourceMode('audio')} aria-pressed={sourceMode === 'audio'}
              className={`rounded-lg px-3 py-1.5 text-xs ${sourceMode === 'audio' ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-600 dark:text-zinc-400'}`}>
              {t('cover.sourceMode.audio')}</button>
            {!flashMode && !heartmulaMode && <button type="button" onClick={() => selectSourceMode('musicxml')} aria-pressed={sourceMode === 'musicxml'}
              className={`rounded-lg px-3 py-1.5 text-xs ${sourceMode === 'musicxml' ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-600 dark:text-zinc-400'}`}>
              {t('cover.sourceMode.musicxml')}</button>}
          </div>}
          {!flashMode && !heartmulaMode && sourceMode === 'musicxml' && <MusicXmlImport key={sourceKey} abc={sheetAbc} disabled={sheetPreparing}
            onAbcChange={(value, imported) => { sheetRequestRef.current++; setSheetAbc(value); setApprovedSheet(null);
              setScoreSections([]); setSheetScoreSource(null);
              coverOpenRef.current++;
              setCompletedSource(null);
              if (imported) setSourceFileName(imported.fileName);
              if (!songTitle.trim()) setSongTitle(imported?.title ?? '');
              if (imported?.lyrics && !lyrics.trim()) setLyrics(imported.lyrics);
              // A score with lyrics is a vocal cover: Instrumental left on from an earlier
              // score would drop the lyrics and move the melody to Ins (gate render c2efb9a5).
              if (imported?.lyrics.trim()) setInstrumental(false);
              // A score with chord symbols renders with them (Chain of Thought full); one without, melody only.
              if (imported) setKeepChords(!!imported.chords); }}>
            <div className="rounded-lg border border-dashed border-zinc-300 dark:border-white/20 p-6 text-center text-xs text-zinc-500">
              {t('cover.sourceMode.dropScore')}
            </div>
          </MusicXmlImport>}
        </div>}
        {(!leadSheetMode || sourceMode === 'audio') && <>
        {!audioOnly && !flashMode && <div className="px-4 pt-4 space-y-2">
          <Toggle size="sm" accent="cyan" checked={useDetectedDetails}
            disabled={isUploading || isAnalyzing}
            onChange={enabled => {
              if (!enabled && !analysis) setAnalysis({ bpm: bpmOverride ?? 120, key: keyOverride || 'C major' });
              setUseDetectedDetails(enabled);
            }}
            label={t('cover.useDetectedDetails', 'Use detected BPM/key')}
            info={t('cover.useDetectedDetailsInfo', 'On: loading audio uses detected, cached or dataset BPM and key. Off: ignore those results; loading new audio resets BPM and key to the defaults. Source analysis may still run. This does not edit the ABC score. Default manual values are 120 BPM and C major.')} />
          <ParamLabel label={t('cover.sourceKeyBehavior', 'Source key behavior')}
            info={heartmulaMode ? t('cover.heartmula.sourceKeyInfo', 'The source key is metadata. HeartMuLa uses the notes and tempo in the approved ABC score. Edit the score in Prepare to change them.') : leadSheetMode
              ? t('cover.sourceKeyBehaviorYue2', 'The source Key field is metadata. It does not transpose the ABC notes or pitch-shift the recording. YuE2 composes from the reviewed ABC score; use Pitch Shift in the cover settings to transpose that score for generation.')
              : t('cover.sourceKeyBehaviorAce', 'The source Key field corrects the key sent to generation as conditioning. Changing it does not apply a DSP pitch shift to the recording. Use Pitch Shift in the cover settings to change the audio pitch.')}
            className="text-xs text-zinc-600 dark:text-zinc-400" />
          {leadSheetMode && analysis && <div className="flex items-center gap-2">
            <ParamLabel label={t('cover.tempoFix')} info={t('cover.sourceTempoFixInfo', 'Halve or double the current source BPM, including a manual override. This corrects source metadata; it does not change the ABC score tempo.')} className="text-xs text-zinc-600 dark:text-zinc-400" />
            {([0.5, 2] as const).map(factor => <button key={factor} type="button"
              onClick={() => setBpmOverride(Math.max(20, Math.min(300, Math.round((bpmOverride ?? analysis.bpm) * factor))))}
              className="rounded border border-zinc-300 dark:border-white/10 px-2 py-1 text-xs text-zinc-700 dark:text-zinc-300">
              {factor === 0.5 ? '÷2' : '×2'}
            </button>)}
          </div>}
        </div>}
        <SourcePanel
          yue2Mode={leadSheetMode}
          audioTransformMode={audioOnly}
          sourceFileName={sourceFileName} metadata={metadata} analysis={analysis}
          fromDataset={datasetAnalysis}
          scoreDetails={!flashMode && scoreDetailsDiffer ? { bpm: scaledScoreBpm, key: scoreKey, saving: scoreDetailsSaving,
            onScale: scaleScoreTempo, onSave: () => setScoreDetailsConfirm(true) } : null}
          isUploading={isUploading} isAnalyzing={isAnalyzing}
          onFileSelected={handleFileSelected} onClear={handleClearSource}
          bpmCorrection={bpmCorrection} onBpmCorrectionChange={setBpmCorrection}
          bpmOverride={bpmOverride} onBpmOverrideChange={setBpmOverride}
          keyOverride={keyOverride} onKeyOverrideChange={setKeyOverride}
          vocalLanguage={vocalLanguage} onVocalLanguageChange={setVocalLanguage}
          advancedMode={advancedMode} onAdvancedModeChange={setAdvancedMode}
          sepLevel={sepLevel} onSepLevelChange={(v) => setSepLevel(v as SeparationLevel)}
          isSeparating={isSeparating} sepProgress={sepProgress} sepMessage={sepMessage}
          sourceAudioUrl={sourceAudioUrl} onSeparate={handleSeparate}
          hasStems={!!(sepStems && sepStems.length > 0 && sepJobId)}
          onConfigureStems={() => setShowMixer(true)}
          sourceLatentUrl={sourceLatentUrl}
          onLatentLoaded={(url: string, meta: LatentMetadata) => {
            setSourceLatentUrl(url);
            // Auto-populate fields from HSLAT metadata
            if (meta.lyrics) setLyrics(meta.lyrics);
            if (meta.caption) setArtistCaption(meta.caption);
            if (meta.bpm && meta.bpm > 0) {
              setAnalysis(prev => prev ? { ...prev, bpm: meta.bpm! } : { bpm: meta.bpm!, key: meta.key || '', scale: undefined });
            }
            if (meta.key) {
              setKeyOverride(meta.key);
            }
          }}
          onLatentClear={() => setSourceLatentUrl('')}
          timbreOverridePath={timbreOverridePath}
          onTimbreOverridePathChange={setTimbreOverridePath}
          token={token}
          coverCaptionProvider={coverCaptionProvider}
          coverCaptionModel={coverCaptionModel}
          onCoverCaptionProviderChange={handleCoverProviderChange}
          onCoverCaptionModelChange={handleCoverModelChange}
        /></>}
        </div>

        {!audioOnly && <CoverResizeHandle label="Resize source column" direction="horizontal" onMouseDown={e => startResize(e, sourceWidth, setSourceWidth, 240, 900)} />}
        {/* Center: Lyrics and score */}
        {!audioOnly && <><div className="min-w-[320px] flex-shrink-0 flex flex-col overflow-hidden border-r border-zinc-200 dark:border-white/5" style={{ width: scoreWidth }}>
          <div className="flex-shrink-0 px-4 py-3 border-b border-zinc-200 dark:border-white/5">
            <div className="flex items-center justify-between gap-2">
              {/* Artist + Title inputs */}
              <div className="flex-1 flex gap-2">
                <input value={songArtist} onChange={e => setSongArtist(e.target.value)}
                  placeholder={t('cover.artistPlaceholder')} className="flex-1 px-3 py-1.5 text-xs rounded-lg bg-white dark:bg-black/20 border border-zinc-200 dark:border-white/10 text-zinc-900 dark:text-white placeholder-zinc-400 focus:outline-none focus:border-cyan-500" />
                <input value={songTitle} onChange={e => setSongTitle(e.target.value)}
                  placeholder={t('cover.songTitlePlaceholder')} className="flex-1 px-3 py-1.5 text-xs rounded-lg bg-white dark:bg-black/20 border border-zinc-200 dark:border-white/10 text-zinc-900 dark:text-white placeholder-zinc-400 focus:outline-none focus:border-cyan-500" />
              </div>
              <button onClick={handleSearchLyrics} disabled={!!lyricsSource || isSearchingLyrics || !songArtist.trim() || !songTitle.trim()}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-400 text-xs font-medium transition-colors disabled:opacity-50">
                {isSearchingLyrics ? <Loader2 className="w-3 h-3 animate-spin" /> : <Search className="w-3 h-3" />}
                Genius
              </button>
            </div>
          </div>
          {!leadSheetMode && <div className="flex-1 min-h-0 p-4 flex flex-col gap-1">
            {lyricsSource && <span className="text-[10px] text-cyan-600 dark:text-cyan-300">Lyrics from dataset · editable</span>}
            <LyricsSectionHighlight value={lyrics} onChange={value => { lyricEditRef.current++; setLyrics(value); setLyricsSource(null); }}
              placeholder={t('cover.lyricsPlaceholder')} highlight={null} />
          </div>}
          {leadSheetMode && <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-3">
            {lyricsSource && <span className="text-[10px] text-cyan-600 dark:text-cyan-300">Lyrics from dataset · editable</span>}
            <div className="flex flex-wrap items-center gap-1" role="group" aria-label={t('cover.prepare.steps')}>
              {([['structure', t('cover.prepare.step.structure'), true],
                ['lyrics', t('cover.prepare.step.lyrics'), !prep.editingStructure && !!prep.doc.confirmed.structure && structureHash(prep.doc.abc) === prep.doc.confirmed.structure.structureHash],
                ['ready', t('cover.prepare.step.ready'), !!confirmedPair]] as const).map(([step, label, enabled]) =>
                <button key={step} type="button" aria-pressed={prep.step === step} disabled={!enabled} onClick={() => prep.showStep(step)}
                  className={`rounded-md px-3 py-1 text-xs font-semibold disabled:opacity-40 ${prep.step === step
                    ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300' : 'text-zinc-600 dark:text-zinc-400'}`}>{label}</button>)}
              {prep.doc.confirmed.structure && !prep.editingStructure && !(approvedSheet && approvedSheet.key === sourceKey) &&
                <button type="button" onClick={() => void handleApproveSheet()} disabled={sheetPreparing || !sheetAbc.trim()}
                  title={t('cover.prepare.approveInfo')} className="ml-2 text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40">{t('cover.prepare.approve')}</button>}
            </div>
            {replaced && replaced.sourceKey === sourceKey && <p role="status" className="flex flex-wrap items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
              {t('cover.prepare.replaced')}
              <button type="button" className="text-cyan-700 dark:text-cyan-300" onClick={() => {
                prep.restoreDraft({ [PREPARE_DRAFT_KEY]: replaced.doc, 'cover-studio-scoreCuts': replaced.cuts, 'cover-studio-sheetAbc': replaced.doc.abc,
                  'cover-studio-lyrics': lyrics }, { sourceKey, abc: replaced.doc.abc, lyrics });
                setReplaced(null);
              }}>{t('cover.prepare.restore')}</button>
              <button type="button" className="text-zinc-500" onClick={() => setReplaced(null)}>{t('cover.prepare.dismiss')}</button>
            </p>}
            {prep.step === 'structure'
              ? <PrepareStructure prep={prep} lyrics={lyrics} sourceAudioUrl={sourceMode === 'audio' ? sourceAudioUrl : ''} scorePlaying={scorePlaying}
                onPlayScore={playScore} scoreStarts={scoreStarts} onHighlight={setScoreHighlight}
                planFromLyrics={token && lyrics.trim() && sourceMode === 'audio' && sourceAudioUrl
                  ? () => yue2CoverApi.planScoreSections({ ...sectionSource(), abc: prep.doc.abc, lyrics }) : undefined}
                onConfirmed={() => void handleApproveSheet()}>
                {mainMeter(sheetAbc) === '2/4' && !remeterOpen &&
                  <button type="button" onClick={() => void previewRemeter(false)} disabled={sheetPreparing}
                    title="Rewrite the score in 4/4 by pairing its 2/4 bars. Every note keeps its pitch and timing. Shows a preview before applying."
                    className="rounded-md border border-cyan-500/50 px-2 py-1 text-xs text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-40">Convert 2/4 to 4/4</button>}
                {remeterOpen && <div className="space-y-2 rounded-lg border border-cyan-500/30 p-2">
                  <Toggle size="sm" accent="cyan" checked={remeterOpen.pickup} label="First bar is a pickup"
                    info="Keep bar 1 as a 2/4 bar and pair the bars from bar 2. Turn it on when the preview puts the downbeats in the middle of the 4/4 bars."
                    onChange={pickup => void previewRemeter(pickup)} />
                  {remeterOpen.error ? <p role="alert" className="text-xs text-red-500">This score cannot be converted: {remeterOpen.error}</p>
                    : !remeterOpen.abc ? <p className="text-xs text-zinc-500">Converting…</p>
                    : <>
                      <p className="text-xs text-zinc-500">
                        {remeterOpen.twoFourBars
                          ? `${remeterOpen.twoFourBars} bar${remeterOpen.twoFourBars > 1 ? 's stay' : ' stays'} in 2/4: a pickup, a bar before a new section or meter, or the last bar. `
                          : ''}
                        Applying replaces this cover's score (the dataset files are not changed) and can be undone above; the structure then needs confirming again.</p>
                      <AbcChart abc={remeterOpen.abc} disabled height={240} playingBar={null} onAbcChange={() => {}} />
                    </>}
                  <div className="flex gap-3">
                    <button type="button" onClick={applyRemeter} disabled={!remeterOpen.abc}
                      className="text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40">Apply 4/4</button>
                    <button type="button" onClick={() => setRemeter(null)} className="text-xs text-zinc-500">Cancel</button>
                  </div>
                </div>}
                {sheetAbc.trim() && !barShiftOpen && <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-zinc-500">Bar lines off?</span>
                  {([[-1, 'A beat earlier', 'after'], [1, 'A beat later', 'before']] as const).map(([beats, label, when]) =>
                    <button key={beats} type="button" onClick={() => void previewBarShift(beats)} disabled={sheetPreparing}
                      title={`Move every bar line ${label.toLowerCase()}, keeping each note where it sounds. Use it when the bar-1 click lands a beat ${when} the song's downbeat. Shows a preview before applying.`}
                      className="rounded-md border border-cyan-500/50 px-2 py-1 text-cyan-700 dark:text-cyan-300 hover:bg-cyan-500/10 disabled:opacity-40">{label}</button>)}
                </div>}
                {barShiftOpen && <div className="space-y-2 rounded-lg border border-cyan-500/30 p-2">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-600 dark:text-zinc-300">
                    <button type="button" onClick={() => void previewBarShift(barShiftOpen.beats === 1 ? -1 : barShiftOpen.beats - 1)}
                      className="rounded-md border border-zinc-300 dark:border-white/10 px-2">−</button>
                    <span>Bar lines {Math.abs(barShiftOpen.beats)} {plural(Math.abs(barShiftOpen.beats), 'beat')} {barShiftOpen.beats < 0 ? 'earlier' : 'later'}</span>
                    <button type="button" onClick={() => void previewBarShift(barShiftOpen.beats === -1 ? 1 : barShiftOpen.beats + 1)}
                      className="rounded-md border border-zinc-300 dark:border-white/10 px-2">+</button>
                  </div>
                  {barShiftOpen.error ? <p role="alert" className="text-xs text-red-500">The bar lines cannot be moved: {barShiftOpen.error}</p>
                    : !barShiftOpen.abc ? <p className="text-xs text-zinc-500">Moving…</p>
                    : <>
                      <p className="text-xs text-zinc-500">Every note keeps its time; notes across a new bar line are tied and section starts move with their bar lines.
                        Applying replaces this cover's score (the dataset files are not changed) and can be undone above; the structure then needs confirming again.</p>
                      <AbcChart abc={barShiftOpen.abc} disabled height={240} playingBar={null} onAbcChange={() => {}} />
                    </>}
                  <div className="flex gap-3">
                    <button type="button" onClick={applyBarShift} disabled={!barShiftOpen.abc}
                      className="text-xs text-cyan-700 dark:text-cyan-300 disabled:opacity-40">Apply</button>
                    <button type="button" onClick={() => setBarShift(null)} className="text-xs text-zinc-500">Cancel</button>
                  </div>
                </div>}
              </PrepareStructure>
              : <PrepareLyrics prep={prep} lyrics={lyrics} wide={scoreWidth > 560}
                onLyricsText={value => { lyricEditRef.current++; setLyrics(value); setLyricsSource(null); }}
                suggest={suggestAssignments} scorePlaying={scorePlaying} activeSection={activeSection}
                onPlayScore={playScore} />}
          </div>}
          {/* In-page, not window.confirm: a native dialog stalls browser automation. */}
          <ConfirmDialog isOpen={scoreDetailsConfirm} title="Save tempo and key to dataset"
            message={`Replace the dataset song’s tempo and key with the score’s (${scaledScoreBpm} BPM, ${scoreKey})? The current .txt is kept as a backup.`}
            confirmLabel="Save" onCancel={() => setScoreDetailsConfirm(false)}
            onConfirm={() => { setScoreDetailsConfirm(false); void saveScoreDetails(); }} />
          {leadSheetMode && <CoverResizeHandle label="Resize lyrics and lead sheet" direction="vertical" onMouseDown={startScoreResize} />}
          {leadSheetMode && <Yue2CoverScore
            height={scoreHeight}
            wide={scoreWidth > 400}
            sourceReady={(sourceMode === 'musicxml' ? !!sheetAbc.trim() : !!sourceAudioUrl) && !isUploading}
            sourceMode={sourceMode}
            readiness={readiness} job={sheetJob} preparing={sheetPreparing} error={sheetError}
            abc={prep.doc.abc} sourceKey={sourceKey} approved={!!approvedSheet && approvedSheet.key === sourceKey}
            onAbcChange={value => { prep.applyStructuralOp({ kind: 'replace', abc: value }); }}
            readOnly={!(prep.editingStructure && prep.step === 'structure')}
            onEditStructure={prep.beginStructureEdit}
            lyricDoc={yue2Mode && prep.step === 'lyrics' && !prep.editingStructure ? prep.doc : undefined}
            onLyricEdit={prep.applyLyricOp}
            onMoveSection={(index, bar) => { prep.applyStructuralOp({ kind: 'move', index, bar }); }}
            highlightBars={prep.step === 'structure' ? scoreHighlight : null}
            play={scorePlay} onPlaying={onScorePlaying}
            scoreSource={sheetScoreSource} chordQuality={chordQuality} onSection={index => setActiveSectionOf({ abc: sheetAbc, index })}
            onTranscribe={handleTranscribe} onCancel={() => handleCancelSheet()}
          />}

          {showMixer && sepStems && sepJobId && (
            <StemMixer jobId={sepJobId} stems={sepStems}
              controls={stemControls} onControlsChange={setStemControls}
              onClose={() => setShowMixer(false)} />
          )}
        </div>

        <CoverResizeHandle label="Resize lyrics and score column" direction="horizontal" onMouseDown={e => startResize(e, scoreWidth, setScoreWidth, 320, 1200)} /></>}
        {/* Right: Artist + Settings */}
        {audioTransformMode ? renderAudioTransformPanel() : mm3Mode ? <Mm3CoverPanel
          settings={mm3Cover} onSettings={setMm3Cover} sourceAudioUrl={sourceAudioUrl || ''} sourceName={sourceFileName || ''}
          caption={artistCaption} onCaption={setArtistCaption} lyrics={lyrics} onLyrics={setLyrics}
          sourceReady={!sourceChanging && !isAnalyzing} prepareSource={prepareMm3Source}
          duration={metadata?.duration || 0} artists={artists} albums={allSets} presets={allPresets}
          canGenerate={canGenerate} generating={isGenerating} onGenerate={handleGenerate} onCancel={handleCancel}
          stylePool={stylePool(setArtistCaption)} footer={null} /> : heartmulaMode ? <HeartmulaCoverPanel
          tags={heartmulaTags} onTags={setHeartmulaTags} seed={heartmulaSeed} onSeed={setHeartmulaSeed}
          queueBlockReason={heartmulaCoverBlock(EMPTY_HEARTMULA_TAGS)}
          onQueueTags={tags => { if (tags.length && tags.every(value => !heartmulaCoverBlock(value))) submitCoverWorkflow(undefined, undefined, tags); }}
          canGenerate={canGenerate} generating={isGenerating} error={heartmulaError || (sourceMode !== 'audio' || !sourceAssetId
            ? t('cover.heartmula.uploadRequired', 'Upload a source recording before submitting a HeartMuLa cover.') : '')}
          onGenerate={handleGenerate} onCancel={handleCancel} footer={null} /> : flashMode ? <div className="min-w-[300px] flex-1 overflow-y-auto p-4 space-y-4">
          <div className="block space-y-2">
            <ParamLabel label={t('cover.sa3.caption', 'Caption')} info={t('cover.sa3.captionInfo', 'Describe the instruments, genre, mood and production you want the cover to use.')} />
            <div className="relative z-10 flex flex-wrap items-center justify-end gap-1.5 [container-type:inline-size]"><StylePresetSelect caption={artistCaption} onCaptionChange={setArtistCaption} /></div>
            <textarea aria-label={t('cover.sa3.caption', 'Caption')} value={artistCaption} onChange={e => setArtistCaption(e.target.value)} rows={5}
              className="w-full rounded-lg border border-zinc-300 dark:border-white/10 bg-white dark:bg-black/20 p-2 text-sm text-zinc-900 dark:text-white" />
            {stylePool(setArtistCaption)}
          </div>
          <div className="space-y-2">
            <ParamLabel label={t('metadataSection.vocalLanguage')} info={t('cover.flash.languageInfo')} />
            <StyledSelect value={flashLanguage} onChange={setFlashLanguage} disabled={instrumental}
              aria-label={t('metadataSection.vocalLanguage')}
              options={[{ value: '', label: t('metadataSection.auto') }, ...VOCAL_LANGUAGES]} />
          </div>
          <EditableSlider label={t('cover.flash.keyShift', 'Key shift')} min={-12} max={12} step={1}
            value={flashKeyShift} onChange={setFlashKeyShift}
            tooltip={t('cover.flash.keyShiftInfo', 'Move the whole score up or down by semitones.')} />
          <div className="space-y-2">
            <ParamLabel label={t('cover.flash.vocalOctave', 'Vocal octave')}
              info={t('cover.flash.vocalOctaveInfo', 'Move the vocal melody up or down by whole octaves.')} />
            <StyledSelect value={String(vocalOctave)} onChange={value => setVocalOctave(Number(value))}
              aria-label={t('cover.flash.vocalOctave', 'Vocal octave')}
              options={[-2, -1, 0, 1, 2].map(value => ({ value: String(value), label: value > 0 ? '+' + value : String(value) }))} />
          </div>
          <div className="flex items-center gap-3">
            <button type="button" onClick={handleGenerate} disabled={!canGenerate}
              className="rounded-lg bg-cyan-500/20 px-4 py-2 text-sm font-medium text-cyan-700 dark:text-cyan-300 disabled:opacity-50">
              {t('cover.generateCover')}
            </button>
            {isGenerating && <button type="button" onClick={handleCancel} className="text-xs text-zinc-500">{t('cover.sa3.cancel')}</button>}
          </div>
          {!canGenerate && <p className="text-xs text-zinc-500">{flashCoverBlock()}</p>}
        </div> : yue2Mode ? <div className="min-w-[300px] flex-1 flex flex-col min-h-0" style={{ flexBasis: settingsWidth }}>
          {renderMode === 'base' && (pickerAr || pickerNar) && <p className="px-4 pt-3 text-xs text-amber-600 dark:text-amber-400">
            {t('cover.yue2BaseIgnoresLora')}</p>}
          <Yue2CoverPanel
          caption={artistCaption} onCaptionChange={value => { setArtistCaption(value); setCaptionMode('custom'); }}
          stylePool={stylePool(value => { setArtistCaption(value); setCaptionMode('custom'); })}
          captionMode={captionMode} onCaptionMode={selectCaptionSource}
          captionTracks={captionTracks}
          artists={yue2Artists} loadingArtists={isLoadingArtists || isLoadingYue2Artists} selectedArtistId={selectedYue2ArtistId}
          onSelectArtist={artist => { setYue2AlbumsForArtistId(null); setYue2Albums([]); setSelectedYue2ArtistId(artist.id); setSelectedYue2LyricsSetId(null); }}
          albums={availableYue2Albums} selectedLyricsSetId={selectedYue2LyricsSetId} onSelectAlbum={selectYue2Album}
          coveringBand={coveringBand} onCoveringBand={setCoveringBand}
          onOpenBuild={() => setBuildMode(true)}
          buildStatus={buildSession ? `Build in progress: ${Math.min(nextBuild, buildSession.sections.length)} of ${buildSession.sections.length} sections` : ''}
          onStartOverBuild={buildSession ? build.startOver : undefined}
          instrumental={renderInstrumental} onInstrumentalChange={() => showToast('Instrumental follows the lyrics: mark every section Instrumental in Assign lyrics, or give a section words.')}
          renderMode={renderMode} onRenderMode={chooseRenderMode}
          ar={yue2Ar} nar={yue2Nar} onAr={setYue2Ar} onNar={setYue2Nar}
          arOptions={adapterOptions('ar')} narOptions={adapterOptions('nar')}
          keepChords={keepChords} onKeepChords={setKeepChords}
          instrumentalMode={instrumentalMode} onInstrumentalMode={setInstrumentalMode}
          scoreAbc={sheetAbc} scoreKeyLabel={coverScoreKeyLabel(sheetAbc)}
          voices={coverVoices} onVoices={setCoverVoices}
          tempoMode={coverTempoMode} onTempoMode={setCoverTempoMode}
          bpm={coverBpm} onBpm={setCoverBpm}
          keyShift={coverKeyShift} onKeyShift={setCoverKeyShift}
          cfgScale={coverCfgScale} onCfgScale={setCoverCfgScale}
          arStrength={coverArStrength} onArStrength={v => setCoverArStrength(clampCoverAr(v))}
          lyricSchedule={coverLyricSchedule} onLyricSchedule={setCoverLyricSchedule}
          renderer={coverRenderer} onRenderer={setCoverRenderer}
          guide={coverGuide} onGuide={setCoverGuide} hasSourceAudio={sourceMode === 'audio'}
          canGenerate={canGenerate} isGenerating={isGenerating} onGenerate={handleGenerate}
        />
        </div> : <ArtistSettingsPanel
          artists={artists} isLoadingArtists={isLoadingArtists}
          selectedArtistId={selectedArtistId} onSelectArtist={handleSelectArtist}
          onClearArtist={handleClearArtist}
          artistPresets={artistPresets} selectedPreset={selectedPreset}
          onSelectPreset={(p) => { setSelectedPreset(p); applyPresetToGlobal(p); }}
          audioCoverStrength={audioCoverStrength} onAudioCoverStrength={setAudioCoverStrength}
          coverNoiseStrength={coverNoiseStrength} onCoverNoiseStrength={setCoverNoiseStrength}
          coverNoiseMethod={coverNoiseMethod} onCoverNoiseMethodChange={setCoverNoiseMethod}
          noFsq={noFsq} onNoFsqChange={setNoFsq}
          instrumental={instrumental} onInstrumentalChange={value => { instrumentalEditRef.current++; setInstrumental(value); setLyricsSource(null); }}
          tempoScale={tempoScale} onTempoScale={setTempoScale}
          pitchShift={pitchShift} onPitchShift={setPitchShift}
          analysis={analysis}
          bpmCorrection={bpmCorrection}
          keyOverride={keyOverride}
          artistCaption={artistCaption} onArtistCaptionChange={setArtistCaption}
          stylePool={stylePool(setArtistCaption)}
          canGenerate={canGenerate}
          isGenerating={isGenerating} genProgress={genProgress} genStage={genStage}
          onGenerate={handleGenerate} onCancel={handleCancel}
          onQueuePresets={submitCoverWorkflow}
          isGeneratingCaption={isGeneratingCaption}
          onRegenerateCaption={handleRegenerateCaption}
        />}
        {yue2Mode && <CoverResizeHandle label="Resize generation settings column" direction="horizontal"
          onMouseDown={e => startResize(e, settingsWidth, setSettingsWidth, 300, 900)} />}

      </div>
    </div>
    </BackendCapabilityGate>
  );
};
