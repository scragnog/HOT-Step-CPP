import { logError } from '@/utils/log';
import { extractResultOptions, extractionsOptions } from '@/queries/studios/resources';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { modelsOptions } from '@/queries/studios/shared';
import { readStringOrNull, writeString } from '@/utils/storage/storageJson';
import { baseDitModels } from '@/utils/models/baseModels';
import { useIsPortraitTablet } from '@/hooks/useMediaQuery';
import { queryManager } from '@/queries/invalidation';
// StemStudio.tsx — Main Stem Studio orchestrator
//
// Composes: SourceSelector, TrackSelector, StemMixer, RecentExtractions
// Manages extraction state, polls progress, loads results into mixer.
//
// Extract mode forces a base/SFT DiT model and disables adapters,
// LM thinking, and post-processing regardless of global bar settings.
//
// Layout follows the same pattern as CoverStudio / LyricStudio:
// flex columns with border dividers, resizable right sidebar.

import React, { useState, useEffect, useCallback } from 'react';
import { AlertTriangle, Info, Clock, ListOrdered } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import {
  submitExtraction,
  submitSupersep,
  waitForExtraction,
  getStemUrl,
  getDownloadAllUrl,
  TRACK_CATEGORIES,
  type ExtractProgress,
  type ExtractJobResult,
} from '@/services/stemStudioApi';
import { SEPARATION_LEVELS, type SeparationLevel } from '@/services/supersepApi';
import { StemMixer, type StemControl, type MixerStemInfo } from '@/components/shared/StemMixer';
import { SourceSelector } from './SourceSelector';
import { TrackSelector } from './TrackSelector';
import { RecentExtractions } from './RecentExtractions';
import { Section } from '@/components/shared/ActivitySidebar';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { errorMessage } from '@/utils/format/errorMessage';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { InlineAudioQueue } from '@/components/lyric-studio/queue/InlineAudioQueue';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useAudioGenQueueSelector } from '@/stores/audioGenQueueStore';
import { saveUrl } from '@/utils/storage/saveFile';
import { readString } from '@/utils/storage/storageJson';
import { startDragResize } from '@/utils/dragResize';
import { StemSourceFields } from './parts/StemSourceFields';
import { stemStyles } from './stemStyles';

/** Filter DiT model list to only pure base models (no merge/sft/turbo) */
export const StemStudio: React.FC = () => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const selectedResult = React.useRef<string | null>(null);

  // Narrow-screen (<1024px) pane switcher — which of the three columns is visible
  const [narrowPane, setNarrowPane] = useState<'source' | 'tracks' | 'recent'>('tracks');

  // Portrait-screen (>= 1024px, orientation portrait) — behaves like narrow
  const isPortrait = useIsPortraitTablet();

  // Source audio (persisted across sessions for testing convenience)
  const [sourceAudioUrl, _setSourceAudioUrl] = useState(() => readString('hs-stem-sourceUrl'));
  const [sourceFileName, _setSourceFileName] = useState(() => readString('hs-stem-sourceFile'));
  const setSourceAudioUrl = (url: string) => {
    writeString('hs-stem-sourceUrl', url);
    _setSourceAudioUrl(url);
  };
  const setSourceFileName = (name: string) => {
    writeString('hs-stem-sourceFile', name);
    _setSourceFileName(name);
  };

  // Track selection
  const [selectedTracks, setSelectedTracks] = useState<string[]>([
    'vocals',
    'drums',
    'bass',
    'guitar',
  ]);
  // SuperSep is the default: it is the general-purpose separator. DiT extract
  // is the specialist path (needs a base/SFT model and disables adapters).
  const [mode, setMode] = useState<'extract' | 'supersep'>('supersep');
  // Parsed, radixed and range-checked: an unreadable value used to reach the
  // server as `level=NaN`, and a number the engine does not define (a stale 9
  // from an older build) would 400 the whole extraction.
  const [sepLevel, setSepLevel] = useState<SeparationLevel>(() => {
    // Absent is not 0: `Number(null)` is 0, which would silently pick Basic.
    const raw = readStringOrNull('hs-stem-sepLevel');
    const stored = raw === null ? Number.NaN : Number(raw);
    return (SEPARATION_LEVELS.some((l) => l.value === stored) ? stored : 1) as SeparationLevel;
  });

  // Optional enhancement
  const [style, setStyle] = useState('');
  const [lyrics, setLyrics] = useState('');

  // Model selection — extract requires base/SFT model
  const modelsQuery = useQuery(modelsOptions());
  const baseModels = baseDitModels(modelsQuery.data?.models.dit || []);
  const [extractModel, setExtractModel] = useState<string>('');
  const modelsLoading = modelsQuery.isPending;

  // Extraction state
  const [isExtracting, setIsExtracting] = useState(false);
  const [extractProgress, setExtractProgress] = useState<ExtractProgress | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  // Results
  const [mixerStems, setMixerStems] = useState<MixerStemInfo[] | null>(null);
  const [stemControls, setStemControls] = useState<StemControl[]>([]);

  // Sidebar — shared width with other studio pages
  const [sidebarWidth, setSidebarWidth] = usePersistedState('hs-activitySidebarWidth', 320);
  const queueCount = useAudioGenQueueSelector(
    (s) =>
      s.items.filter(
        (i) =>
          i.status === 'pending' || i.status === 'loading-adapter' || i.status === 'generating',
      ).length,
  );

  // Restore the persisted extract model once the base list lands. Render-time,
  // guarded on "no selection yet", so it fires at most once per page load.
  const availableBase = baseDitModels(modelsQuery.data?.models.dit || []);
  if (availableBase.length && !extractModel) {
    const stored = readStringOrNull('hs-stem-extractModel');
    setExtractModel(stored && availableBase.includes(stored) ? stored : availableBase[0]);
  }

  // Persist extract model selection
  useEffect(() => {
    if (extractModel) writeString('hs-stem-extractModel', extractModel);
  }, [extractModel]);

  // Persist sep level selection
  useEffect(() => {
    writeString('hs-stem-sepLevel', String(sepLevel));
  }, [sepLevel]);

  const handleSourceChange = useCallback(
    (url: string, fileName: string, meta?: { style?: string; lyrics?: string }) => {
      setSourceAudioUrl(url);
      setSourceFileName(fileName);
      if (meta?.style) setStyle(meta.style);
      if (meta?.lyrics) setLyrics(meta.lyrics);
    },
    [],
  );

  const loadResultIntoMixer = useCallback(
    (jobId: string, result: ExtractJobResult) => {
      const stems: MixerStemInfo[] = result.stems.map((s, idx) => ({
        name: s.trackName,
        category: s.category || TRACK_CATEGORIES[s.trackName] || 'other',
        audioUrl: s.audioUrl || getStemUrl(jobId, s.trackName),
        index: idx,
        stage: s.stage,
      }));
      setMixerStems(stems);
      setStemControls(stems.map((s) => ({ index: s.index, volume: 1.0, muted: false })));
    },
    [setStemControls],
  );

  const handleSupersep = useCallback(async () => {
    if (!sourceAudioUrl) return;

    setIsExtracting(true);
    setExtractProgress(null);

    try {
      const jobId = await submitSupersep({
        sourceAudioUrl,
        sourceFileName,
        level: sepLevel,
      });

      setActiveJobId(jobId);

      const result = await waitForExtraction(jobId, (progress) => {
        setExtractProgress(progress);
      });

      loadResultIntoMixer(jobId, result);
      void queryManager.invalidate(client, extractionsOptions().queryKey);
    } catch (err) {
      logError('StemStudio', 'SuperSep failed:', err);
      setExtractProgress({
        status: 'failed',
        progress: 0,
        currentTrack: '',
        completedStems: [],
        totalTracks: 0,
        error: errorMessage(err),
      });
    } finally {
      setIsExtracting(false);
    }
  }, [client, loadResultIntoMixer, sepLevel, sourceAudioUrl, sourceFileName]);

  const handleExtract = useCallback(async () => {
    if (!sourceAudioUrl) return;

    // Route based on mode
    if (mode === 'supersep') {
      return handleSupersep();
    }

    // Extract mode — needs tracks + model
    if (selectedTracks.length === 0 || !extractModel) return;

    setIsExtracting(true);
    setExtractProgress(null);

    try {
      const ditSettings = {
        ditModel: extractModel,
        loraPath: '',
        loraScale: 0,
        seed: -1,
      };

      const jobId = await submitExtraction({
        sourceAudioUrl,
        sourceFileName,
        tracks: selectedTracks,
        style: style || undefined,
        lyrics: lyrics || undefined,
        ditSettings,
      });

      setActiveJobId(jobId);

      const result = await waitForExtraction(jobId, (progress) => {
        setExtractProgress(progress);
      });

      loadResultIntoMixer(jobId, result);
      void queryManager.invalidate(client, extractionsOptions().queryKey);
    } catch (err) {
      logError('StemStudio', 'Extraction failed:', err);
      setExtractProgress({
        status: 'failed',
        progress: 0,
        currentTrack: '',
        completedStems: [],
        totalTracks: selectedTracks.length,
        error: errorMessage(err),
      });
    } finally {
      setIsExtracting(false);
    }
  }, [
    client,
    extractModel,
    handleSupersep,
    loadResultIntoMixer,
    lyrics,
    mode,
    selectedTracks,
    sourceAudioUrl,
    sourceFileName,
    style,
  ]);

  const handleSelectPastJob = useCallback(
    async (jobId: string) => {
      try {
        setActiveJobId(jobId);
        selectedResult.current = jobId;
        const result = await client.query(extractResultOptions(jobId));
        if (selectedResult.current === jobId) loadResultIntoMixer(jobId, result);
      } catch (err) {
        logError('StemStudio', 'Failed to load past job:', err);
      }
    },
    [loadResultIntoMixer, client],
  );

  const handleDownloadStem = useCallback(
    (stem: MixerStemInfo) => {
      if (!activeJobId) return;
      saveUrl(getStemUrl(activeJobId, stem.name), `${stem.name}.wav`);
    },
    [activeJobId],
  );

  const handleDownloadAll = useCallback(() => {
    if (!activeJobId) return;
    saveUrl(getDownloadAllUrl(activeJobId), 'stems.zip');
  }, [activeJobId]);

  const handleSidebarResize = useCallback(
    (e: React.MouseEvent) => {
      startDragResize(e, 'x', sidebarWidth, setSidebarWidth, 240, 700, -1);
    },
    [sidebarWidth, setSidebarWidth],
  );

  return (
    <div className="flex flex-col w-full h-full overflow-hidden">
      {modelsQuery.error && (
        <div role="alert" className="text-sm text-red-500">
          {modelsQuery.error?.message}
        </div>
      )}

      {/* Narrow/portrait pane switcher — rendered below 1024px and on portrait >= 1024px */}
      <div className="max-[1279px]:flex min-[1280px]:hidden portrait-wide:flex flex-shrink-0 border-b border-zinc-200 dark:border-white/5">
        {(['source', 'tracks', 'recent'] as const).map((pane) => (
          <button
            key={pane}
            type="button"
            onClick={() => setNarrowPane(pane)}
            className={`flex-1 py-2 text-xs font-semibold transition-colors ${
              narrowPane === pane
                ? 'text-purple-400 border-b-2 border-purple-400'
                : 'text-zinc-500 hover:text-zinc-300'
            }`}
          >
            {pane === 'source' ? 'Source' : pane === 'tracks' ? 'Tracks' : 'Recent'}
          </button>
        ))}
      </div>

      {/* Main workspace */}
      <div className="flex-1 flex overflow-hidden min-h-0">
        {/* Left — Source Audio + Optional Fields */}
        <div
          className={`flex flex-col gap-4 p-4 overflow-y-auto border-r border-zinc-200 dark:border-white/5 flex-shrink-0 ${!isPortrait ? 'min-[1280px]:w-[280px] min-[1280px]:min-w-[200px] min-[1280px]:shrink min-[1280px]:flex' : ''} ${narrowPane === 'source' ? 'flex w-full min-w-0' : 'hidden'}`}
        >
          <SourceSelector
            sourceAudioUrl={sourceAudioUrl}
            sourceFileName={sourceFileName}
            onSourceChange={handleSourceChange}
          />

          <StemSourceFields
            style={style}
            lyrics={lyrics}
            onStyleChange={setStyle}
            onLyricsChange={setLyrics}
          />
        </div>

        {/* Center — Track Selection + Mixer */}
        <div
          className={`flex-col gap-4 p-4 overflow-y-auto border-r border-zinc-200 dark:border-white/5 flex-1 min-w-0 ${!isPortrait ? 'min-[1280px]:flex min-[1280px]:min-w-[220px]' : ''} ${narrowPane === 'tracks' ? 'flex' : 'hidden'}`}
        >
          {/* Model selector for Extract */}
          {mode === 'extract' && !modelsLoading && baseModels.length === 0 && (
            <div style={stemStyles.noModelsWarning}>
              <AlertTriangle size={14} />
              <span>
                No base models found. Extract needs a plain Base DiT checkpoint (acestep-v15-base-*
                or acestep-v15-xl-base-*); SFT, merge and turbo models are not accepted. Use{' '}
                <strong>Get More Models</strong> in the top bar's Models menu to download one.
              </span>
            </div>
          )}
          {mode === 'extract' && baseModels.length > 0 && (
            <div style={stemStyles.modelSelector}>
              <Info size={13} style={{ color: '#a78bfa', flexShrink: 0 }} />
              <ParamLabel
                label={t('stem.extractModel')}
                info={t(
                  'stem.extractModelInfo',
                  'DiT model used to regenerate the selected tracks. Only plain base checkpoints appear (acestep-v15-base-*, acestep-v15-xl-base-*); SFT, merged and turbo builds are filtered out because Extract needs a model that was never fine-tuned toward one sound.',
                )}
                className="text-[11px] font-semibold text-purple-400 uppercase tracking-wider whitespace-nowrap"
                rootClassName="flex-shrink-0"
              />
              <StyledSelect
                accent="purple"
                value={extractModel}
                onChange={setExtractModel}
                options={baseModels.map((m) => ({ value: m, label: m.replace(/\.gguf$/i, '') }))}
                disabled={isExtracting}
                className="flex-1"
                size="sm"
              />
            </div>
          )}

          <TrackSelector
            selectedTracks={selectedTracks}
            onTracksChange={setSelectedTracks}
            mode={mode}
            onModeChange={setMode}
            onExtract={handleExtract}
            isExtracting={isExtracting}
            canExtract={mode === 'supersep' ? !!sourceAudioUrl : !!sourceAudioUrl && !!extractModel}
            sepLevel={sepLevel}
            onSepLevelChange={setSepLevel}
          />

          {/* Progress */}
          {extractProgress &&
            (extractProgress.status === 'extracting' ||
              extractProgress.status === 'separating' ||
              extractProgress.status === 'saving') && (
              <div style={stemStyles.progressSection}>
                <div style={stemStyles.progressLabel}>
                  {extractProgress.status === 'separating'
                    ? `Separating... ${extractProgress.sepMessage || ''}`
                    : extractProgress.status === 'saving'
                      ? `Saving stems (${extractProgress.completedStems.length}/${extractProgress.totalTracks})`
                      : `Extracting ${extractProgress.currentTrack} (${extractProgress.completedStems.length + 1}/${extractProgress.totalTracks})`}
                </div>
                <div style={stemStyles.progressBar}>
                  <div style={{ ...stemStyles.progressFill, width: `${extractProgress.progress}%` }} />
                </div>
                <span style={stemStyles.progressPercent}>{extractProgress.progress}%</span>
              </div>
            )}

          {/* Error */}
          {extractProgress?.status === 'failed' && (
            <div style={stemStyles.errorMsg}>❌ Extraction failed: {extractProgress.error}</div>
          )}

          {/* Mixer */}
          {mixerStems && activeJobId && (
            <div className="mt-2">
              <StemMixer
                jobId={activeJobId}
                stems={mixerStems}
                controls={stemControls}
                onControlsChange={setStemControls}
                onDownloadStem={handleDownloadStem}
                onDownloadAll={handleDownloadAll}
              />
            </div>
          )}
        </div>

        {/* Resize handle — hidden on narrow screens */}
        <div
          className={`${isPortrait ? 'hidden' : 'max-[1279px]:hidden'} flex-shrink-0 w-1.5 h-full cursor-col-resize group z-20 flex items-center hover:bg-purple-500/20 active:bg-purple-500/30 transition-colors`}
          onMouseDown={handleSidebarResize}
        >
          <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-purple-400 transition-colors" />
        </div>

        {/* Right — Recent Extractions + Queue */}
        <div
          className={`h-full flex-shrink-0 border-l border-zinc-200 dark:border-white/5 overflow-hidden flex-col ${!isPortrait ? 'min-[1280px]:flex min-[1280px]:max-w-[220px]' : ''} max-[1279px]:!w-full ${narrowPane === 'recent' ? 'flex' : 'hidden'}`}
          style={{ width: sidebarWidth }}
        >
          <Section
            title={t('stem.recentExtractions')}
            icon={<Clock className="w-3 h-3" />}
            defaultOpen={true}
          >
            <RecentExtractions
              onSelectJob={handleSelectPastJob}
              activeJobId={activeJobId || undefined}
            />
          </Section>

          <Section
            title={t('stem.queue')}
            icon={<ListOrdered className="w-3 h-3" />}
            count={queueCount}
            countColor="bg-purple-500/20 text-purple-300"
            defaultOpen={true}
          >
            <InlineAudioQueue />
          </Section>
        </div>
      </div>
    </div>
  );
};


