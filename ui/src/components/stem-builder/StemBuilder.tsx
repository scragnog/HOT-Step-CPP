import { useQuery, useQueryClient } from '@tanstack/react-query';
import { modelsOptions, songsOptions } from '@/queries/studios/shared';
import { startDragResize } from '@/utils/dragResize';
import { writeString } from '@/utils/storage/storageJson';
import { baseDitModels } from '@/utils/models/baseModels';
import { useIsPortraitTablet } from '@/hooks/useMediaQuery';
// StemBuilder.tsx — Main Stem Builder orchestrator
//
// Lego mode UI: generates new instrument tracks layered over backing audio.
// Supports iterative composition: output → new source → add another layer.
//
// Layout follows the same 3-column pattern as CoverStudio / StemStudio:
// [Source + Track] | [Build Controls + Layer Stack] | [Recent + Queue]
//
// Engine requirements:
//   - task_type: 'lego'
//   - Base model only (turbo/SFT not supported)
//   - Source audio required
//   - Single track name required
//
// The render job lives in `hooks/useLayerRender.ts`, the left column in
// `parts/SourceColumn.tsx`; what is left here is the source state all three
// columns read and the layout that shows them.

import React, { useState, useEffect, useCallback } from 'react';
import { notify } from '@/components/shared/feedback/Toast';
import { Clock, ListOrdered } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAuth } from '@/context/AuthContext';
import { usePersistedState } from '@/hooks/usePersistedState';
import type { SourceRef } from '@/services/repaintLayerWorkflowApi';
import { useUpload } from '@/queries/writes';
import type { TrackName } from './trackNames';
import type { LayerInfo } from './LayerStack';
import { RecentBuilds } from './RecentBuilds';
import { Section } from '@/components/shared/ActivitySidebar';
import { BackendCapabilityGate } from '@/components/shared/status/BackendCapabilityGate';
import { InlineAudioQueue } from '@/components/lyric-studio/queue/InlineAudioQueue';
import { useAudioGenQueueSelector } from '@/stores/audioGenQueueStore';
import { queryManager } from '@/queries/invalidation';
import { readJson } from '@/utils/storage/storageJson';
import { readString, readStringOrNull } from '@/utils/storage/storageJson';
import { writeJson } from '@/utils/storage/storageJson';
import { useLayerRender } from './hooks/useLayerRender';
import { BuildColumn } from './parts/BuildColumn';
import { SourceColumn } from './parts/SourceColumn';

/** Filter DiT model list to only pure base models (no merge/sft/turbo) */
export const StemBuilder: React.FC = () => {
  const { token } = useAuth();
  const { t } = useTranslation();

  // ── Source audio ──
  const [sourceAudioUrl, setSourceAudioUrl] = useState(() => readString('hs-sb-sourceUrl'));
  const [sourceRef, setSourceRef] = useState<SourceRef | null>(() => {
    return readJson<SourceRef | null>('hs-sb-sourceRef', null);
  });
  const [sourceFileName, setSourceFileName] = useState(() => readString('hs-sb-sourceFile'));
  const { mutate: uploadSource, isPending: isUploading } = useUpload<{
    audio_url: string;
    asset_id?: string;
  }>();

  // ── Track selection ──
  const [selectedTrack, setSelectedTrack] = useState<TrackName | null>(null);

  // ── Style hint (collapsible) ──
  const [caption, setCaption] = useState('');

  // ── Model selection ──
  const modelsQuery = useQuery(modelsOptions());
  const baseModels = baseDitModels(modelsQuery.data?.models.dit || []);
  const [buildModel, setBuildModel] = useState<string>('');
  const modelsLoading = modelsQuery.isPending;

  // ── Iterative composition ──
  const [layers, setLayers] = useState<LayerInfo[]>([]);

  // ── Preview player ──
  const [previewStemUrl, setPreviewStemUrl] = useState('');
  const [previewLabel, setPreviewLabel] = useState('');

  // ── Narrow-screen pane switcher ──
  const [narrowPane, setNarrowPane] = useState<'source' | 'build' | 'recent'>('build');

  // Portrait-screen (>= 1024px, orientation portrait) — behaves like narrow
  const isPortrait = useIsPortraitTablet();

  // ── Sidebar ──
  const [sidebarWidth, setSidebarWidth] = usePersistedState('hs-activitySidebarWidth', 320);
  const queueCount = useAudioGenQueueSelector(
    (s) =>
      s.items.filter(
        (i) =>
          i.status === 'pending' || i.status === 'loading-adapter' || i.status === 'generating',
      ).length,
  );
  const completionCounter = useAudioGenQueueSelector((s) => s.completionCounter);
  const client = useQueryClient();
  // Queue completions are written by the shell, not by this page; refresh the
  // shared song feed when one lands so a finished layer appears in Recent.
  useEffect(() => {
    if (completionCounter) void queryManager.invalidate(client, songsOptions().queryKey);
  }, [client, completionCounter]);

  // ── Toast ── (the app-wide stack, top right)
  const showToast = notify;

  // ── Persist source ──
  useEffect(() => {
    writeString('hs-sb-sourceUrl', sourceAudioUrl);
  }, [sourceAudioUrl]);
  useEffect(() => {
    writeJson('hs-sb-sourceRef', sourceRef);
  }, [sourceRef]);
  useEffect(() => {
    writeString('hs-sb-sourceFile', sourceFileName);
  }, [sourceFileName]);

  // ── Persist model ──
  useEffect(() => {
    if (buildModel) writeString('hs-sb-model', buildModel);
  }, [buildModel]);

  // ── Load base models on mount ──
  // Seeded during render from the list once it lands; the guard is "no model
  // chosen yet", so it fires at most once per page load.
  const availableBase = baseDitModels(modelsQuery.data?.models.dit || []);
  if (availableBase.length && !buildModel) {
    const stored = readStringOrNull('hs-sb-model');
    setBuildModel(stored && availableBase.includes(stored) ? stored : availableBase[0]);
  }

  // ── File upload ──
  const handleFile = useCallback(
    (file: File) => {
      setSourceFileName(file.name);
      setSourceRef(null);
      setLayers([]); // reset layer stack on new source

      uploadSource({
        path: '/upload/audio',
        files: [{ field: 'audio', file }],
        onSuccess: (data) => {
          setSourceAudioUrl(data.audio_url || '');
          setSourceRef(
            data.asset_id
              ? { kind: 'asset', id: data.asset_id, expectedUrl: data.audio_url }
              : null,
          );
          showToast('Source audio uploaded!');
        },
      });
    },
    [showToast, uploadSource],
  );

  const handleClearSource = () => {
    setSourceAudioUrl('');
    setSourceRef(null);
    setSourceFileName('');
    setLayers([]);
    setSelectedTrack(null);
    setCaption('');
  };

  // ── A finished layer: stack it and open it against the source ──
  const handleLayerComplete = useCallback((layer: LayerInfo) => {
    setLayers((prev) => [...prev, layer]);
    setPreviewStemUrl(layer.audioUrl);
    setPreviewLabel(layer.trackName.replace('_', ' '));
  }, []);

  // ── Use layer output as new source (iterative composition) ──
  const handleUseAsSource = useCallback(
    (layer: LayerInfo) => {
      setSourceAudioUrl(layer.audioUrl);
      setSourceRef(
        layer.songId ? { kind: 'song', id: layer.songId, expectedUrl: layer.audioUrl } : null,
      );
      setSourceFileName(`Layer: ${layer.trackName}`);
      setSelectedTrack(null);
      setCaption('');
      showToast(`Using ${layer.trackName} output as new source`);
    },
    [showToast],
  );

  // ── Preview layer audio (opens in dual-track player) ──
  const handlePlayLayer = useCallback(
    (layer: LayerInfo) => {
      setPreviewStemUrl(layer.audioUrl);
      setPreviewLabel(layer.trackName.replace('_', ' '));
    },
    [setPreviewStemUrl],
  );

  // ── Use recent build as source ──
  const handleUseRecentAsSource = useCallback(
    (build: { id: string; audioUrl: string; title: string }) => {
      setSourceAudioUrl(build.audioUrl);
      setSourceRef({ kind: 'song', id: build.id, expectedUrl: build.audioUrl });
      setSourceFileName(build.title);
      setLayers([]);
      setSelectedTrack(null);
      showToast(`Loaded "${build.title}" as source`);
    },
    [showToast],
  );

  // ── Preview recent build (opens in dual-track player) ──
  const handlePlayRecent = useCallback(
    (build: { audioUrl: string; trackName?: string }) => {
      setPreviewStemUrl(build.audioUrl);
      setPreviewLabel(build.trackName?.replace('_', ' ') || 'stem');
    },
    [setPreviewStemUrl],
  );

  // ── Generate ──
  const { isGenerating, genStage, handleGenerate, handleCancel } = useLayerRender({
    token,
    sourceAudioUrl,
    sourceRef,
    selectedTrack,
    buildModel,
    caption,
    onLayerComplete: handleLayerComplete,
  });

  const canGenerate =
    !!sourceAudioUrl && !!sourceRef && !!selectedTrack && !!buildModel && !isGenerating;

  // ── Sidebar resize ──
  const handleSidebarResize = useCallback(
    (e: React.MouseEvent) => {
      startDragResize(e, 'x', sidebarWidth, setSidebarWidth, 240, 700, -1);
    },
    [sidebarWidth, setSidebarWidth],
  );

  // ── Render ──
  return (
    <BackendCapabilityGate feature="stems">
      <div className="flex flex-col w-full h-full overflow-hidden">
        {modelsQuery.error && (
          <div role="alert" className="text-sm text-red-500">
            {modelsQuery.error?.message}
          </div>
        )}

        {/* Narrow/portrait pane switcher — rendered below 1024px and on portrait >= 1024px */}
        <div className="max-[1279px]:flex min-[1280px]:hidden portrait-wide:flex flex-shrink-0 border-b border-zinc-200 dark:border-white/5">
          {(['source', 'build', 'recent'] as const).map((pane) => (
            <button
              key={pane}
              type="button"
              onClick={() => setNarrowPane(pane)}
              className={`flex-1 py-2 text-xs font-semibold transition-colors ${
                narrowPane === pane
                  ? 'text-amber-400 border-b-2 border-amber-400'
                  : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              {pane === 'source' ? 'Source' : pane === 'build' ? 'Build' : 'Recent'}
            </button>
          ))}
        </div>

        <div className="flex-1 flex overflow-hidden min-h-0">
          {/* Left — Source Audio + Track Picker */}
          <div
            className={`flex flex-col gap-4 p-4 overflow-y-auto border-r border-zinc-200 dark:border-white/5 flex-shrink-0 ${!isPortrait ? 'min-[1280px]:w-[280px] min-[1280px]:min-w-[200px] min-[1280px]:shrink min-[1280px]:flex' : ''} ${narrowPane === 'source' ? 'flex w-full min-w-0' : 'hidden'}`}
          >
            <SourceColumn
              sourceAudioUrl={sourceAudioUrl}
              sourceFileName={sourceFileName}
              isUploading={isUploading}
              onFile={handleFile}
              onClearSource={handleClearSource}
              modelsLoading={modelsLoading}
              baseModels={baseModels}
              buildModel={buildModel}
              onBuildModelChange={setBuildModel}
              isGenerating={isGenerating}
              selectedTrack={selectedTrack}
              onTrackChange={setSelectedTrack}
              caption={caption}
              onCaptionChange={setCaption}
            />
          </div>

          {/* Center — Generate Button + Progress + Layer Stack */}
          <div
            className={`flex-col gap-4 p-4 overflow-y-auto border-r border-zinc-200 dark:border-white/5 flex-1 min-w-0 ${!isPortrait ? 'min-[1280px]:flex min-[1280px]:min-w-[220px]' : ''} ${narrowPane === 'build' ? 'flex' : 'hidden'}`}
          >
            <BuildColumn
              isGenerating={isGenerating}
              genStage={genStage}
              canGenerate={canGenerate}
              sourceAudioUrl={sourceAudioUrl}
              selectedTrack={selectedTrack}
              buildModel={buildModel}
              previewStemUrl={previewStemUrl}
              previewLabel={previewLabel}
              layers={layers}
              sourceFileName={sourceFileName}
              onGenerate={handleGenerate}
              onCancel={handleCancel}
              onClosePreview={() => setPreviewStemUrl('')}
              onPlayLayer={handlePlayLayer}
              onUseAsSource={handleUseAsSource}
            />
          </div>

          {/* Resize handle — hidden on narrow screens */}
          <div
            className={`${isPortrait ? 'hidden' : 'max-[1279px]:hidden'} flex-shrink-0 w-1.5 h-full cursor-col-resize group z-20 flex items-center hover:bg-amber-500/20 active:bg-amber-500/30 transition-colors`}
            onMouseDown={handleSidebarResize}
          >
            <div className="w-0.5 h-8 rounded-full bg-zinc-600 group-hover:bg-amber-400 transition-colors" />
          </div>

          {/* Right — Recent Builds + Queue */}
          <div
            className={`h-full flex-shrink-0 border-l border-zinc-200 dark:border-white/5 overflow-hidden flex-col ${!isPortrait ? 'min-[1280px]:flex min-[1280px]:max-w-[220px]' : ''} max-[1279px]:!w-full ${narrowPane === 'recent' ? 'flex' : 'hidden'}`}
            style={{ width: sidebarWidth }}
          >
            <Section
              title={t('stemBuilder.recentBuilds')}
              icon={<Clock className="w-3 h-3" />}
              defaultOpen={true}
            >
              <RecentBuilds onPlay={handlePlayRecent} onUseAsSource={handleUseRecentAsSource} />
            </Section>

            <Section
              title={t('stemBuilder.queue')}
              icon={<ListOrdered className="w-3 h-3" />}
              count={queueCount}
              countColor="bg-amber-500/20 text-amber-300"
              defaultOpen={true}
            >
              <InlineAudioQueue />
            </Section>
          </div>
        </div>
      </div>
    </BackendCapabilityGate>
  );
};

