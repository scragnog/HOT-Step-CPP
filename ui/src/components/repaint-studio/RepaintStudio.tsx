import { useStudioSongs } from '@/queries/studios/shared';
import { useIsPortraitTablet } from '@/hooks/useMediaQuery';
// RepaintStudio.tsx — Main Repaint Studio orchestrator
//
// Composes: SourcePanel (waveform + region), RegionLyricsEditor, RepaintSettings.
// Allows users to select a region of an existing track and regenerate it
// with optionally modified lyrics.
//
// Three pieces are elsewhere: `hooks/useRepaintDraft.ts` is what the studio
// remembers between visits, `hooks/useRepaintRender.ts` is the generation job,
// `parts/SourcePanel.tsx` is the source column. What is left here is the source
// state its two columns share, and the pane layout that shows them.

import React, { useState, useCallback, useMemo } from 'react';
import { AlertTriangle, X } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import { useUpload } from '@/queries/writes';
import { useQuery } from '@tanstack/react-query';
import { lyricsOptions } from '@/queries/studios/lyrics';
import { RegionLyricsEditor } from './RegionLyricsEditor';
import { RepaintSettings } from './RepaintSettings';
import { BackendCapabilityGate } from '@/components/shared/status/BackendCapabilityGate';
import type { Song } from '@/types';
import { StudioDraftPicker } from '@/components/shared/overlays/StudioDraftPicker';
import { notify } from '@/components/shared/feedback/Toast';
import { restore, useRepaintDraft } from './hooks/useRepaintDraft';
import { useRepaintRender } from './hooks/useRepaintRender';
import { SourcePanel } from './parts/SourcePanel';

export const RepaintStudio: React.FC = () => {
  const { token } = useAuth();

  // Narrow-screen (<1024px) pane switcher — which of the two columns is visible
  const [narrowPane, setNarrowPane] = useState<'source' | 'lyrics'>('source');

  // Portrait-screen (>= 1024px, orientation portrait) — behaves like narrow
  const isPortrait = useIsPortraitTablet();

  // ── Source song state ──
  const [sourceSong, setSourceSong] = useState<Song | null>(() => restore('sourceSong', null));
  const [sourceAssetId, setSourceAssetId] = useState(() => restore<string>('sourceAssetId', ''));
  const [sourceAudioUrl, setSourceAudioUrl] = useState(() =>
    restore<string>('sourceAudioUrl', ''),
  );
  const [sourceName, setSourceName] = useState(() => restore<string>('sourceName', ''));
  const { mutate: uploadAudio, isPending: isUploading } = useUpload<{
    audio_url: string;
    asset_id: string;
  }>();
  const [duration, setDuration] = useState(0);

  // ── LRC state ──
  const lyricsQuery = useQuery(lyricsOptions(sourceAudioUrl));
  const lrcText = lyricsQuery.data ?? null;

  // ── Region state ──
  const [regionStart, setRegionStart] = useState(() => restore<number>('regionStart', 0));
  const [regionEnd, setRegionEnd] = useState(() => restore<number>('regionEnd', 0));

  // ── Lyrics ──
  const [lyrics, setLyrics] = useState(() => restore<string>('lyrics', ''));

  // ── Settings ──
  const [repaintMode, setRepaintMode] = useState(() => restore<string>('repaintMode', 'balanced'));
  const [crossfadeFrames, setCrossfadeFrames] = useState(() =>
    restore<number>('crossfadeFrames', 10),
  );
  const [styleCaption, setStyleCaption] = useState(() => restore<string>('styleCaption', ''));

  const [wipDismissed, setWipDismissed] = useState(false);
  const showToast = notify;

  // ── Library picker ──
  const [showLibrary, setShowLibrary] = useState(false);
  const [librarySearch, setLibrarySearch] = useState('');
  const libraryQuery = useStudioSongs(showLibrary);
  const librarySongs = useMemo(() => libraryQuery.data?.songs ?? [], [libraryQuery.data]);

  // ── Persist ──
  const { draft, applyDraft } = useRepaintDraft(
    {
      sourceSong,
      sourceAssetId,
      sourceAudioUrl,
      sourceName,
      regionStart,
      regionEnd,
      lyrics,
      repaintMode,
      crossfadeFrames,
      styleCaption,
    },
    {
      sourceSong: setSourceSong,
      sourceAssetId: setSourceAssetId,
      sourceAudioUrl: setSourceAudioUrl,
      sourceName: setSourceName,
      regionStart: setRegionStart,
      regionEnd: setRegionEnd,
      lyrics: setLyrics,
      repaintMode: setRepaintMode,
      crossfadeFrames: setCrossfadeFrames,
      styleCaption: setStyleCaption,
    },
  );

  // ── Generate ──
  const { isGenerating, genStage, canGenerate, handleGenerate, handleCancel } = useRepaintRender({
    sourceSong,
    sourceAssetId,
    sourceAudioUrl,
    sourceName,
    regionStart,
    regionEnd,
    duration,
    lyrics,
    styleCaption,
    repaintMode,
    crossfadeFrames,
  });

  const filteredSongs = useMemo(() => {
    if (!librarySearch.trim()) return librarySongs;
    const q = librarySearch.toLowerCase();
    return librarySongs.filter(
      (s) =>
        s.title?.toLowerCase().includes(q) ||
        s.artistName?.toLowerCase().includes(q) ||
        s.style?.toLowerCase().includes(q),
    );
  }, [librarySongs, librarySearch]);

  // ── Select song from library ──
  const handleSelectSong = useCallback((song: Song) => {
    setSourceSong(song);
    setSourceAssetId('');
    setSourceAudioUrl(song.audioUrl || song.audio_url || '');
    setSourceName(song.title || 'Library Track');
    setLyrics(song.lyrics || '');
    setStyleCaption(song.style || song.caption || '');
    setRegionStart(0);
    setRegionEnd(0);
    setShowLibrary(false);
  }, []);

  // ── File upload ──
  const handleFileUpload = useCallback(
    (file: File) => {
      if (!token) return;
      uploadAudio({
        path: '/upload/audio',
        files: [{ field: 'audio', file }],
        onSuccess: ({ audio_url, asset_id }) => {
          setSourceAudioUrl(audio_url);
          setSourceAssetId(asset_id);
          setSourceName(file.name);
          setSourceSong(null);
          setRegionStart(0);
          setRegionEnd(0);
          showToast('Audio uploaded');
        },
      });
    },
    [showToast, token, uploadAudio],
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const file = e.dataTransfer.files[0];
      if (file && file.type.startsWith('audio/')) handleFileUpload(file);
    },
    [handleFileUpload],
  );

  // ── Clear source ──
  const handleClear = useCallback(() => {
    setSourceSong(null);
    setSourceAssetId('');
    setSourceAudioUrl('');
    setSourceName('');
    setLyrics('');
    setStyleCaption('');
    setRegionStart(0);
    setRegionEnd(0);
    setDuration(0);
  }, []);

  // ── Region change ──
  const handleRegionChange = useCallback((start: number, end: number) => {
    setRegionStart(start);
    setRegionEnd(end);
  }, []);

  // ── Render ──
  return (
    <BackendCapabilityGate feature="repaint">
      <div className="flex flex-col w-full h-full bg-zinc-50 dark:bg-suno overflow-hidden">
        {(lyricsQuery.error || libraryQuery.error) && (
          <div role="alert" className="text-sm text-red-500">
            {(lyricsQuery.error || libraryQuery.error)?.message}
          </div>
        )}
        <StudioDraftPicker control={draft} textKey="hs-repaint-sourceName" apply={applyDraft} />

        {/* WIP notice banner */}
        {!wipDismissed && (
          <div className="flex-shrink-0 px-4 py-2.5 bg-amber-500/10 border-b border-amber-500/20 flex items-center gap-3">
            <AlertTriangle size={16} className="text-amber-400 flex-shrink-0" />
            <p className="text-xs text-amber-300/90 flex-1">
              <span className="font-semibold">Work in progress</span> — This component is under
              heavy development and may not work as expected.
            </p>
            <button
              onClick={() => setWipDismissed(true)}
              className="flex-shrink-0 w-5 h-5 rounded flex items-center justify-center text-amber-400/60 hover:text-amber-300 hover:bg-amber-500/10 transition-colors"
              aria-label="Dismiss" data-tooltip="Dismiss"
            >
              <X size={12} />
            </button>
          </div>
        )}

        {/* Narrow/portrait pane switcher — rendered below 1024px and on portrait >= 1024px */}
        <div className="max-[1023px]:flex min-[1024px]:hidden portrait-wide:flex flex-shrink-0 border-b border-zinc-200 dark:border-white/5">
          {(['source', 'lyrics'] as const).map((pane) => (
            <button
              key={pane}
              type="button"
              onClick={() => setNarrowPane(pane)}
              className={`flex-1 py-2 text-xs font-semibold transition-colors ${
                narrowPane === pane
                  ? 'text-pink-400 border-b-2 border-pink-400'
                  : 'text-zinc-500 hover:text-zinc-300'
              }`}
            >
              {pane === 'source' ? 'Source' : 'Lyrics'}
            </button>
          ))}
        </div>

        <div className="flex-1 flex overflow-hidden min-h-0">
          {/* ── Left Panel: Source + Waveform ── */}
          <div
            className={`flex-shrink-0 flex flex-col border-r border-white/5 overflow-y-auto ${!isPortrait ? 'min-[1024px]:w-[360px] min-[1024px]:flex' : ''} ${narrowPane === 'source' ? 'flex w-full min-w-0' : 'hidden'}`}
          >
            <SourcePanel
              sourceSong={sourceSong}
              sourceName={sourceName}
              sourceAudioUrl={sourceAudioUrl}
              isUploading={isUploading}
              regionStart={regionStart}
              regionEnd={regionEnd}
              onRegionChange={handleRegionChange}
              onDurationChange={setDuration}
              onClear={handleClear}
              onUploadFile={handleFileUpload}
              onDrop={handleDrop}
              showLibrary={showLibrary}
              onToggleLibrary={() => setShowLibrary((open) => !open)}
              librarySearch={librarySearch}
              onLibrarySearchChange={setLibrarySearch}
              librarySongs={filteredSongs}
              onSelectSong={handleSelectSong}
            />

            {/* Settings panel */}
            <RepaintSettings
              repaintMode={repaintMode}
              onRepaintModeChange={setRepaintMode}
              crossfadeFrames={crossfadeFrames}
              onCrossfadeFramesChange={setCrossfadeFrames}
              styleCaption={styleCaption}
              onStyleCaptionChange={setStyleCaption}
              canGenerate={canGenerate}
              isGenerating={isGenerating}
              genStage={genStage}
              onGenerate={handleGenerate}
              onCancel={handleCancel}
            />
          </div>

          {/* ── Center: Lyrics Editor ── */}
          <div
            className={`flex-col overflow-hidden border-r border-white/5 flex-1 min-w-0 ${!isPortrait ? 'min-[1024px]:flex' : ''} ${narrowPane === 'lyrics' ? 'flex' : 'hidden'}`}
          >
            <RegionLyricsEditor
              lrcText={lrcText}
              fallbackLyrics={lyrics}
              regionStart={regionStart}
              regionEnd={regionEnd}
              duration={duration}
              onLyricsChange={setLyrics}
            />
          </div>
        </div>
      </div>
    </BackendCapabilityGate>
  );
};
