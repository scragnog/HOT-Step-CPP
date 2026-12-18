// PlayerDock.tsx — the bottom player area: markers, waveform, transport.
//
// Split out of `App.tsx`. The dock reads playback state from
// the store itself, so the shell no longer carries thirteen selectors and four
// disco effects it only handed to one branch of its render. What still comes
// from the shell is the track-level actions (reuse, delete, download) and the
// disco toggle, because those touch library state, navigation and the confirm
// dialog.

import React, { useCallback, useEffect } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { useLatest } from '@/hooks/useLatest';
import { apiClient } from '@/services/httpClient';
import { logDebug, logWarn } from '@/utils/log';
import { invalidateSongs, songOptions } from '@/queries/shell-queue/songs';
import { waitForQuery } from '@/queries/wait';
import { getElement as getPlayerElement, subscribeFrame } from '@/audio/engine';
import { downloadTrackVersion } from '@/utils/audio/downloadTrack';
import { DiscoPulseWrapper } from '@/components/shared/DiscoPulseWrapper';
import { HiHatParticles } from '@/components/shared/HiHatParticles';
import { PostProcessFailureToasts } from '@/components/shared/feedback/PostProcessFailureToasts';
import { PostProcessProgressToasts } from '@/components/shared/feedback/PostProcessProgressToasts';
import { SectionMarkers } from '@/components/player/SectionMarkers';
import { LyricTimelineMarks } from '@/components/player/LyricTimelineMarks';
import { LyricsBar } from '@/components/player/LyricsBar';
import { CropFadeControls } from '@/components/player/CropFadeControls';
import { SpectrumAnalyzer } from '@/components/player/SpectrumAnalyzer';
import { PlayerRta } from '@/components/player/PlayerRta';
import { StreamSpectrum } from '@/components/player/StreamSpectrum';
import { usePersistedState } from '@/hooks/usePersistedState';
import { StreamWaveform } from '@/components/player/StreamWaveform';
import { Waveform } from '@/components/player/Waveform';
import { Player } from '@/components/player/Player';
import {
  playAB,
  clear as clearAB,
  openModal as openABModal,
  useABCompareSelector,
} from '@/stores/abCompareStore';
import {
  setDiscoDataUrl,
  setDiscoPlaying,
  syncStems,
  updateMainTime,
  useDiscoMode,
} from '@/stores/discoStore';
import {
  cycleRepeat as pbCycleRepeat,
  exitABMode as pbExitABMode,
  next as pbNext,
  previous as pbPrevious,
  seek as pbSeek,
  setEditMode as pbSetEditMode,
  setEndCrop as pbSetEndCrop,
  setPitch441 as pbSetPitch441,
  setPlaybackRate as pbSetPlaybackRate,
  setPlaybackVariant as pbSetPlaybackVariant,
  setShuffle as pbSetShuffle,
  setSpectrumEnabled as pbSetSpectrumEnabled,
  setVolume as pbSetVolume,
  stop as pbStop,
  togglePlay as pbTogglePlay,
  toggleAB as pbToggleAB,
  usePlaybackSelector,
} from '@/stores/playbackStore';
import type { Song } from '@/types';

/** Compact A/B comparison bar — shows above the player when both tracks are pinned */
const ABMiniBar: React.FC = () => {
  const trackA = useABCompareSelector((s) => s.trackA);
  const trackB = useABCompareSelector((s) => s.trackB);
  if (!trackA || !trackB) return null;

  return (
    <div className="flex items-center gap-2 px-4 py-1.5 bg-gradient-to-r from-blue-500/5 via-transparent to-orange-500/5 border-t border-white/5">
      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-bold bg-blue-500/10 text-blue-400 border border-blue-500/20">
        A <span className="font-normal truncate max-w-[80px]">{trackA.title}</span>
      </span>
      <span className="text-[9px] text-zinc-600">vs</span>
      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9px] font-bold bg-orange-500/10 text-orange-400 border border-orange-500/20">
        B <span className="font-normal truncate max-w-[80px]">{trackB.title}</span>
      </span>
      <div className="flex-1" />
      <button
        onClick={playAB}
        className="px-2 py-1 rounded-md text-[9px] font-semibold bg-pink-500/10 text-pink-400 border border-pink-500/20 hover:bg-pink-500/20 transition-colors"
      >
        ▶ Play A/B
      </button>
      <button
        onClick={openABModal}
        className="px-2 py-1 rounded-md text-[9px] font-semibold bg-violet-500/10 text-violet-400 border border-violet-500/20 hover:bg-violet-500/20 transition-colors"
      >
        ↔ Compare
      </button>
      <button
        onClick={clearAB}
        className="p-1 rounded-md text-zinc-600 hover:text-red-400 hover:bg-red-500/10 transition-colors"
        data-tooltip="Clear A/B"
      >
        ✕
      </button>
    </div>
  );
};

type PlayerDockProps = {
  /** Disco-mode glow hue for the player panel (0-360). */
  hue: number;
  /** Settings switch: extract drum stems for the beat visuals. */
  discoKickExtract: boolean;
  onToggleDisco: () => void;
  onReuse: (song: Song) => void;
  onDelete: (song: Song) => void;
  onDownload: (song: Song) => void;
};

export const PlayerDock: React.FC<PlayerDockProps> = ({
  hue,
  discoKickExtract,
  onToggleDisco,
  onReuse,
  onDelete,
  onDownload,
}) => {
  const queryClient = useQueryClient();
  // ── Playback (from unified store — each selector only re-renders when its value changes) ──
  const currentTrack = usePlaybackSelector((s) => s.currentTrack);
  /** The bar is driving a live MiniMax-Music3 render rather than a file. */
  const isStreamTrack = !!currentTrack?.streamJobId;
  const currentSong = currentTrack as Song | null; // PlaybackTrack is Song-compatible for rendering
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const playerActive = usePlaybackSelector((s) => s.playerActive);
  const currentTime = usePlaybackSelector((s) => s.currentTime);
  const duration = usePlaybackSelector((s) => s.duration);
  const volume = usePlaybackSelector((s) => s.volume);
  const playbackRate = usePlaybackSelector((s) => s.playbackRate);
  const pitch441 = usePlaybackSelector((s) => s.pitch441);
  const playMastered = usePlaybackSelector((s) => s.playMastered);
  const playNoAdapter = usePlaybackSelector((s) => s.playNoAdapter);
  const spectrumEnabled = usePlaybackSelector((s) => s.spectrumEnabled);
  const [spectrumView, setSpectrumView] = usePersistedState<'bars' | 'rta'>(
    'hs-playerSpectrumView',
    'bars',
  );
  const shuffle = usePlaybackSelector((s) => s.shuffle);
  const repeat = usePlaybackSelector((s) => s.repeat);
  const editMode = usePlaybackSelector((s) => s.editMode);
  const endEdit = usePlaybackSelector((s) => s.endEdit);
  const abMode = usePlaybackSelector((s) => s.abMode);
  const abActiveLabel = usePlaybackSelector((s) =>
    s.playMastered && s.abMode ? ('B' as const) : ('A' as const),
  );
  const discoMode = useDiscoMode();

  // The analyser's source. One element for the life of the page now, so there
  // is nothing to re-point when the variant or the track changes.
  const spectrumMediaEl = getPlayerElement();

  // Sync disco beat detection with playback state. The position is read from a
  // ref rather than depended on: it ticks every frame, and re-syncing the stems
  // on every tick is what the engine's frame channel already does.
  const currentTimeRef = useLatest(currentTime);
  useEffect(() => {
    setDiscoPlaying(isPlaying);
    syncStems(isPlaying ? 'play' : 'pause', currentTimeRef.current);
  }, [currentTimeRef, isPlaying]);

  // Feed current time to the disco store every frame — this is the sync
  // backbone. Pre-analyzed stems look up energy at this time, so it stays in
  // step with the audio through seeks, pauses and rate changes.
  //
  // The engine's frame channel really is per-frame, and deliberately does not
  // go through React. The store's currentTime, which updates ten times a
  // second, covers the live MM3 render, where there is no engine to ask.
  useEffect(() => subscribeFrame((t) => updateMainTime(t)), []);
  useEffect(() => {
    if (isStreamTrack) updateMainTime(currentTime);
  }, [currentTime, isStreamTrack]);

  // Load disco data JSON when track changes — trigger on-demand extraction if missing
  useEffect(() => {
    const discoUrl = currentTrack?.discoDataUrl || '';
    setDiscoDataUrl(discoUrl);

    // If disco extraction is on and this track has no disco data, trigger extraction
    if (discoKickExtract && currentTrack?.id && !discoUrl) {
      logDebug('App', `[Disco] Track ${currentTrack.id} has no disco data — triggering extraction`);
      const controller = new AbortController();
      const jobId = currentTrack.id;
      (async () => {
        try {
          const data = await apiClient.post<{ status?: string; discoDataUrl?: string }>(
            `/songs/${jobId}/extract-kick`,
            undefined,
            { signal: controller.signal, silent: true },
          );
          if (controller.signal.aborted) return;
          if (data.status === 'exists' && data.discoDataUrl) {
            logDebug('App', `[Disco] Disco data already exists for ${jobId}`);
            setDiscoDataUrl(data.discoDataUrl);
            return;
          }
          if (data.status !== 'started') return;
          logDebug('App', `[Disco] Stem extraction started for ${jobId}`);

          // Poll the canonical song snapshot until the URL lands. The waiter
          // owns the cadence, the cache entry and cancellation.
          const { song } = await waitForQuery<{ song: { disco_data_url?: string } }>(
            songOptions(jobId),
            (s) => !s.song.disco_data_url,
            ({ song: s }) => {
              if (s.disco_data_url) setDiscoDataUrl(s.disco_data_url);
            },
            { pollMs: 5000, timeoutMs: 30 * 60 * 1000, signal: controller.signal },
          );
          logDebug('App', `[Disco] Disco data ready for ${jobId}: ${song.disco_data_url}`);
          // The library list now carries a new disco URL; refresh it so the
          // player and other views see the same snapshot this wait resolved on.
          void invalidateSongs(queryClient);
        } catch (err) {
          if ((err as Error)?.name !== 'AbortError')
            logWarn('App', '[Disco] On-demand extraction failed:', err);
        }
      })();
      return () => controller.abort();
    }
  }, [currentTrack?.id, currentTrack?.discoDataUrl, discoKickExtract, queryClient]);

  // Wrap seek to also sync kick stem
  const handleSeek = useCallback((time: number) => {
    pbSeek(time);
    syncStems('seek', time);
  }, []);

  return (
    <DiscoPulseWrapper
      hue={hue}
      className="relative flex-shrink-0 bg-white dark:bg-zinc-950 border-t border-zinc-200 dark:border-white/5"
    >
      {/* Collapsible visualisation area — animates up when playing, down when paused/stopped.
          Uses CSS Grid 0fr→1fr trick so the transition tracks actual content height perfectly,
          unlike max-height which over-shoots and makes the expand feel instant. */}
      <div
        style={{
          display: 'grid',
          gridTemplateRows: playerActive || editMode ? '1fr' : '0fr',
          opacity: playerActive || editMode ? 1 : 0,
          transition: 'grid-template-rows 0.4s cubic-bezier(0.4, 0, 0.2, 1), opacity 0.3s ease',
        }}
      >
        <div className="overflow-hidden min-h-0">
          <SectionMarkers audioUrl={currentTrack?.audioUrl ?? undefined} duration={duration} />
          {/* Two analysers, one visible at a time. The media-element one must
            stay mounted forever (it owns a MediaElementSourceNode that carries
            the file decks' audio — see SpectrumAnalyzer's header), so it is
            collapsed rather than unmounted while a live render is playing. */}
          <SpectrumAnalyzer
            mediaElement={spectrumMediaEl}
            visible={spectrumEnabled && playerActive && !isStreamTrack && spectrumView === 'bars'}
            isPlaying={isPlaying}
          />
          {spectrumEnabled && playerActive && !isStreamTrack && (
            <div className="flex justify-end">
              <button
                type="button"
                data-tooltip="Switch between the bar analyzer and the Compare view's Live spectrum (RTA)"
                onClick={() => setSpectrumView(spectrumView === 'bars' ? 'rta' : 'bars')}
                className="px-2 py-0.5 text-xs text-zinc-500 hover:text-zinc-900 dark:hover:text-white"
              >
                {spectrumView === 'bars' ? 'Show RTA' : 'Show bars'}
              </button>
            </div>
          )}
          {spectrumEnabled && playerActive && !isStreamTrack && spectrumView === 'rta' && <PlayerRta />}
          <StreamSpectrum visible={spectrumEnabled && playerActive && isStreamTrack} />
          {editMode && (
            <CropFadeControls
              songId={currentTrack?.id ?? null}
              audioUrl={currentTrack?.audioUrl ?? null}
            />
          )}
          {/* One waveform. The live-render canvas replaces it rather than
            stacking: a track still being written has no file to draw peaks
            from, so its envelope comes from mm3StreamStore as windows land. */}
          <div className="relative h-14">
            {isStreamTrack ? (
              <StreamWaveform height={56} />
            ) : (
              <Waveform
                height={56}
                edit={editMode ? endEdit : null}
                onDragTime={editMode ? pbSetEndCrop : undefined}
              />
            )}
            {/* Where each syllable starts, over the bars. Clicks pass
              through, so the waveform still owns seeking. */}
            {!isStreamTrack && !editMode && (
              <LyricTimelineMarks
                audioUrl={currentTrack?.audioUrl ?? undefined}
                duration={duration}
                currentTime={currentTime}
              />
            )}
          </div>
        </div>
        {/* /inner overflow wrapper */}
      </div>
      <LyricsBar
        audioUrl={currentTrack?.audioUrl ?? undefined}
        currentTime={currentTime}
        isPlaying={isPlaying}
        duration={duration}
        title={currentSong?.title}
      />
      {/* Global A/B comparison mini-bar — visible from any view when both tracks are pinned */}
      <ABMiniBar />
      {/* Post-processing runs for minutes with no other on-screen trace.
          Docked at the root so it is visible from every view, Library
          included. */}
      <PostProcessProgressToasts />
      <PostProcessFailureToasts />

      <Player
        currentSong={currentSong}
        isPlaying={isPlaying}
        onTogglePlay={pbTogglePlay}
        onStop={pbStop}
        currentTime={currentTime}
        duration={duration}
        onSeek={handleSeek}
        onNext={pbNext}
        onPrevious={pbPrevious}
        volume={volume}
        onVolumeChange={pbSetVolume}
        playbackRate={playbackRate}
        onPlaybackRateChange={pbSetPlaybackRate}
        pitch441={pitch441}
        onTogglePitch441={() => pbSetPitch441(!pitch441)}
        isShuffle={shuffle}
        onToggleShuffle={() => pbSetShuffle(!shuffle)}
        repeatMode={repeat}
        onToggleRepeat={pbCycleRepeat}
        onReusePrompt={() => currentSong && onReuse(currentSong)}
        onDelete={() => currentSong && onDelete(currentSong)}
        onDownload={() => currentSong && onDownload(currentSong)}
        playMastered={playMastered}
        playNoAdapter={playNoAdapter}
        onSetPlaybackVariant={pbSetPlaybackVariant}
        onDownloadVariant={(v) => currentSong && downloadTrackVersion(currentSong, v)}
        spectrumEnabled={spectrumEnabled}
        onToggleSpectrum={() => pbSetSpectrumEnabled(!spectrumEnabled)}
        editMode={editMode}
        onToggleEditMode={() => pbSetEditMode(!editMode)}
        abMode={abMode}
        abActiveLabel={abActiveLabel}
        onToggleAB={pbToggleAB}
        onExitABMode={pbExitABMode}
        discoMode={discoMode}
        onToggleDisco={onToggleDisco}
      />
      <HiHatParticles />
    </DiscoPulseWrapper>
  );
};
