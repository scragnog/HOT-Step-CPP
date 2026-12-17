// Player.tsx — Bottom audio player bar
// Ported from hot-step-9000: 3-section layout (info | controls | volume).

// The bar is the frame: song info, then the transport and output clusters.
// Those two clusters and the variant switch are `parts/` files, so this one
// only decides the responsive layout and where the full-screen player opens.

import React from 'react';
import { Download, RotateCcw, Scissors, Trash2, Volume2, VolumeX } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { isPitchShiftReady, onPitchShiftReady, pitchShiftError } from '@/audio/pitchShift';
import type { Song } from '@/types';
import { useDisguiseMode } from '@/hooks/useDisguiseMode';
import { CoverImage } from '@/components/shared/songs/CoverImage';
import { HintButton } from '@/components/shared/controls/HintButton';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { useIsMobile } from '@/hooks/useMediaQuery';
import { FullScreenPlayer } from './FullScreenPlayer';
import { AbToggle } from './parts/AbToggle';
import { TransportControls } from './parts/TransportControls';
import { VariantSwitch } from './parts/VariantSwitch';

interface PlayerProps {
  currentSong: Song | null;
  isPlaying: boolean;
  onTogglePlay: () => void;
  onStop: () => void;
  currentTime: number;
  duration: number;
  onSeek: (time: number) => void;
  onNext: () => void;
  onPrevious: () => void;
  volume: number;
  onVolumeChange: (v: number) => void;
  playbackRate: number;
  onPlaybackRateChange: (r: number) => void;
  pitch441: boolean;
  onTogglePitch441: () => void;
  isShuffle: boolean;
  onToggleShuffle: () => void;
  repeatMode: 'none' | 'all' | 'one';
  onToggleRepeat: () => void;
  onReusePrompt?: () => void;
  onDelete?: () => void;
  onDownload?: () => void;
  playMastered: boolean;
  playNoAdapter: boolean;
  onSetPlaybackVariant: (v: 'noadapter' | 'original' | 'mastered') => void;
  onDownloadVariant?: (v: 'noadapter' | 'original' | 'mastered') => void;
  spectrumEnabled: boolean;
  onToggleSpectrum: () => void;
  editMode: boolean;
  onToggleEditMode: () => void;
  discoMode: boolean;
  onToggleDisco: () => void;
  abMode: boolean;
  abActiveLabel: 'A' | 'B';
  onToggleAB: () => void;
  onExitABMode: () => void;
}

/** The shifter is spliced into the chain asynchronously, so the first render
 *  can say "unavailable" while the worklet is still loading. The module is an
 *  external store that notifies once it lands, so subscribing needs no state
 *  and no effect of its own. */
function usePitchShiftReady(): boolean {
  return React.useSyncExternalStore(onPitchShiftReady, isPitchShiftReady, isPitchShiftReady);
}

export const Player: React.FC<PlayerProps> = ({
  currentSong,
  isPlaying,
  onTogglePlay,
  onStop,
  currentTime,
  duration,
  onSeek,
  onNext,
  onPrevious,
  volume,
  onVolumeChange,
  playbackRate,
  onPlaybackRateChange,
  pitch441,
  onTogglePitch441,
  isShuffle,
  onToggleShuffle,
  repeatMode,
  onToggleRepeat,
  onReusePrompt,
  onDelete,
  onDownload,
  playMastered,
  playNoAdapter,
  onSetPlaybackVariant,
  onDownloadVariant,
  spectrumEnabled,
  onToggleSpectrum,
  editMode,
  onToggleEditMode,
  discoMode,
  onToggleDisco,
  abMode,
  abActiveLabel,
  onToggleAB,
  onExitABMode,
}) => {
  const { t } = useTranslation();
  const { isDisguised, disguiseTitle } = useDisguiseMode();
  const isMobile = useIsMobile();
  const pitchReady = usePitchShiftReady();
  const pitchFailure = pitchShiftError();
  const [expanded, setExpanded] = React.useState(false);
  // Leaving mobile collapses the expanded player. Render-time, keyed on the
  // breakpoint, so the desktop layout never paints expanded.
  const [wasMobile, setWasMobile] = React.useState(isMobile);
  if (isMobile !== wasMobile) {
    setWasMobile(isMobile);
    if (!isMobile) setExpanded(false);
  }

  if (!currentSong) {
    return (
      <div className="h-14 flex-shrink-0 bg-white dark:bg-zinc-950 flex items-center justify-center">
        <span className="text-sm text-zinc-600">{t('player.selectSong')}</span>
      </div>
    );
  }

  return (
    <div
      className={[
        'flex-shrink-0 bg-white dark:bg-zinc-950 px-4',
        // Desktop: single row, fixed height
        'min-[1024px]:flex min-[1024px]:items-center min-[1024px]:h-14 min-[1024px]:gap-4',
        // Mobile: two rows stacked, auto height
        'max-[1023px]:flex max-[1023px]:flex-col max-[1023px]:py-1.5 max-[1023px]:gap-1',
      ].join(' ')}
    >
      {isMobile && expanded && (
        <FullScreenPlayer
          song={currentSong}
          isPlaying={isPlaying}
          currentTime={currentTime}
          duration={duration}
          onTogglePlay={onTogglePlay}
          onNext={onNext}
          onPrevious={onPrevious}
          onSeek={onSeek}
          isShuffle={isShuffle}
          onToggleShuffle={onToggleShuffle}
          repeatMode={repeatMode}
          onToggleRepeat={onToggleRepeat}
          onClose={() => setExpanded(false)}
        />
      )}
      {/* Left: Song Info, row 1 on mobile (tap opens the full-screen player on phones) */}
      <div
        className={`flex items-center gap-3 min-[1024px]:w-[240px] min-[1024px]:flex-shrink-0 max-[1023px]:w-full max-[1023px]:min-w-0${isMobile ? ' cursor-pointer' : ''}`}
        onClick={isMobile ? () => setExpanded(true) : undefined}
        role={isMobile ? 'button' : undefined}
        aria-label={isMobile ? t('player.fullScreen.open') : undefined}
      >
        <div className="w-12 h-12 rounded-lg bg-zinc-100 dark:bg-zinc-800 flex items-center justify-center overflow-hidden flex-shrink-0">
          <CoverImage url={currentSong.coverUrl} seed={currentSong.id} iconSize={20} />
        </div>
        <div className="min-w-0">
          <div className="text-sm font-medium text-zinc-900 dark:text-white truncate">
            {disguiseTitle(currentSong.title || 'Untitled')}
          </div>
          <div className="text-xs text-zinc-500 truncate">
            {isDisguised ? '' : currentSong.caption || currentSong.style || ''}
          </div>
        </div>
      </div>

      {/* Row 2 on mobile: transport + right controls together */}
      <div className="max-[1023px]:flex max-[1023px]:items-center max-[1023px]:gap-2 max-[1023px]:w-full min-[1024px]:contents">
        <TransportControls
          currentTime={currentTime}
          duration={duration}
          isPlaying={isPlaying}
          isShuffle={isShuffle}
          repeatMode={repeatMode}
          spectrumEnabled={spectrumEnabled}
          discoMode={discoMode}
          onTogglePlay={onTogglePlay}
          onStop={onStop}
          onNext={onNext}
          onPrevious={onPrevious}
          onToggleShuffle={onToggleShuffle}
          onToggleRepeat={onToggleRepeat}
          onToggleSpectrum={onToggleSpectrum}
          onToggleDisco={onToggleDisco}
        />

        {/* Right: Volume + Actions — min-width keeps the layout stable, but the
          cluster may grow when the text variant switch is present */}
        <div className="flex items-center gap-3 min-[1024px]:min-w-[280px] min-[1024px]:flex-shrink-0 max-[1023px]:gap-2 justify-end">
          {/* Playback Rate — hidden on mobile */}
          <HintButton
            label={t('player.playbackSpeed')}
            info={t(
              'player.playbackSpeedInfo',
              'Cycles 0.5x, 0.75x, 1x, 1.25x, 1.5x and 2x. Pitch is corrected, so a slower speed is not also a lower key. The lyric editor shares this speed.',
            )}
            onClick={() => {
              const rates = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
              const idx = rates.indexOf(playbackRate);
              onPlaybackRateChange(rates[(idx + 1) % rates.length]);
            }}
            className="text-xs text-zinc-500 hover:text-zinc-900 dark:hover:text-white px-1.5 py-0.5 rounded font-mono transition-colors max-[1023px]:hidden"
            ariaLabel={t('player.playbackSpeed')}
          >
            {playbackRate}x
          </HintButton>

          {/* 44.1 kHz replay test — the pitch drop a 48 kHz render takes when it
            is clocked out at 44.1 kHz, without the slowdown that comes with it
            on real hardware. Tempo held on purpose: a track that is both lower
            AND slower is much harder to A/B than one that is only lower. */}
          <HintButton
            label={t('player.pitchTest', '44.1 kHz replay test')}
            info={
              !pitchReady
                ? t(
                    'player.pitchUnavailable',
                    'The pitch shifter is not available in this browser, so the replay test cannot run.',
                  ) + (pitchFailure ? ` (${pitchFailure})` : '')
                : pitch441
                  ? t(
                      'player.pitchOnInfo',
                      'Pitched down about 1.47 semitones, as a 48 kHz render sounds clocked out at 44.1 kHz, with the tempo held. Click for 48 kHz.',
                    )
                  : t(
                      'player.pitchOffInfo',
                      'Hear the 48 kHz render at 44.1 kHz pitch, about 1.47 semitones lower, at the same tempo. A way to hear that pitch drop without a slower track.',
                    )
            }
            onClick={onTogglePitch441}
            className={`text-xs px-1.5 py-0.5 rounded font-mono transition-colors max-[1023px]:hidden ${
              pitch441
                ? 'text-amber-400 bg-amber-500/10'
                : 'text-zinc-500 hover:text-zinc-900 dark:hover:text-white'
            }`}
            ariaLabel={t('player.pitchTest', '44.1 kHz replay test')}
          >
            {pitch441 ? '44.1k' : '48k'}
          </HintButton>

          {/* Variant switch — hidden on mobile, and while an A/B run is on */}
          <VariantSwitch
            song={currentSong}
            abMode={abMode}
            playMastered={playMastered}
            playNoAdapter={playNoAdapter}
            onSetPlaybackVariant={onSetPlaybackVariant}
            onDownloadVariant={onDownloadVariant}
          />

          {/* A/B toggle — only in A/B comparison mode */}
          {abMode && (
            <AbToggle
              abActiveLabel={abActiveLabel}
              onToggleAB={onToggleAB}
              onExitABMode={onExitABMode}
            />
          )}

          {/* Crop & fade toggle — hidden on mobile */}
          <HintButton
            label={
              editMode
                ? t('cropFade.exit', 'Exit crop and fade')
                : t('player.cropFade', 'Crop and fade')
            }
            info={t(
              'player.cropFadeInfo',
              'Shows the crop and fade controls above the waveform. Pick Intro or Outro, drag on the waveform to set where that end is cut, and set a fade length and curve for it. The player previews the edit while the controls are open. Done rewrites the audio file and cuts its lyric sidecars to match, so it cannot be undone.',
            )}
            onClick={onToggleEditMode}
            className={`p-1.5 rounded-lg transition-all max-[1023px]:hidden ${
              editMode
                ? 'text-cyan-400 bg-cyan-500/10 shadow-[0_0_8px_rgba(6,182,212,0.15)]'
                : 'text-zinc-500 hover:text-cyan-400 hover:bg-cyan-500/5'
            }`}
            ariaLabel={
              editMode
                ? t('cropFade.exit', 'Exit crop and fade')
                : t('player.cropFade', 'Crop and fade')
            }
          >
            <Scissors size={15} />
          </HintButton>

          {/* Volume */}
          <div className="flex items-center gap-1.5 group flex-shrink-0">
            <HintButton
              label={volume === 0 ? t('player.unmute', 'Unmute') : t('player.mute', 'Mute')}
              info={t(
                'player.muteInfo',
                'Mutes the player, or restores the volume to 80 percent. The lyric editor shares this volume.',
              )}
              onClick={() => onVolumeChange(volume > 0 ? 0 : 0.8)}
              className="text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-white transition-colors"
              ariaLabel={volume === 0 ? t('player.unmute', 'Unmute') : t('player.mute', 'Mute')}
            >
              {volume === 0 ? <VolumeX size={16} /> : <Volume2 size={16} />}
            </HintButton>
            <ParamLabel
              label={t('player.volume', 'Volume')}
              info={t(
                'player.volumeInfo',
                'Player volume, shared with the lyric editor because they use the same audio element. Quiet is often better than muted when placing a syllable by ear.',
              )}
            >
              <input
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={volume}
                onChange={(e) => onVolumeChange(parseFloat(e.target.value))}
                className="min-[1024px]:w-20 min-[1024px]:min-w-[80px] max-[1023px]:w-14"
                aria-label={t('player.volume', 'Volume')}
              />
            </ParamLabel>
          </div>

          {/* Quick Actions, hidden on mobile */}
          {onReusePrompt && (
            <HintButton
              label={t('player.edit')}
              info={t(
                'player.editInfo',
                'Loads this render\u2019s parameters back into Custom-Gen so the same prompt and settings can be generated again, with changes.',
              )}
              onClick={onReusePrompt}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-zinc-900 dark:hover:text-white hover:bg-zinc-100 dark:hover:bg-white/5 transition-colors max-[1023px]:hidden"
              ariaLabel={t('player.edit')}
            >
              <RotateCcw size={14} />
            </HintButton>
          )}
          {onDownload && (
            <HintButton
              label={t('player.download')}
              info={t(
                'player.downloadInfo',
                'Downloads this track in the format and version set on the Settings page. When a download folder is configured the file is saved there instead, with the matching .lrc beside it.',
              )}
              onClick={onDownload}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-emerald-400 hover:bg-emerald-500/10 transition-colors max-[1023px]:hidden"
              ariaLabel={t('player.download')}
            >
              <Download size={14} />
            </HintButton>
          )}
          {onDelete && (
            <HintButton
              label={t('player.delete')}
              info={t(
                'player.deleteInfo',
                'Deletes the track, its audio file and its lyric sidecars. This cannot be undone.',
              )}
              onClick={onDelete}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-red-400 hover:bg-red-500/10 transition-colors max-[1023px]:hidden"
              ariaLabel={t('player.delete')}
            >
              <Trash2 size={14} />
            </HintButton>
          )}
        </div>
        {/* /row-2 wrapper */}
      </div>
    </div>
  );
};
