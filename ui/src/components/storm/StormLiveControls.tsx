// StormLiveControls.tsx — Shared streaming live controls panel
// Used by both ContentSection (sidebar) and StormPage (full-width)
// MDMAchine / A&E Concepts 2026

import React from 'react';
import { useTranslation } from 'react-i18next';
import { AiContinuePresetModal } from './AiContinuePresetModal';
import { SeedManagerDrawer } from '@/components/global-bar/SeedManagerDrawer';
import type { useStreamAudio } from '@/hooks/useStreamAudio';
import type { LyricsMode, SlotMeta } from './model/liveControlsTypes';
import type { StormLiveCtx } from './liveControlsContext';
import { useStormLiveSlots } from './hooks/useStormLiveSlots';
import { useStormLiveSeed } from './hooks/useStormLiveSeed';
import { useStormLiveVerse } from './hooks/useStormLiveVerse';
import { useStormLiveAi } from './hooks/useStormLiveAi';
import { useStormLivePrompt } from './hooks/useStormLivePrompt';
import { LiveMiniPlayer, LiveSlotHeader } from './parts/LivePlayerHeader';
import { LiveSliders } from './parts/LiveSliders';
import { LiveSeedRow } from './parts/LiveSeedRow';
import { LiveKeyBpmRows } from './parts/LiveKeyBpmRows';
import { LiveAiSection } from './parts/LiveAiSection';
import { LivePromptSection } from './parts/LivePromptSection';

// ── Shared types (re-exported for consumers) ──────────────────────────────────
export type { LyricsMode, SlotMeta } from './model/liveControlsTypes';

// ── Props ─────────────────────────────────────────────────────────────────────
type StreamAudioReturn = ReturnType<typeof useStreamAudio>;

export interface StormLiveControlsProps {
  sa: StreamAudioReturn;
  // Main content (for AI + verse cycling)
  lyrics: string;
  caption: string;
  // Next-slot fields (managed by parent)
  streamPrompt: string;
  onStreamPromptChange: (v: string) => void;
  streamLyrics: string;
  onStreamLyricsChange: (v: string) => void;
  persistStyle: boolean;
  onPersistStyleChange: (v: boolean) => void;
  persistLyrics: boolean;
  onPersistLyricsChange: (v: boolean) => void;
  streamSeed: number;
  onStreamSeedChange: (v: number) => void;
  streamSeedLock: boolean;
  onStreamSeedLockChange: (v: boolean) => void;
  onStreamSend: () => void;
  // Slider defaults
  gpGuidanceScale?: number;
  gpInferenceSteps?: number;
  gpBpm?: number;
  gpDuration?: number;
  // Layout
  showMiniPlayer?: boolean; // true = continuous mode (show progress bar + vol)
  alwaysShowControls?: boolean;
  onParamsChange?: (p: {
    guidance_scale: number;
    inference_steps: number;
    duration: number;
    bpm: number;
  }) => void;
  onStop: () => void;
  // Verse cycling (from parent — buttons may live in parent's lyrics section)
  lyricsMode?: LyricsMode;
  streamSlotPlaying?: number; // redundant with sa.playingSlot but kept for clarity
  // Active engine config — stamped into slot metadata for timeline display
  activeSolver?: string;
  activeScheduler?: string;
  activeGuidanceMode?: string;
  onSlotMetaUpdate?: (meta: Map<number, SlotMeta>) => void;
  /** When true, hides ACE-only controls (Steps, Key, BPM). Pass for YuE2. */
  hideAceControls?: boolean;
}

// ── Component ─────────────────────────────────────────────────────────────────
export const StormLiveControls: React.FC<StormLiveControlsProps> = ({
  sa,
  lyrics,
  caption,
  streamPrompt,
  onStreamPromptChange,
  streamLyrics,
  onStreamLyricsChange,
  persistStyle,
  onPersistStyleChange,
  persistLyrics,
  onPersistLyricsChange,
  streamSeed,
  onStreamSeedChange,
  streamSeedLock,
  onStreamSeedLockChange,
  onStreamSend,
  gpGuidanceScale = 7,
  gpInferenceSteps = 8,
  gpBpm = 120,
  gpDuration = 120,
  showMiniPlayer = false,
  alwaysShowControls = false,
  onParamsChange,
  onStop,
  lyricsMode = 'loop',
  activeSolver,
  activeScheduler,
  activeGuidanceMode,
  hideAceControls = false,
  onSlotMetaUpdate,
}) => {
  const { t } = useTranslation();
  const received = sa.currentSlot || 0;
  const playing = sa.playingSlot || 0;

  const slots = useStormLiveSlots({
    sa,
    received,
    playing,
    streamSeed,
    gpGuidanceScale,
    gpInferenceSteps,
    gpBpm,
    gpDuration,
    onParamsChange,
    activeSolver,
    activeScheduler,
    activeGuidanceMode,
    onSlotMetaUpdate,
  });
  const seed = useStormLiveSeed({ sa, onStreamSeedChange });
  useStormLiveVerse({ sa, lyrics, lyricsMode, streamSeed, playing });
  const ai = useStormLiveAi({
    sa,
    received,
    playing,
    lyrics,
    caption,
    slotMeta: slots.slotMeta,
    setPendingItems: slots.setPendingItems,
  });
  const prompt = useStormLivePrompt({
    sa,
    received,
    playing,
    streamSeed,
    streamPrompt,
    onStreamPromptChange,
    streamLyrics,
    onStreamLyricsChange,
    persistStyle,
    persistLyrics,
    onStreamSend,
    setPendingItems: slots.setPendingItems,
    setStuckStyle: slots.setStuckStyle,
    setStuckLyrics: slots.setStuckLyrics,
  });

  const ctx: StormLiveCtx = {
    t,
    sa,
    received,
    playing,
    showMiniPlayer,
    hideAceControls,
    streamPrompt,
    onStreamPromptChange,
    streamLyrics,
    onStreamLyricsChange,
    persistStyle,
    onPersistStyleChange,
    persistLyrics,
    onPersistLyricsChange,
    streamSeed,
    streamSeedLock,
    onStreamSeedLockChange,
    ...slots,
    ...seed,
    ...ai,
    ...prompt,
  };

  // ── Render ────────────────────────────────────────────────────────────────
  if (!alwaysShowControls && !sa.isPlaying) return null;

  return (
    <div className="space-y-2">
      {/* Mini player — continuous mode only */}
      {sa.isPlaying && showMiniPlayer && <LiveMiniPlayer ctx={ctx} />}

      {/* Live controls panel */}
      <div className="bg-zinc-50 dark:bg-zinc-900/80 rounded-panel p-3.5 space-y-2.5 border border-zinc-200 dark:border-zinc-700/50">
        {/* Sequential slot header (no mini player) */}
        {sa.isPlaying && !showMiniPlayer && <LiveSlotHeader ctx={ctx} />}

        <LiveSliders ctx={ctx} />
        <LiveSeedRow ctx={ctx} />
        <SeedManagerDrawer
          isOpen={ctx.seedDrawerOpen}
          onClose={() => ctx.setSeedDrawerOpen(false)}
          currentSeed={streamSeed}
          onLoad={ctx.handleSeedLoad}
          onLoadRandom={ctx.handleSeedLoadRandom}
        />
        <LiveKeyBpmRows ctx={ctx} />
        <LiveAiSection ctx={ctx} />
        <LivePromptSection ctx={ctx} />
      </div>

      {/* STOP */}
      {sa.isPlaying && (
        <button
          onClick={onStop}
          className="w-full py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white text-sm font-medium transition-colors"
        >
          STOP
        </button>
      )}

      {/* AI Preset Modal */}
      <AiContinuePresetModal
        isOpen={ai.presetModalOpen}
        onClose={() => ai.setPresetModalOpen(false)}
        onPresetFire={ai.handlePresetFire}
        onTemplateChange={ai.setAiTemplate}
      />
    </div>
  );
};
