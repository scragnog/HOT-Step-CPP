import React from 'react';
import { BackendCapabilityGate } from '@/components/shared/status/BackendCapabilityGate';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { Zap, Square } from 'lucide-react';
import { DriftPanel } from './DriftPanel';
import type { StormMode, StormPageProps } from './model/stormPage';
import { useStormPageState } from './hooks/useStormPageState';
import { StormStreamView } from './parts/StormStreamView';
import { StormDjModePanel } from './parts/StormDjModePanel';

// StormPage.tsx — Full-width STORM Streaming performance page
// MDMAchine / A&E Concepts 2026

export const StormPage: React.FC<StormPageProps> = ({
  onGenerate,
  activeJobCount: _activeJobCount,
}) => {
  const sp = useStormPageState(onGenerate);
  const { mode, setMode, sa, caption, lyrics, instrumental, handleStart, handleStop, isYue2, isSa3, pluginsQuery } = sp;

  const modeBtn = (m: StormMode, label: string, emoji: string) => (
    <button
      onClick={() => setMode(m)}
      className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-all ${
        mode === m
          ? 'bg-pink-600 text-white'
          : 'bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-zinc-700'
      }`}
    >
      <span>{emoji}</span>
      {label}
    </button>
  );

  return (
    <BackendCapabilityGate feature="streaming">
      <div className="h-full flex flex-col bg-white dark:bg-suno overflow-hidden">
        {pluginsQuery.isError && (
          <div className="px-3 lg:px-6 pt-2">
            <QueryError
              error={pluginsQuery.error}
              onRetry={() => void pluginsQuery.refetch()}
              compact
            />
          </div>
        )}
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 lg:px-6 py-3 border-b border-zinc-200 dark:border-zinc-800 shrink-0">
          <div className="flex items-center gap-3">
            <Zap size={18} className="text-pink-500" />
            <span className="text-sm font-bold text-zinc-900 dark:text-white tracking-wide">STORM</span>
          </div>
          {/* Mode tabs */}
          <div className="flex gap-1">
            {modeBtn('sequential', 'Sequential', '📋')}
            {modeBtn('continuous', 'Continuous', '🔄')}
            {modeBtn('dj', 'DJ', '🎧')}
            {modeBtn('drift', 'Drift', '🌊')}
          </div>
          {/* Global start/stop for seq/cont/drift */}
          {/* Always reserve right-side space so tabs stay centered in all modes */}
          <div className="lg:w-[120px] flex justify-end">
            {(mode === 'sequential' || mode === 'continuous' || mode === 'drift') && (
              <button
                onClick={sa.isPlaying ? handleStop : handleStart}
                disabled={!caption.trim() && !lyrics.trim() && !instrumental}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition-all disabled:opacity-40 ${
                  sa.isPlaying
                    ? 'bg-red-600 hover:bg-red-500 text-white'
                    : 'bg-gradient-to-r from-pink-600 to-violet-600 hover:from-pink-500 hover:to-violet-500 text-white'
                }`}
              >
                {sa.isPlaying ? (
                  <>
                    <Square size={14} /> Stop
                  </>
                ) : mode === 'sequential' ? (
                  <>
                    <Zap size={14} /> Generate
                  </>
                ) : (
                  <>
                    <Zap size={14} /> Start
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {/* ── Sequential / Continuous ── */}
        {(mode === 'sequential' || mode === 'continuous') && <StormStreamView sp={sp} />}

        {/* ── DJ Mode ── */}
        <StormDjModePanel sp={sp} />

        {/* ── Directed Drift panel ── */}
        {mode === 'drift' && <DriftPanel sa={sa} isYue2={isYue2} isSa3={isSa3} />}
      </div>
    </BackendCapabilityGate>
  );
};
