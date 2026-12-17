// VstChainDropdown.tsx — VST3 Post-Processing chain panel for the global bar
//
// Shows the plugin chain, lets you add/remove/reorder plugins,
// toggle enable/disable, and launch native plugin GUIs.
//
// Changes over stock:
//   - PluginSearch stays open after add; shows added count; Done button
//   - ChainRow: green dot when GUI open, restart-to-apply hint while monitoring
//   - Pending changes banner when monitor is running and a GUI was opened
//   - Preset section: save / load / delete named chain snapshots
//   - Status poll lives in MonitorBar now (no own interval here)

import React, { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Plus, Headphones, Square, RefreshCw, AlertTriangle } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useVstChainStore } from '@/stores/vstChainStore';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { HintButton } from '@/components/shared/controls/HintButton';
import { usePlaybackSelector, togglePlay } from '@/stores/playbackStore';
import { formatClock } from '@/utils/format/format';
import { PluginSearch } from './vstChain/PluginSearch';
import { PresetManager } from './vstChain/PresetManager';
import { ChainRow } from './vstChain/ChainRow';

// ── Main Dropdown ───────────────────────────────────────────

export const VstChainDropdown: React.FC = () => {
  const {
    chain,
    chainLoaded,
    loadChain,
    monitoring,
    startMonitor,
    stopMonitor,
    restartMonitor,
    monitorPosition,
    monitorDuration,
    seekMonitor,
    pendingGuiChanges,
  } = useVstChainStore(
    useShallow((s) => ({
      chain: s.chain,
      chainLoaded: s.chainLoaded,
      loadChain: s.loadChain,
      monitoring: s.monitoring,
      startMonitor: s.startMonitor,
      stopMonitor: s.stopMonitor,
      restartMonitor: s.restartMonitor,
      monitorPosition: s.monitorPosition,
      monitorDuration: s.monitorDuration,
      seekMonitor: s.seekMonitor,
      pendingGuiChanges: s.pendingGuiChanges,
    })),
  );
  const currentTrack = usePlaybackSelector((s) => s.currentTrack);
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const loadPresets = useVstChainStore((s) => s.loadPresets);
  const presetsVisible = useVstChainStore(
    (s) =>
      s.presetSnapshot.entries.length > 0 ||
      s.presetSnapshot.importConflicts.length > 0 ||
      !!s.presetSnapshot.loadError,
  );
  useEffect(() => {
    void loadPresets();
  }, [loadPresets]);
  const [showSearch, setShowSearch] = useState(false);
  const [restarting, setRestarting] = useState(false);
  const { t } = useTranslation();

  useEffect(() => {
    if (!chainLoaded) loadChain();
  }, [chainLoaded, loadChain]);

  const safeChain = chain || [];
  const enabledCount = safeChain.filter((p) => p.enabled).length;
  const hasTrack = !!currentTrack?.audioUrl;

  const handleMonitorToggle = async () => {
    if (monitoring) {
      await stopMonitor();
    } else if (hasTrack) {
      // Pause browser playback to avoid double audio
      if (isPlaying) togglePlay();
      await startMonitor(currentTrack!.audioUrl);
    }
  };

  const handleRestart = async () => {
    setRestarting(true);
    await restartMonitor();
    setRestarting(false);
  };

  return (
    <div className="space-y-3">
      {/* Presets */}
      {(safeChain.length > 0 || presetsVisible) && (
        <div className="space-y-1">
          <ParamLabel
            label="Presets"
            underline={false}
            className="text-[10px] text-zinc-500 uppercase tracking-wider font-medium"
            info={t('vst.presetsInfo')}
          />
          <PresetManager />
        </div>
      )}

      {/* Pending changes banner — GUI was opened while monitoring */}
      {monitoring && pendingGuiChanges && (
        <div className="flex items-center gap-2 px-2.5 py-2 rounded-lg bg-amber-500/10 border border-amber-500/20">
          <AlertTriangle size={12} className="text-amber-400 flex-shrink-0" />
          <span className="text-[10px] text-amber-300 flex-1 leading-relaxed">
            GUI changes won't be heard until the monitor restarts — it loads state files at startup.
          </span>
          <button
            onClick={handleRestart}
            disabled={restarting}
            className="flex items-center gap-1 text-[10px] font-semibold text-amber-300 hover:text-amber-200 transition-colors flex-shrink-0 disabled:opacity-50"
          >
            <RefreshCw size={11} className={restarting ? 'animate-spin' : ''} />
            {restarting ? 'Restarting…' : 'Restart'}
          </button>
        </div>
      )}

      {/* Current chain */}
      {safeChain.length > 0 ? (
        <div className="space-y-1">
          <div className="flex items-center justify-between">
            <ParamLabel
              label={`Plugin Chain (${enabledCount}/${safeChain.length} active)`}
              underline={false}
              className="text-[10px] text-zinc-500 uppercase tracking-wider font-medium"
              info="VST3 plugins are applied to the generated audio in chain order. Open a plugin's native UI with the link icon to configure it — settings are saved automatically when you close that window."
            />
            {monitoring && !pendingGuiChanges && (
              <HintButton
                onClick={handleRestart}
                disabled={restarting}
                label={t('vst.restartMonitor', 'Restart monitor')}
                info={t(
                  'vst.restartMonitorInfo',
                  'Restarts the monitor so it reloads plugin state after settings changed.',
                )}
                ariaLabel={t('vst.reload', 'Reload')}
                className="flex items-center gap-1 text-[10px] text-zinc-500 hover:text-violet-400 transition-colors disabled:opacity-50"
              >
                <RefreshCw size={10} className={restarting ? 'animate-spin' : ''} />
                reload
              </HintButton>
            )}
          </div>
          {safeChain.map((entry, i) => (
            <ChainRow key={entry.uid} entry={entry} index={i} total={safeChain.length} />
          ))}
        </div>
      ) : (
        <div className="text-xs text-zinc-500 italic text-center py-2">
          {t('vst.noPluginsInChain')}
        </div>
      )}

      {/* Monitor button */}
      {enabledCount > 0 && (
        <button
          onClick={handleMonitorToggle}
          disabled={!monitoring && !hasTrack}
          className={`w-full flex items-center justify-center gap-2 px-3 py-2.5 text-xs font-semibold rounded-xl border transition-all ${
            monitoring
              ? 'bg-violet-500/15 border-violet-500/40 text-violet-300 hover:bg-violet-500/25'
              : hasTrack
                ? 'bg-zinc-100 dark:bg-zinc-800 border-zinc-300 dark:border-white/10 text-zinc-600 dark:text-zinc-400 hover:border-violet-500/30 hover:text-violet-400'
                : 'bg-zinc-100/50 dark:bg-zinc-800/50 border-zinc-200 dark:border-white/5 text-zinc-600 cursor-not-allowed'
          }`}
        >
          {monitoring ? (
            <>
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-violet-400 opacity-75" />
                <span className="relative inline-flex rounded-full h-2 w-2 bg-violet-500" />
              </span>
              <Square size={12} />
              {t('vst.stopMonitor')}
            </>
          ) : (
            <>
              <Headphones size={14} />
              {hasTrack ? t('vst.monitorWithVst') : t('vst.playTrackFirst')}
            </>
          )}
        </button>
      )}

      {/* Transport bar during monitoring (MonitorBar is the persistent version) */}
      {monitoring && (monitorDuration ?? 0) > 0 && (
        <div className="space-y-1">
          <input
            type="range"
            min={0}
            max={monitorDuration}
            step={0.5}
            value={monitorPosition ?? 0}
            onChange={(e) => seekMonitor(parseFloat(e.target.value))}
            className="w-full h-1.5 rounded-full appearance-none cursor-pointer"
            style={{
              background: `linear-gradient(to right, rgb(139 92 246) ${((monitorPosition ?? 0) / monitorDuration) * 100}%, rgb(63 63 70) ${((monitorPosition ?? 0) / monitorDuration) * 100}%)`,
            }}
          />
          <div className="flex justify-between text-[10px] text-zinc-500 font-mono">
            <span>{formatClock(monitorPosition ?? 0)}</span>
            <span>{formatClock(monitorDuration)}</span>
          </div>
        </div>
      )}

      {/* Add plugin */}
      {showSearch ? (
        <div className="border-t border-zinc-200 dark:border-white/5 pt-2">
          <PluginSearch onClose={() => setShowSearch(false)} />
        </div>
      ) : (
        <button
          onClick={() => setShowSearch(true)}
          className="w-full flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold rounded-xl bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 border border-zinc-300 dark:border-white/10 hover:border-violet-500/30 hover:text-violet-400 transition-all"
        >
          <Plus size={14} /> {t('vst.addPlugin')}
        </button>
      )}
    </div>
  );
};

// ── Badge ───────────────────────────────────────────────────
