import React from 'react';
import { useTranslation } from 'react-i18next';
import { ExternalLink, ChevronUp, ChevronDown, Power, Trash2 } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useVstChainStore } from '@/stores/vstChainStore';

// ── Chain Entry Row ─────────────────────────────────────────

export const ChainRow: React.FC<{
  entry: {
    uid: string;
    name: string;
    vendor: string;
    path: string;
    enabled: boolean;
    statePath: string;
  };
  index: number;
  total: number;
}> = ({ entry, index, total }) => {
  const { toggleEnabled, removeFromChain, reorderChain, openGui, openGuiUids, monitoring } =
    useVstChainStore(
      useShallow((s) => ({
        toggleEnabled: s.toggleEnabled,
        removeFromChain: s.removeFromChain,
        reorderChain: s.reorderChain,
        openGui: s.openGui,
        openGuiUids: s.openGuiUids,
        monitoring: s.monitoring,
      })),
    );
  const { t } = useTranslation();
  const guiOpen = openGuiUids.includes(entry.uid);

  return (
    <div
      className={`flex items-center gap-1.5 px-2 py-1.5 rounded-lg border transition-all ${
        entry.enabled
          ? 'bg-violet-500/5 border-violet-500/20'
          : 'bg-zinc-100/50 dark:bg-zinc-800/50 border-zinc-200 dark:border-white/5 opacity-50'
      }`}
    >
      {/* Drag handle placeholder + reorder buttons */}
      <div className="flex flex-col gap-0 flex-shrink-0">
        <button
          onClick={() => reorderChain(index, index - 1)}
          disabled={index === 0}
          className="p-0 text-zinc-600 hover:text-zinc-700 dark:text-zinc-300 disabled:opacity-20 transition-colors"
        >
          <ChevronUp size={10} />
        </button>
        <button
          onClick={() => reorderChain(index, index + 1)}
          disabled={index >= total - 1}
          className="p-0 text-zinc-600 hover:text-zinc-700 dark:text-zinc-300 disabled:opacity-20 transition-colors"
        >
          <ChevronDown size={10} />
        </button>
      </div>

      {/* Order number */}
      <span className="text-[10px] text-zinc-600 font-mono w-3 text-center flex-shrink-0">
        {index + 1}
      </span>

      {/* Plugin name (green dot when its GUI window is open) */}
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5">
          <span className="text-xs text-zinc-800 dark:text-zinc-200 truncate">{entry.name}</span>
          {guiOpen && (
            <span
              data-tooltip="GUI window open"
              className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0"
            />
          )}
        </div>
        <div className="text-[10px] text-zinc-500 truncate">{entry.vendor}</div>
      </div>

      {/* Actions */}
      <button
        onClick={() => openGui(entry)}
        aria-label={
          monitoring
            ? 'Open GUI — restart monitor to apply changes'
            : guiOpen
              ? 'Bring GUI to front'
              : t('vst.openPluginUi')
        } data-tooltip={
          monitoring
            ? 'Open GUI — restart monitor to apply changes'
            : guiOpen
              ? 'Bring GUI to front'
              : t('vst.openPluginUi')
        }
        className={`p-1 rounded transition-colors flex-shrink-0 ${
          guiOpen
            ? 'text-emerald-400 hover:bg-emerald-500/10'
            : 'text-zinc-500 hover:text-violet-400 hover:bg-violet-500/10'
        }`}
      >
        <ExternalLink size={12} />
      </button>

      <button
        onClick={() => toggleEnabled(entry.uid)}
        aria-label={entry.enabled ? 'Disable' : 'Enable'} data-tooltip={entry.enabled ? 'Disable' : 'Enable'}
        className={`p-1 rounded transition-colors flex-shrink-0 ${
          entry.enabled
            ? 'hover:bg-amber-500/10 text-emerald-400 hover:text-amber-400'
            : 'hover:bg-emerald-500/10 text-zinc-600 hover:text-emerald-400'
        }`}
      >
        <Power size={12} />
      </button>

      <button
        onClick={() => removeFromChain(entry.uid)}
        aria-label={t('vst.removeFromChain')} data-tooltip={t('vst.removeFromChain')}
        className="p-1 rounded hover:bg-red-500/10 text-zinc-500 hover:text-red-400 transition-colors flex-shrink-0"
      >
        <Trash2 size={11} />
      </button>
    </div>
  );
};
