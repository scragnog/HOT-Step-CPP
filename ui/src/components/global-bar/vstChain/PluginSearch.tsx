import React, { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { Plus, Check, Search } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { vstScanOptions } from '@/queries/global-models/options';
import { plural } from '@/utils/format/plural';
import { useVstChainStore } from '@/stores/vstChainStore';

// ── Plugin Search Dropdown ──────────────────────────────────
// Stays open after adds. Done button closes.

export const PluginSearch: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const { plugins, scanPlugins, addToChain, chain } = useVstChainStore(
    useShallow((s) => ({
      plugins: s.plugins,
      scanPlugins: s.scanPlugins,
      addToChain: s.addToChain,
      chain: s.chain,
    })),
  );
  const scan = useQuery(vstScanOptions());
  const scanning = scan.isFetching;
  const { t } = useTranslation();
  const [filter, setFilter] = useState('');
  const [addedUids, setAddedUids] = useState<Set<string>>(new Set());

  const filtered = useMemo(() => {
    const q = filter.toLowerCase();
    return (plugins || []).filter(
      (p) =>
        !q ||
        p.name.toLowerCase().includes(q) ||
        p.vendor.toLowerCase().includes(q) ||
        p.subcategories.toLowerCase().includes(q),
    );
  }, [plugins, filter]);

  const inChain = useMemo(() => new Set((chain || []).map((p) => p.uid)), [chain]);

  const handleAdd = (plugin: (typeof plugins)[number]) => {
    addToChain(plugin);
    setAddedUids((s) => new Set([...s, plugin.uid]));
  };

  return (
    <div className="space-y-2">
      {/* Search input */}
      <div className="relative">
        <Search size={13} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-zinc-500" />
        <input
          type="text"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Search plugins..."
          autoFocus
          className="w-full pl-8 pr-3 py-1.5 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder-zinc-400 dark:placeholder-zinc-600 focus:border-violet-500/50 focus:ring-1 focus:ring-violet-500/20 outline-none transition-colors"
        />
      </div>

      {/* Plugin list */}
      <div className="max-h-48 overflow-y-auto space-y-0.5 scrollbar-thin">
        {scanning ? (
          <div className="flex items-center gap-2 justify-center py-4 text-zinc-500">
            <span className="w-3 h-3 border-2 border-zinc-500 border-t-transparent rounded-full animate-spin" />
            <span className="text-xs">{t('vst.scanningPlugins')}</span>
          </div>
        ) : filtered.length === 0 ? (
          <div className="text-xs text-zinc-600 text-center py-3 italic">
            {scan.isError ? `Scan failed: ${scan.error.message}` : plugins.length === 0 ? t('vst.noPluginsFound') : t('vst.noMatches')}
          </div>
        ) : (
          filtered.map((plugin) => {
            const already = inChain.has(plugin.uid);
            const justAdded = addedUids.has(plugin.uid);
            return (
              <button
                key={plugin.uid}
                disabled={already}
                onClick={() => !already && handleAdd(plugin)}
                className={`w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left transition-colors ${
                  already
                    ? 'opacity-40 cursor-not-allowed'
                    : 'hover:bg-violet-500/10 cursor-pointer'
                }`}
              >
                {justAdded ? (
                  <Check size={12} className="flex-shrink-0 text-emerald-400" />
                ) : (
                  <Plus
                    size={12}
                    className={`flex-shrink-0 ${already ? 'text-zinc-600' : 'text-violet-400'}`}
                  />
                )}
                <div className="min-w-0 flex-1">
                  <div className="text-xs text-zinc-800 dark:text-zinc-200 truncate">
                    {plugin.name}
                  </div>
                  <div className="text-[10px] text-zinc-500 truncate">
                    {plugin.vendor} · {plugin.subcategories}
                  </div>
                </div>
              </button>
            );
          })
        )}
      </div>

      {/* Modules whose scan crashed or hung; the rest still listed (#429) */}
      {!scanning && !!scan.data?.failed?.length && (
        <div
          className="text-[10px] text-amber-500/80 truncate"
          data-tooltip={scan.data.failed.map((f) => `${f.path}: ${f.error}`).join('\n')}
        >
          {scan.data.failed.length} {plural(scan.data.failed.length, 'module')} failed to scan: {scan.data.failed.map((f) => f.path.split(/[\\/]/).pop()).join(', ')}
        </div>
      )}

      {/* Rescan + Done */}
      <div className="flex items-center justify-between pt-1">
        <button
          onClick={scanPlugins}
          disabled={scanning}
          className="text-[10px] text-zinc-600 hover:text-violet-400 transition-colors"
        >
          {scanning ? t('vst.scanning') : `Rescan (${plugins.length} found)`}
        </button>
        <button
          onClick={onClose}
          className="text-[10px] font-semibold text-violet-400 hover:text-violet-300 transition-colors px-2 py-0.5 rounded-lg hover:bg-violet-500/10"
        >
          {addedUids.size > 0 ? `Done (+${addedUids.size})` : 'Done'}
        </button>
      </div>
    </div>
  );
};
