/**
 * PresetsConfig.tsx — the "Assign Presets" mode's settings strip.
 *
 * Split out of `QueuePanel.tsx`. It renders the completeness
 * counts, the album filter, the adapter and reference-track pickers and the
 * four group scales; `usePresetBulkAssign` still owns every value and the write.
 */

import React from 'react';
import { ChevronDown, ChevronRight, FolderSearch, Music, Search, X, Zap } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { formatDecimal } from '@/utils/format/format';

export interface PresetsConfigProps {
  stats: { complete: number; partial: number; missing: number };
  filter: string;
  onFilter: (value: string) => void;
  adapter: { path: string; name: string };
  onAdapterPath: (value: string) => void;
  reference: { path: string; name: string };
  onReferencePath: (value: string) => void;
  onBrowse: (target: 'adapter' | 'matchering') => void;
  groupsExpanded: boolean;
  onGroupsExpanded: (value: boolean) => void;
  scales: {
    selfAttn: number;
    setSelfAttn: (value: number) => void;
    crossAttn: number;
    setCrossAttn: (value: number) => void;
    mlp: number;
    setMlp: (value: number) => void;
    condEmbed: number;
    setCondEmbed: (value: number) => void;
  };
  lmAdapterPath: string;
  onLmAdapterPath: (value: string) => void;
  lmAdapterList: Array<{ path: string; name: string }>;
}

export const PresetsConfig: React.FC<PresetsConfigProps> = ({
  stats,
  filter,
  onFilter,
  adapter,
  onAdapterPath,
  reference,
  onReferencePath,
  onBrowse,
  groupsExpanded,
  onGroupsExpanded,
  scales,
  lmAdapterPath,
  onLmAdapterPath,
  lmAdapterList,
}) => {
  const { t } = useTranslation();
  return (
    <div className="px-6 pt-3 pb-2 space-y-3 border-b border-zinc-200 dark:border-white/5">
      <div className="flex items-center gap-3 text-[10px] font-semibold">
        <span className="text-green-400">{stats.complete} ✓ complete</span>
        <span className="text-amber-400">{stats.partial} ⚠ partial</span>
        <span className="text-red-400">{stats.missing} ✕ missing</span>
      </div>
      <div className="relative">
        <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500 pointer-events-none" />
        <input
          type="text"
          value={filter}
          onChange={(e) => onFilter(e.target.value)}
          placeholder="Filter by artist or album…"
          className="w-full bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500/50 transition-colors"
        />
        {filter && (
          <button
            onClick={() => onFilter('')}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-0.5 rounded hover:bg-white/10 text-zinc-500 hover:text-white transition-colors"
          >
            <X className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* Adapter path */}
      <div className="space-y-1.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
          <Zap className="w-3.5 h-3.5 text-pink-400" /> Adapter to Apply
        </div>
        <div className="flex gap-2">
          <input
            type="text"
            value={adapter.path}
            onChange={(e) => onAdapterPath(e.target.value)}
            placeholder="Path to .safetensors adapter file"
            className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500 transition-colors"
          />
          <button
            onClick={() => onBrowse('adapter')}
            className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-pink-900/20 text-pink-400 hover:bg-pink-900/30 transition-colors flex items-center gap-1 flex-shrink-0"
          >
            <FolderSearch size={12} /> Browse
          </button>
        </div>
        {adapter.path && (
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-pink-900/30 text-pink-400">
              ADAPTER
            </span>
            <span className="text-[10px] text-zinc-500 truncate" data-tooltip={adapter.path}>
              {adapter.name}
            </span>
          </div>
        )}
      </div>

      {/* Group scales for bulk preset assignment */}
      {adapter.path && (
        <div className="space-y-1">
          <button
            onClick={() => onGroupsExpanded(!groupsExpanded)}
            className="flex items-center gap-1.5 text-[10px] font-semibold text-zinc-500 hover:text-zinc-700 dark:text-zinc-300 transition-colors uppercase tracking-wider"
          >
            {groupsExpanded ? (
              <ChevronDown className="w-3 h-3" />
            ) : (
              <ChevronRight className="w-3 h-3" />
            )}
            Group Scales
          </button>
          {groupsExpanded && (
            <div className="space-y-1 pl-3 border-l-2 border-pink-500/20">
              <EditableSlider
                label="Self-Attn"
                value={scales.selfAttn}
                min={0}
                max={4}
                step={0.05}
                onChange={scales.setSelfAttn}
                formatDisplay={(v) => formatDecimal(v, 2)}
              />
              <EditableSlider
                label="Cross-Attn"
                value={scales.crossAttn}
                min={0}
                max={4}
                step={0.05}
                onChange={scales.setCrossAttn}
                formatDisplay={(v) => formatDecimal(v, 2)}
              />
              <EditableSlider
                label="MLP"
                value={scales.mlp}
                min={0}
                max={4}
                step={0.05}
                onChange={scales.setMlp}
                formatDisplay={(v) => formatDecimal(v, 2)}
              />
              <EditableSlider
                label="Cond"
                value={scales.condEmbed}
                min={0}
                max={4}
                step={0.05}
                onChange={scales.setCondEmbed}
                formatDisplay={(v) => formatDecimal(v, 2)}
              />
            </div>
          )}
        </div>
      )}

      {/* Planner-LM adapter (song structure) */}
      <div className="space-y-1.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
          <Zap className="w-3.5 h-3.5 text-violet-400" />
          <ParamLabel
            label={t('lyric.plannerAdapterApply')}
            info={t('lyric.plannerAdapterApplyInfo')}
          />
        </div>
        <StyledSelect
          accent="pink"
          value={lmAdapterPath}
          onChange={onLmAdapterPath}
          options={[
            { value: '', label: t('lyric.keepExistingLmAdapter') },
            ...lmAdapterList.map((a) => ({ value: a.path, label: a.name })),
          ]}
          className="w-full"
        />
      </div>

      {/* Reference track */}
      <div className="space-y-1.5">
        <div className="flex items-center gap-2 text-xs font-semibold text-zinc-700 dark:text-zinc-300">
          <Music className="w-3.5 h-3.5 text-amber-400" /> Reference Track to Apply
        </div>
        <div className="flex gap-2">
          <input
            type="text"
            value={reference.path}
            onChange={(e) => onReferencePath(e.target.value)}
            placeholder="Path to reference audio (.wav, .mp3, .flac)"
            className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-1.5 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-amber-500 transition-colors"
          />
          <button
            onClick={() => onBrowse('matchering')}
            className="px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-amber-900/20 text-amber-400 hover:bg-amber-900/30 transition-colors flex items-center gap-1 flex-shrink-0"
          >
            <FolderSearch size={12} /> Browse
          </button>
        </div>
        {reference.path && (
          <div className="flex items-center gap-2">
            <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-amber-900/30 text-amber-400">
              REF
            </span>
            <span className="text-[10px] text-zinc-500 truncate" data-tooltip={reference.path}>
              {reference.name}
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
