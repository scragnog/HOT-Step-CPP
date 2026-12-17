import React from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight, Zap, Music, FolderSearch, Brain } from 'lucide-react';
import { formatDecimal } from '@/utils/format/format';
import { type BrowserTarget, type PresetForm, type PresetFormSetter } from './presetFormModel';

// Simple inline slider
const Slider: React.FC<{
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  help?: string;
}> = ({ label, value, min, max, step, onChange, help }) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between">
      <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">{label}</label>
      <span className="text-xs text-zinc-500 font-mono">{formatDecimal(value, 2)}</span>
    </div>
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(parseFloat(e.target.value))}
      className="w-full h-1.5 bg-zinc-100 dark:bg-zinc-800 rounded-lg appearance-none cursor-pointer accent-pink-500"
    />
    {help && <p className="text-[10px] text-zinc-600">{help}</p>}
  </div>
);

interface PresetAceSectionProps {
  form: PresetForm;
  setForm: PresetFormSetter;
  groupsExpanded: boolean;
  setGroupsExpanded: (value: boolean) => void;
  adapterFileName: string;
  matchFileName: string;
  onOpenBrowser: (target: BrowserTarget) => void;
}

export function PresetAceSection({
  form,
  setForm,
  groupsExpanded,
  setGroupsExpanded,
  adapterFileName,
  matchFileName,
  onOpenBrowser,
}: PresetAceSectionProps) {
  const { t } = useTranslation();
  return (
    <>
      {/* Adapter Section */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Zap className="w-4 h-4 text-pink-400" />
          {t('lyric.adapter')}
        </div>
        <div className="space-y-2">
          <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
            Adapter Folder
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={form.adapter_path}
              onChange={(e) => setForm((p) => ({ ...p, adapter_path: e.target.value }))}
              placeholder="Folder containing adapter_model.safetensors"
              className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-2 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500 transition-colors"
            />
            <button
              onClick={() => onOpenBrowser('adapter')}
              className="px-2.5 py-2 rounded-lg text-xs font-semibold bg-pink-900/20 text-pink-400 hover:bg-pink-900/30 transition-colors flex items-center gap-1 flex-shrink-0"
            >
              <FolderSearch size={12} /> Browse
            </button>
          </div>
          {form.adapter_path && (
            <span className="text-[10px] text-zinc-500 truncate block" data-tooltip={form.adapter_path}>
              {adapterFileName}
            </span>
          )}
        </div>
        {/* Group Scales */}
        <div className="space-y-2">
          <button
            onClick={() => setGroupsExpanded(!groupsExpanded)}
            className="flex items-center gap-1.5 text-[10px] font-semibold text-zinc-500 hover:text-zinc-700 dark:text-zinc-300 transition-colors uppercase tracking-wider"
          >
            {groupsExpanded ? (
              <ChevronDown className="w-3 h-3" />
            ) : (
              <ChevronRight className="w-3 h-3" />
            )}
            {t('lyric.groupScales')}
          </button>
          {groupsExpanded && (
            <div className="space-y-2 pl-3 border-l-2 border-pink-500/20">
              <Slider
                label="Self-Attn"
                value={form.self_attn}
                min={0}
                max={4}
                step={0.05}
                onChange={(v) => setForm((p) => ({ ...p, self_attn: v }))}
                help="Temporal coherence"
              />
              <Slider
                label="Cross-Attn"
                value={form.cross_attn}
                min={0}
                max={4}
                step={0.05}
                onChange={(v) => setForm((p) => ({ ...p, cross_attn: v }))}
                help="Prompt adherence"
              />
              <Slider
                label="MLP"
                value={form.mlp}
                min={0}
                max={4}
                step={0.05}
                onChange={(v) => setForm((p) => ({ ...p, mlp: v }))}
                help="Timbre/tonal texture"
              />
              <Slider
                label="Cond"
                value={form.cond_embed}
                min={0}
                max={4}
                step={0.05}
                onChange={(v) => setForm((p) => ({ ...p, cond_embed: v }))}
                help="Prompt interpretation"
              />
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-white/5" />

      {/* Planner Adapter (LM) Section — song structure */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Brain className="w-4 h-4 text-violet-400" />
          Planner Adapter (LM)
        </div>
        <div className="space-y-2">
          <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
            Adapter Folder
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={form.lm_adapter_path}
              onChange={(e) => setForm((p) => ({ ...p, lm_adapter_path: e.target.value }))}
              placeholder="Folder containing adapter_model.safetensors — empty = base planner"
              className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-2 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-violet-500 transition-colors"
            />
            <button
              onClick={() => onOpenBrowser('lmAdapter')}
              className="px-2.5 py-2 rounded-lg text-xs font-semibold bg-violet-900/20 text-violet-400 hover:bg-violet-900/30 transition-colors flex items-center gap-1 flex-shrink-0"
            >
              <FolderSearch size={12} /> Browse
            </button>
          </div>
          <p className="text-[10px] text-zinc-600">
            Shapes song structure/phrasing via the 5Hz planner — pairs with the DiT adapter above
            (same trigger word). Strength comes from the global Adapters menu, like the DiT adapter
            scale.
          </p>
        </div>
      </div>

      <div className="border-t border-zinc-200 dark:border-white/5" />

      {/* Reference Track Section */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Music className="w-4 h-4 text-amber-400" />
          {t('lyric.referenceTrack')}
        </div>
        <div className="space-y-2">
          <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
            Reference Audio
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={form.reference_track_path}
              onChange={(e) => setForm((p) => ({ ...p, reference_track_path: e.target.value }))}
              placeholder="Path to reference audio (.wav, .mp3, .flac)"
              className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-2 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-amber-500 transition-colors"
            />
            <button
              onClick={() => onOpenBrowser('reference')}
              className="px-2.5 py-2 rounded-lg text-xs font-semibold bg-amber-900/20 text-amber-400 hover:bg-amber-900/30 transition-colors flex items-center gap-1 flex-shrink-0"
            >
              <FolderSearch size={12} /> Browse
            </button>
          </div>
          {form.reference_track_path && (
            <span
              className="text-[10px] text-zinc-500 truncate block"
              data-tooltip={form.reference_track_path}
            >
              {matchFileName}
            </span>
          )}
        </div>

        <p className="text-[10px] text-zinc-600">Used for timbre conditioning during generation</p>
      </div>
    </>
  );
}
