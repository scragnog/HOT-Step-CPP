import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { BookmarkPlus, Check } from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import { useVstChainStore } from '@/stores/vstChainStore';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { HintButton } from '@/components/shared/controls/HintButton';
import { PresetSyncNotices } from '@/components/shared/feedback/PresetSyncNotices';

const ACCENT = 'violet' as const;

// ── Preset Manager ──────────────────────────────────────────
// Save / load / delete named chain snapshots (server-side, keyed by id).

export const PresetManager: React.FC = () => {
  const { presetSnapshot, presetCollection, savePreset, loadPreset, deletePreset, chain } =
    useVstChainStore(
      useShallow((s) => ({
        presetSnapshot: s.presetSnapshot,
        presetCollection: s.presetCollection,
        savePreset: s.savePreset,
        loadPreset: s.loadPreset,
        deletePreset: s.deletePreset,
        chain: s.chain,
      })),
    );
  const { t } = useTranslation();
  const [saving, setSaving] = useState(false);
  const [newName, setNewName] = useState('');
  // Two presets may share a name: number the repeats so both can be chosen.
  const options = presetSnapshot.entries.map((e, i, all) => {
    const before = all.slice(0, i).filter((x) => x.body.name === e.body.name).length;
    return {
      value: e.key,
      label: before ? `${e.body.name} (${before + 1})` : e.body.name,
      busy: e.status !== 'saved',
    };
  });
  const hasNotices =
    !!presetSnapshot.loadError ||
    presetSnapshot.importConflicts.length > 0 ||
    presetSnapshot.entries.some((e) => e.error);

  const handleSave = () => {
    const name = newName.trim();
    if (!name) return;
    savePreset(name);
    setNewName('');
    setSaving(false);
  };

  if (options.length === 0 && !saving && chain.length === 0 && !hasNotices) return null;

  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1.5 flex-wrap">
        {options.length > 0 && (
          <StyledSelect
            accent={ACCENT}
            size="sm"
            value=""
            onChange={(key) => {
              if (key) loadPreset(key);
            }}
            options={options.map((o) => ({ value: o.value, label: o.label }))}
            placeholder={t('vst.loadPreset')}
            title={t('vst.loadPresetInfo')}
            aria-label={t('vst.loadPreset')}
            className="flex-1 min-w-0"
          />
        )}

        {options.length > 0 && (
          <StyledSelect
            accent={ACCENT}
            size="sm"
            value=""
            onChange={(key) => {
              if (key) void deletePreset(key);
            }}
            options={options
              .filter((o) => !o.busy)
              .map((o) => ({ value: o.value, label: `✕ ${o.label}` }))}
            placeholder={t('vst.deletePreset')}
            title={t('vst.deletePresetInfo')}
            aria-label={t('vst.deletePreset')}
            className="flex-1 min-w-0"
          />
        )}

        {chain.length > 0 &&
          (saving ? (
            <div className="flex items-center gap-1 flex-1 min-w-0">
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') handleSave();
                  if (e.key === 'Escape') setSaving(false);
                }}
                placeholder="Preset name…"
                autoFocus
                className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-zinc-100 dark:bg-zinc-800 border border-violet-500/40 text-[10px] text-zinc-800 dark:text-zinc-200 placeholder-zinc-500 outline-none"
              />
              <button
                onClick={handleSave}
                disabled={!newName.trim()}
                className="p-1 rounded text-emerald-400 hover:text-emerald-300 disabled:opacity-30 transition-colors"
              >
                <Check size={12} />
              </button>
            </div>
          ) : (
            <HintButton
              label={t('vst.saveChainPreset', 'Save current chain as preset')}
              info={t(
                'vst.saveChainPresetInfo',
                'Stores the current plugin order and settings under a name you can reload later.',
              )}
              ariaLabel={t('vst.savePreset', 'Save preset')}
              onClick={() => setSaving(true)}
              rootClassName="flex-shrink-0"
              className="p-1.5 rounded-lg hover:bg-violet-500/10 text-zinc-500 hover:text-violet-400 transition-colors flex-shrink-0"
            >
              <BookmarkPlus size={12} />
            </HintButton>
          ))}
      </div>
      <PresetSyncNotices
        collection={presetCollection}
        snapshot={presetSnapshot}
        labelOf={(b) => b.name}
      />
    </div>
  );
};
