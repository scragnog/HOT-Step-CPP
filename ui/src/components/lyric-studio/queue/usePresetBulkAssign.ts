/**
 * usePresetBulkAssign.ts — the "Assign Presets" mode of the Lyric Studio bulk
 * panel: the adapter/reference/planner-adapter fields, the four group scales,
 * and the one loop that upserts them onto every selected album.
 *
 * Split out of `QueuePanel.tsx`. The panel keeps the
 * query that supplies `presetMap`; this hook owns the form, the write and the
 * file picker, because the picker fills the two paths the form owns.
 *
 * `upsertPreset` is a FULL overwrite server-side, so the loop starts from each
 * album's existing preset: applying one field must never wipe the others.
 */
import { useState } from 'react';
import { lireekApi } from '@/services/lireekApi';
import type { AlbumPreset } from '@/services/lireekApi';
import { logError } from '@/utils/log';
import { plural } from '@/utils/format/plural';

interface PresetBulkAssignOptions {
  presetMap: Map<number, AlbumPreset>;
  selected: Set<number>;
  setSelected: React.Dispatch<React.SetStateAction<Set<number>>>;
  showToast?: (msg: string) => void;
  /** Re-read the presets after a successful sweep. */
  onApplied: () => Promise<void> | void;
}

export type PresetBulkAssignState = ReturnType<typeof usePresetBulkAssign>;

export function usePresetBulkAssign({
  presetMap,
  selected,
  setSelected,
  showToast,
  onApplied,
}: PresetBulkAssignOptions) {
  const [applying, setApplying] = useState(false);
  const [adapterPath, setAdapterPath] = useState('');
  const [matcheringPath, setMatcheringPath] = useState('');
  const [selfAttn, setSelfAttn] = useState(1.0);
  const [crossAttn, setCrossAttn] = useState(1.0);
  const [mlp, setMlp] = useState(1.0);
  const [condEmbed, setCondEmbed] = useState(1.0);
  const [groupsExpanded, setGroupsExpanded] = useState(false);
  const [presetFilter, setPresetFilter] = useState('');
  // Planner-LM adapter bulk assignment (local HOT-Step feature)
  const [lmAdapterPath, setLmAdapterPath] = useState('');
  // Which file picker is open, and which field it fills.
  const [browserOpen, setBrowserOpen] = useState(false);
  const [browserTarget, setBrowserTarget] = useState<'adapter' | 'matchering'>('adapter');
  const openBrowser = (target: 'adapter' | 'matchering') => {
    setBrowserTarget(target);
    setBrowserOpen(true);
  };
  const closeBrowser = () => setBrowserOpen(false);
  const pickBrowserPath = (path: string) => {
    if (browserTarget === 'adapter') setAdapterPath(path);
    else setMatcheringPath(path);
    setBrowserOpen(false);
  };

  const applyPresets = async () => {
    if (selected.size === 0) return;
    const hasAdapter = adapterPath.trim().length > 0;
    const hasRef = matcheringPath.trim().length > 0;
    const hasLm = lmAdapterPath.trim().length > 0;
    if (!hasAdapter && !hasRef && !hasLm) {
      showToast?.('Set at least one field (adapter, reference, or planner adapter) to apply');
      return;
    }

    setApplying(true);
    let success = 0,
      failed = 0;
    for (const lsId of Array.from(selected)) {
      try {
        // upsertPreset is a FULL overwrite server-side — start from the album's
        // existing preset so applying one field never wipes the others.
        const existing = presetMap.get(lsId);
        const params: Parameters<typeof lireekApi.upsertPreset>[1] = {
          adapter_path: existing?.adapter_path,
          adapter_group_scales: existing?.adapter_group_scales,
          reference_track_path: existing?.reference_track_path,
          lm_adapter_path: existing?.lm_adapter_path,
          lm_adapter_scale: existing?.lm_adapter_scale,
        };
        if (hasAdapter) {
          params.adapter_path = adapterPath.trim();
          params.adapter_group_scales = {
            self_attn: selfAttn,
            cross_attn: crossAttn,
            mlp,
            cond_embed: condEmbed,
          };
        }
        if (hasRef) params.reference_track_path = matcheringPath.trim();
        if (hasLm) params.lm_adapter_path = lmAdapterPath.trim();
        await lireekApi.upsertPreset(lsId, params);
        success++;
      } catch (err) {
        failed++;
        logError('usePresetBulkAssign', `Failed to upsert preset for ls_id=${lsId}:`, err);
      }
    }
    showToast?.(
      failed === 0
        ? `Applied presets to ${success} ${plural(success, 'album')}`
        : `Applied to ${success}, failed ${failed}`,
    );
    setSelected(new Set());
    await onApplied();
    setApplying(false);
  };

  return {
    applying,
    adapterPath,
    setAdapterPath,
    matcheringPath,
    setMatcheringPath,
    selfAttn,
    setSelfAttn,
    crossAttn,
    setCrossAttn,
    mlp,
    setMlp,
    condEmbed,
    setCondEmbed,
    groupsExpanded,
    setGroupsExpanded,
    presetFilter,
    setPresetFilter,
    lmAdapterPath,
    setLmAdapterPath,
    browserOpen,
    browserTarget,
    openBrowser,
    closeBrowser,
    pickBrowserPath,
    handleApplyPresets: applyPresets,
  };
}
