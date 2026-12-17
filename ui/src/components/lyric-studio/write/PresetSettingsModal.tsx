import { useMutation, useQuery } from '@tanstack/react-query';
import { snapshotOptions } from '@/queries/cover-lyrics/reads';
import type { AlbumPreset } from '@/services/lireekApi';
import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { X, Save, Loader2 } from 'lucide-react';
import { lireekApi, type Mm3PresetAdapter } from '@/services/lireekApi';
import { FileBrowserModal } from '@/components/shared/overlays/FileBrowserModal';
import { useBackendStore } from '@/stores/backendStore';
import { MM3_BACKEND_ID } from '@/utils/lyrics/captionForBackend';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { baseName } from '@/utils/paths/baseName';
import { tailPath } from '@/utils/paths/tailPath';
import {
  DEFAULT_FORM,
  stripWeightsFile,
  type BrowserTarget,
  type PresetForm,
} from './presetFormModel';
import { PresetAceSection } from './PresetAceSection';
import { PresetMm3Section, PresetYue2Section } from './PresetBackendSections';

interface PresetSettingsModalProps {
  isOpen: boolean;
  lyricsSetId: number;
  albumName: string;
  onClose: () => void;
  showToast: (msg: string) => void;
}

export const PresetSettingsModal: React.FC<PresetSettingsModalProps> = ({
  isOpen,
  lyricsSetId,
  albumName,
  onClose,
  showToast,
}) => {
  const [form, setForm] = useState<PresetForm>(DEFAULT_FORM);
  const { t } = useTranslation();
  const presetQuery = useQuery({
    ...snapshotOptions<{ preset: AlbumPreset | null }>(
      'lireek',
      `/lireek/lyrics-sets/${lyricsSetId}/preset`,
    ),
    enabled: isOpen,
  });
  const loading = presetQuery.isPending;

  const [groupsExpanded, setGroupsExpanded] = useState(false);
  const [browserOpen, setBrowserOpen] = useState(false);
  const [browserTarget, setBrowserTarget] = useState<BrowserTarget>('adapter');
  // MM3 mode shows the MM3 adapter for this album instead of the two ACE
  // adapters (2026-09-11): the preset row is shared, the backends' adapters
  // are not interchangeable, so each mode edits its own column.
  const mm3Mode = useBackendStore((s) => s.activeBackendId) === MM3_BACKEND_ID;
  const yue2Mode = useBackendStore((s) => s.activeBackendId) === YUE2_BACKEND_ID;
  // The installed YuE2 adapters, straight off the catalogue the global picker
  // reads — there is no per-album lookup route for YuE2 the way there is for
  // MM3, and the catalogue already records each file's half and trigger.
  const yue2Catalogue = useBackendStore((s) => s.models[YUE2_BACKEND_ID] ?? null);
  const fetchBackendModels = useBackendStore((s) => s.fetchModels);
  const selectModels = useBackendStore((s) => s.selectModels);
  useEffect(() => {
    if (yue2Mode && !yue2Catalogue) void fetchBackendModels(YUE2_BACKEND_ID);
  }, [yue2Mode, yue2Catalogue, fetchBackendModels]);
  const mm3Query = useQuery({
    ...snapshotOptions<{
      datasetSlug: string | null;
      candidates: Mm3PresetAdapter[];
      others: Mm3PresetAdapter[];
    }>('lireek', `/training/lyrics-sets/${lyricsSetId}/mm3-adapters`),
    enabled: isOpen && mm3Mode,
  });
  const mm3Adapters = mm3Query.data ?? null;

  // Repointing which folder the two YuE2 halves are picked from — same folder
  // scan the global Adapters picker uses (Yue2LmAdapterDropdown), so adapters
  // moved into a subfolder (e.g. .../refined) show up here too.
  const [yue2Folder, setYue2Folder] = useState('');
  const [yue2FolderBusy, setYue2FolderBusy] = useState(false);
  const [yue2FolderNote, setYue2FolderNote] = useState<string | null>(null);
  // Seed the editable folder from the catalogue's saved default. Render-time,
  // keyed on that value: a catalogue refetch that returns the same folder
  // leaves whatever the user typed alone.
  const savedFolder = (yue2Catalogue?.defaults as Record<string, unknown> | undefined)
    ?.lmAdapterFolder;
  const [seededFolder, setSeededFolder] = useState<string | null>(null);
  if (typeof savedFolder === 'string' && savedFolder !== seededFolder) {
    setSeededFolder(savedFolder);
    setYue2Folder(savedFolder);
  }

  const scanYue2Folder = async (dir: string) => {
    const trimmed = dir.trim();
    setYue2Folder(dir);
    setYue2FolderBusy(true);
    setYue2FolderNote(null);
    const ok = await selectModels({ lmAdapterFolder: trimmed }, YUE2_BACKEND_ID);
    setYue2FolderBusy(false);
    if (!ok) {
      setYue2FolderNote(
        t(
          'lyric.yue2AdapterFolderFailed',
          'That folder could not be used. It needs a full path to a folder that exists.',
        ),
      );
      return;
    }
    // selectModels already refetched the catalogue — read it fresh rather than
    // the stale closure over this render's yue2Catalogue.
    const cat = useBackendStore.getState().models[YUE2_BACKEND_ID];
    const meta = cat?.lmAdapterMeta ?? {};
    const all = cat?.lmAdapters ?? [];
    const norm = (p: string) => p.toLowerCase().replace(/\\/g, '/');
    const folderNorm = norm(trimmed);
    const inFolder = all.filter((p) => norm(p).startsWith(folderNorm));
    const pickBest = (half: 'ar' | 'nar'): string | null => {
      const candidates = inFolder.filter(
        (p) => (meta[p] as { kind?: string } | undefined)?.kind === half,
      );
      if (candidates.length === 0) return null;
      return candidates.reduce((best, p) => {
        const bestSteps = (meta[best] as { steps?: number } | undefined)?.steps ?? -1;
        const pSteps = (meta[p] as { steps?: number } | undefined)?.steps ?? -1;
        return pSteps > bestSteps ? p : best;
      }, candidates[0]);
    };
    const arPick = pickBest('ar');
    const narPick = pickBest('nar');
    setForm((p) => ({
      ...p,
      yue2_ar_adapter_path: arPick ?? p.yue2_ar_adapter_path,
      yue2_nar_adapter_path: narPick ?? p.yue2_nar_adapter_path,
    }));
    if (!arPick && !narPick) {
      setYue2FolderNote(
        t('lyric.yue2AdapterFolderNoneFound', 'No AR/NAR adapter found under that folder.'),
      );
    }
  };

  // Load the existing preset. Render-time adjustment keyed on the query
  // answer: the first render that has one seeds the form, a different answer
  // (another album, a refetch) re-seeds it, and later keystrokes are untouched.
  const presetAnswer = isOpen ? (presetQuery.data ?? null) : null;
  const [seededPreset, setSeededPreset] = useState<{ preset: AlbumPreset | null } | null>(null);
  if (presetAnswer && presetAnswer !== seededPreset) {
    setSeededPreset(presetAnswer);
    const preset = presetAnswer.preset;
    setForm(
      preset
        ? {
            adapter_path: preset.adapter_path || '',
            self_attn: preset.adapter_group_scales?.self_attn ?? 1.0,
            cross_attn: preset.adapter_group_scales?.cross_attn ?? 1.0,
            mlp: preset.adapter_group_scales?.mlp ?? 1.0,
            cond_embed: preset.adapter_group_scales?.cond_embed ?? 1.0,
            reference_track_path: preset.reference_track_path || '',
            lm_adapter_path: preset.lm_adapter_path || '',
            mm3_adapter_path: preset.mm3_adapter_path || '',
            yue2_ar_adapter_path: preset.yue2_ar_adapter_path || '',
            yue2_nar_adapter_path: preset.yue2_nar_adapter_path || '',
          }
        : DEFAULT_FORM,
    );
  }

  const saveMut = useMutation({
    mutationFn: () =>
      lireekApi.upsertPreset(lyricsSetId, {
        // Normalise typed/pasted file paths to their folder on the way out too.
        adapter_path: stripWeightsFile(form.adapter_path) || undefined,
        adapter_group_scales: {
          self_attn: form.self_attn,
          cross_attn: form.cross_attn,
          mlp: form.mlp,
          cond_embed: form.cond_embed,
        },
        reference_track_path: form.reference_track_path || undefined,
        lm_adapter_path: stripWeightsFile(form.lm_adapter_path) || undefined,
        mm3_adapter_path: form.mm3_adapter_path || undefined,
        yue2_ar_adapter_path: form.yue2_ar_adapter_path || undefined,
        yue2_nar_adapter_path: form.yue2_nar_adapter_path || undefined,
      }),
    onSuccess: () => {
      showToast('Preset saved');
      onClose();
    },
  });

  const clearMut = useMutation({
    mutationFn: () => lireekApi.deletePreset(lyricsSetId),
    onSuccess: () => {
      setForm(DEFAULT_FORM);
      showToast('Preset cleared');
      onClose();
    },
  });

  const saving = saveMut.isPending || clearMut.isPending;
  const save = () => saveMut.mutate();
  const clear = () => clearMut.mutate();

  if (!isOpen) return null;

  // Last two path segments — for a per-run folder that reads "artist/stamp",
  // which is the part a human recognises.
  const adapterFileName = form.adapter_path ? tailPath(form.adapter_path, 2) : '';
  const matchFileName = form.reference_track_path ? baseName(form.reference_track_path) : '';
  const openBrowser = (target: BrowserTarget) => {
    setBrowserTarget(target);
    setBrowserOpen(true);
  };

  return (
    <>
      <div
        className="fixed inset-0 z-50 bg-black/30 dark:bg-black/60 backdrop-blur-sm"
        onClick={onClose}
      />
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
        <div
          className="w-full max-w-lg rounded-2xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 shadow-2xl pointer-events-auto"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-200 dark:border-white/5">
            <div>
              <h2 className="text-base font-bold text-white">{t('lyric.albumPreset')}</h2>
              <p className="text-xs text-zinc-500 mt-0.5">{albumName || 'Top Songs'}</p>
            </div>
            <button
              onClick={onClose}
              className="p-2 rounded-lg hover:bg-white/5 text-zinc-600 dark:text-zinc-400 hover:text-white transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Content */}
          <div className="px-6 py-5 space-y-5 max-h-[70vh] overflow-y-auto">
            {presetQuery.isError && !presetQuery.data ? (
              <QueryError error={presetQuery.error} onRetry={() => void presetQuery.refetch()} />
            ) : loading ? (
              <div className="flex min-h-[240px] items-center justify-center">
                <Loader2 className="w-6 h-6 text-zinc-500 animate-spin" />
              </div>
            ) : yue2Mode ? (
              <PresetYue2Section
                form={form}
                setForm={setForm}
                yue2Folder={yue2Folder}
                setYue2Folder={setYue2Folder}
                yue2FolderBusy={yue2FolderBusy}
                yue2FolderNote={yue2FolderNote}
                scanYue2Folder={scanYue2Folder}
                yue2Catalogue={yue2Catalogue}
                onOpenBrowser={openBrowser}
              />
            ) : mm3Mode ? (
              <PresetMm3Section form={form} setForm={setForm} mm3Adapters={mm3Adapters} />
            ) : (
              <PresetAceSection
                form={form}
                setForm={setForm}
                groupsExpanded={groupsExpanded}
                setGroupsExpanded={setGroupsExpanded}
                adapterFileName={adapterFileName}
                matchFileName={matchFileName}
                onOpenBrowser={openBrowser}
              />
            )}
          </div>

          {/* Footer */}
          {!loading && (
            <div className="flex items-center justify-between px-6 py-4 border-t border-zinc-200 dark:border-white/5">
              <button
                onClick={clear}
                disabled={saving}
                className="px-4 py-2 rounded-lg text-xs text-zinc-600 dark:text-zinc-400 hover:text-red-400 hover:bg-red-500/10 transition-colors disabled:opacity-50"
              >
                {t('lyric.clearPreset')}
              </button>
              <div className="flex items-center gap-2">
                <button
                  onClick={onClose}
                  className="px-4 py-2 rounded-lg text-sm text-zinc-600 dark:text-zinc-400 hover:bg-white/5 transition-colors"
                >
                  {t('common.cancel')}
                </button>
                <button
                  onClick={save}
                  disabled={saving}
                  className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-pink-600 to-purple-600 hover:from-pink-500 hover:to-purple-500 text-white text-sm font-semibold transition-all disabled:opacity-50 shadow-lg shadow-pink-500/10"
                >
                  {saving ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Save className="w-4 h-4" />
                  )}
                  {t('common.save')}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* File Browser sub-modal */}
      <FileBrowserModal
        open={browserOpen}
        onClose={() => setBrowserOpen(false)}
        onSelect={(path) => {
          // Both adapter targets take the FOLDER — the weights file inside is
          // always adapter_model.safetensors, so the filename carries nothing.
          if (browserTarget === 'adapter')
            setForm((p) => ({ ...p, adapter_path: stripWeightsFile(path) }));
          else if (browserTarget === 'lmAdapter')
            setForm((p) => ({ ...p, lm_adapter_path: stripWeightsFile(path) }));
          else if (browserTarget === 'yue2Folder') void scanYue2Folder(path);
          else setForm((p) => ({ ...p, reference_track_path: path }));
          setBrowserOpen(false);
        }}
        mode={browserTarget === 'reference' ? 'file' : 'folder'}
        filter={browserTarget === 'reference' ? 'audio' : 'adapters'}
        title={
          browserTarget === 'reference'
            ? 'Select Reference Audio'
            : browserTarget === 'lmAdapter'
              ? 'Select Planner Adapter Folder'
              : browserTarget === 'yue2Folder'
                ? 'Select YuE2 adapter folder'
                : 'Select Adapter Folder'
        }
      />
    </>
  );
};
