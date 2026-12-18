import React from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2, FolderOpen, Search, Brain } from 'lucide-react';
import { StyledSelect, type SelectOption } from '@/components/shared/controls/StyledSelect';
import type { Mm3PresetAdapter } from '@/services/lireekApi';
import type { BackendModelCatalogue } from '@/stores/backend/types';
import { isPresent } from '@/utils/guards';
import { baseName } from '@/utils/paths/baseName';
import {
  mm3Label,
  type BrowserTarget,
  type PresetForm,
  type PresetFormSetter,
} from './presetFormModel';

interface PresetYue2SectionProps {
  form: PresetForm;
  setForm: PresetFormSetter;
  yue2Folder: string;
  setYue2Folder: (value: string) => void;
  yue2FolderBusy: boolean;
  yue2FolderNote: string | null;
  scanYue2Folder: (dir: string) => Promise<void>;
  yue2Catalogue: BackendModelCatalogue | null;
  onOpenBrowser: (target: BrowserTarget) => void;
}

export function PresetYue2Section({
  form,
  setForm,
  yue2Folder,
  setYue2Folder,
  yue2FolderBusy,
  yue2FolderNote,
  scanYue2Folder,
  yue2Catalogue,
  onOpenBrowser,
}: PresetYue2SectionProps): React.ReactElement {
  const { t } = useTranslation();
  const meta = (yue2Catalogue?.lmAdapterMeta ?? {}) as Record<
    string,
    { kind?: string; trigger?: string; runName?: string; steps?: number }
  >;
  const all = yue2Catalogue?.lmAdapters ?? [];
  return (
    <>
      {/* YuE2 is TWO adapters, so the preset stores two. Both are
          offered because a stack needs both halves: the AR plans the
          song and carries the artist likeness, the NAR renders those
          tokens to audio. Selecting an album applies the pair to the
          engine — on this backend the adapter is merged into the
          resident LM, so it is engine state rather than a per-request
          field. Strengths stay in the global picker's dials. */}
      <div className="space-y-2">
        <label className="text-xs font-medium text-zinc-600 dark:text-zinc-400">
          {t('lyric.yue2AdapterFolder', 'Adapter folder')}
        </label>
        <div className="flex gap-2">
          <input
            type="text"
            value={yue2Folder}
            onChange={(e) => setYue2Folder(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') void scanYue2Folder(yue2Folder);
            }}
            disabled={yue2FolderBusy}
            placeholder="Folder of AR/NAR adapters, e.g. …\yue2-joint-adapters\refined"
            className="flex-1 bg-zinc-200 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-2 text-xs text-white placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500 transition-colors disabled:opacity-50"
          />
          <button
            onClick={() => void scanYue2Folder(yue2Folder)}
            disabled={yue2FolderBusy}
            className="px-2.5 py-2 rounded-lg text-xs font-semibold bg-pink-900/20 text-pink-400 hover:bg-pink-900/30 transition-colors flex items-center gap-1 flex-shrink-0 disabled:opacity-50"
          >
            {yue2FolderBusy ? <Loader2 size={12} className="animate-spin" /> : <Search size={12} />}
          </button>
          <button
            onClick={() => onOpenBrowser('yue2Folder')}
            disabled={yue2FolderBusy}
            className="px-2.5 py-2 rounded-lg text-xs font-semibold bg-pink-900/20 text-pink-400 hover:bg-pink-900/30 transition-colors flex items-center gap-1 flex-shrink-0 disabled:opacity-50"
          >
            <FolderOpen size={12} />
          </button>
        </div>
        <p className="text-[10px] text-zinc-600">
          {t(
            'lyric.yue2AdapterFolderHint',
            'Point this at a folder of adapters, e.g. one you moved under yue2-joint-adapters\\refined; every AR and NAR file inside it, including subfolders, is added to the lists below and the two halves are filled in from it.',
          )}
        </p>
        {yue2FolderNote && <p className="text-[10px] text-amber-500/90">{yue2FolderNote}</p>}
      </div>
      {(['ar', 'nar'] as const).map((half) => {
        const field = half === 'ar' ? 'yue2_ar_adapter_path' : 'yue2_nar_adapter_path';
        const value = form[field];
        // An entry whose half the server did not record is shown in
        // BOTH lists, for the same reason the global picker does it:
        // the engine's format gate is the real authority, and hiding
        // a file someone trained is worse than letting them try it.
        const paths = all.filter((p2) => {
          const k = meta[p2]?.kind;
          return k === undefined || k === half;
        });
        const label = (p2: string) => {
          const m = meta[p2];
          const bits = [m?.trigger || m?.runName || baseName(p2)];
          if (m?.steps) bits.push(`${m.steps} steps`);
          return bits.filter(isPresent).join(' · ');
        };
        const options: Array<SelectOption<string>> = [
          { value: '', label: t('lyric.yue2AdapterNone', 'None — base model') },
          ...(value && !paths.includes(value)
            ? [
                {
                  value,
                  label: `${value} (${t('lyric.yue2AdapterMissing', 'not installed')})`,
                },
              ]
            : []),
          ...paths.map((p2) => ({
            value: p2,
            label: label(p2),
            hint: meta[p2]?.trigger || meta[p2]?.runName ? p2 : undefined,
          })),
        ];
        return (
          <div className="space-y-3" key={half}>
            <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
              <Brain className="w-4 h-4 text-emerald-400" />
              {half === 'ar'
                ? t('lyric.yue2ArAdapter', 'YuE2 AR adapter (plans the song)')
                : t('lyric.yue2NarAdapter', 'YuE2 NAR adapter (renders the audio)')}
            </div>
            <div className="space-y-2">
              <StyledSelect
                value={value}
                onChange={(v) => setForm((p2) => ({ ...p2, [field]: v }))}
                options={options}
                accent="pink"
                className="w-full"
                searchable={paths.length >= 8}
              />
              {value && (
                <span className="text-[10px] text-zinc-500 truncate block" data-tooltip={value}>
                  {value}
                </span>
              )}
            </div>
          </div>
        );
      })}
      <p className="text-[10px] text-zinc-600">
        {t(
          'lyric.yue2AdapterHint',
          'A finished YuE2 training run on this album’s dataset fills these in by itself — the AR at its ' +
            'pick rung rather than its last, since the likeness curve can be trained past. Strength lives in the ' +
            'global adapter menu.',
        )}
      </p>
    </>
  );
}

interface PresetMm3SectionProps {
  form: PresetForm;
  setForm: PresetFormSetter;
  mm3Adapters: {
    datasetSlug: string | null;
    candidates: Mm3PresetAdapter[];
    others: Mm3PresetAdapter[];
  } | null;
}

export function PresetMm3Section({ form, setForm, mm3Adapters }: PresetMm3SectionProps): React.ReactElement {
  const { t } = useTranslation();
  return (
    <>
      {/* MM3 Adapter Section — the one adapter that exists for this backend */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-zinc-700 dark:text-zinc-300">
          <Brain className="w-4 h-4 text-emerald-400" />
          {t('lyric.mm3Adapter', 'MM3 Adapter')}
        </div>
        <div className="space-y-2">
          <StyledSelect
            value={form.mm3_adapter_path}
            onChange={(v) => setForm((p) => ({ ...p, mm3_adapter_path: v }))}
            accent="pink"
            className="w-full"
            searchable={
              !!mm3Adapters && mm3Adapters.candidates.length + mm3Adapters.others.length >= 8
            }
            options={[
              { value: '', label: t('lyric.mm3AdapterNone', 'None — base model') },
              ...(form.mm3_adapter_path &&
              mm3Adapters &&
              ![...mm3Adapters.candidates, ...mm3Adapters.others].some(
                (a) => a.file === form.mm3_adapter_path,
              )
                ? [
                    {
                      value: form.mm3_adapter_path,
                      label: `${form.mm3_adapter_path} (${t('lyric.mm3AdapterMissing', 'not installed')})`,
                    },
                  ]
                : []),
              ...(mm3Adapters?.candidates ?? []).map((a) => ({
                value: a.file,
                label: mm3Label(a),
                hint: t('lyric.mm3AdapterTrainedHere', 'Trained on this album') as string,
              })),
              ...(mm3Adapters?.others ?? []).map((a) => ({
                value: a.file,
                label: mm3Label(a),
                hint: t('lyric.mm3AdapterOthers', 'Other installed adapter') as string,
              })),
            ]}
          />
          {form.mm3_adapter_path && (
            <span className="text-[10px] text-zinc-500 truncate block" data-tooltip={form.mm3_adapter_path}>
              {form.mm3_adapter_path}
            </span>
          )}
          <p className="text-[10px] text-zinc-600">
            {mm3Adapters === null
              ? t('lyric.mm3AdapterLoading', 'Looking up this album’s training runs…')
              : mm3Adapters.datasetSlug
                ? t(
                    'lyric.mm3AdapterHint',
                    'Newest run first. A finished MM3 training run on this album’s dataset ({{slug}}) selects its final checkpoint here automatically. Strength comes from the global LM Adapter menu.',
                    { slug: mm3Adapters.datasetSlug },
                  )
                : t(
                    'lyric.mm3AdapterNoDataset',
                    'This album was not exported from a training dataset, so no run is linked to it; pick any installed adapter.',
                  )}
          </p>
        </div>
      </div>
      {/* No reference track here: the timbre reference is an ACE-Step
          conditioning input (generate.ts) and the MM3 runner never
          reads it. The column is kept for the ACE view of this preset. */}
    </>
  );
}
