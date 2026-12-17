// DatasetList.tsx — dataset cards + "New dataset"
//
// The empty state is the studio's front door: no datasets means a single
// centred card explaining what the Dataset phase does.

import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Database,
  Disc3,
  Download,
  FolderOpen,
  FolderPlus,
  GraduationCap,
  ListChecks,
  Loader2,
  Plus,
  Trash2,
} from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useTrainingStore } from '@/stores/trainingStore';
import { useTrainingDatasets } from '@/queries/training-data/hooks';
import { getTrainingWorker } from '@/services/trainingApi';
import { useTrainingTarget } from '@/components/training-studio/hooks/useTrainingTarget';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { BatchImportWizard } from './BatchImportWizard';
import { DatasetAssetChips } from './DatasetAssetChips';
import { NewDatasetWizard } from './NewDatasetWizard';
import { Yue2AitkBatchWizard } from '@/components/training-studio/panels/Yue2AitkBatchWizard';
import { TRAINED_BY_FAMILY } from '@/components/training-studio/plugins/chips';
import { formatDayYear } from '@/utils/format/dateUtils';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';

const STATUS_STYLE: Record<string, string> = {
  draft: 'text-zinc-500 bg-zinc-500/10 border-zinc-500/20',
  labeling: 'text-sky-500 bg-sky-500/10 border-sky-500/20',
  labeled: 'text-emerald-500 bg-emerald-500/10 border-emerald-500/20',
  built: 'text-amber-500 bg-amber-500/10 border-amber-500/20',
  error: 'text-red-500 bg-red-500/10 border-red-500/20',
};

export const DatasetList: React.FC = () => {
  const { t } = useTranslation();
  // One observed read (P8.3): the store keeps no copy of the list, so a write
  // from any other panel reaches this grid through this cache entry.
  const { data: datasets = [], isPending, error, refetch } = useTrainingDatasets();
  const openDataset = useTrainingStore((s) => s.openDataset);
  const deleteDataset = useTrainingStore((s) => s.deleteDataset);
  // Fresh chips on every return to the grid: cleanup and training change the
  // disk behind a list that was fetched when the studio mounted.
  useEffect(() => {
    void refetch();
  }, [refetch]);

  // "Train multiple…" is YuE2's server-owned batch (yue2BatchRunner.ts:
  // caches, preparation, joint training, refinement per dataset). ACE's bulk
  // path is the pipeline behind "Import multiple…" and the
  // button appears only when YuE2 or MM3 (same runner) is the active backend.
  // YuE2's batch actions and done-filter follow the effective target, so an
  // SA3 override does not keep them.
  const target = useTrainingTarget().target;
  const isYue2 = target === 'yue2';
  const batchFamily = target === 'minimax-m3' ? 'mm3' : isYue2 ? 'yue2' : null;

  const [wizardOpen, setWizardOpen] = useState(false);
  const [batchWizardOpen, setBatchWizardOpen] = useState(false);
  const [yue2BatchOpen, setYue2BatchOpen] = useState(false);
  const [confirmId, setConfirmId] = useState<string | null>(null);
  const confirmTarget = datasets.find((d) => d.id === confirmId) || null;
  const [query, setQuery] = useState('');
  const [doneFilter, setDoneFilter] = useState<'all' | 'done' | 'todo'>('all');
  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return datasets.filter(
      (d) =>
        (!q ||
          [d.name, d.artistName, d.albumName, d.customTag].some((v) =>
            (v ?? '').toLowerCase().includes(q),
          )) &&
        (!batchFamily ||
          doneFilter === 'all' ||
          (doneFilter === 'done') === TRAINED_BY_FAMILY[batchFamily](d.assets)),
    );
  }, [datasets, query, doneFilter, batchFamily]);

  // A failed list read is not an empty library: say so rather than offering
  // "New dataset" over a server that never answered.
  if (error && datasets.length === 0) {
    return (
      <div className="rounded-xl border border-red-500/25 bg-red-500/10 p-5 flex flex-col items-start gap-3">
        <div className="flex items-start gap-2 text-sm text-red-500 dark:text-red-400">
          <AlertTriangle size={16} className="mt-0.5 flex-shrink-0" />
          {t('trainingStudio.error.load', { message: error.message })}
        </div>
        <button
          onClick={() => void refetch()}
          className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-red-500/15 border border-red-500/25 text-red-500 hover:bg-red-500/25 transition-colors"
        >
          {t('trainingStudio.error.retry')}
        </button>
      </div>
    );
  }

  if (isPending) {
    return (
      <div className="flex min-h-[320px] w-full flex-1 items-center justify-center text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  if (datasets.length === 0) {
    return (
      <>
        <div className={`${CARD} flex flex-col items-center text-center gap-3 py-14`}>
          <GraduationCap size={40} className="text-amber-500/70" />
          <div className="text-lg font-bold text-zinc-900 dark:text-white">
            {t('trainingStudio.empty.title')}
          </div>
          <p className="text-sm text-zinc-600 dark:text-zinc-400 max-w-md">
            {t('trainingStudio.empty.body')}
          </p>
          <div className="mt-2 flex items-center gap-2">
            <button
              onClick={() => setWizardOpen(true)}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold bg-amber-500 text-black hover:bg-amber-400 transition-colors"
            >
              <Plus size={15} /> {t('trainingStudio.empty.cta')}
            </button>
            <button
              onClick={() => setBatchWizardOpen(true)}
              className="flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
            >
              <FolderPlus size={15} /> {t('trainingStudio.batch.cta')}
            </button>
          </div>
        </div>
        <NewDatasetWizard open={wizardOpen} onClose={() => setWizardOpen(false)} />
        <BatchImportWizard open={batchWizardOpen} onClose={() => setBatchWizardOpen(false)} />
      </>
    );
  }

  return (
    <>
      <div className="flex items-center justify-between flex-wrap gap-2">
        <h2 className="text-sm font-bold text-zinc-900 dark:text-white">
          {t('trainingStudio.list.title')}
        </h2>
        <div className="flex items-center gap-2 flex-wrap">
          {batchFamily && (
            <button
              onClick={() => setYue2BatchOpen(true)}
              data-tooltip={
                t(
                  'trainingStudio.yue2.batch.ctaHint',
                  'Train several of these datasets one after another on the server: preparation, then joint training for each. Survives page reloads; after a server restart the batch comes back paused until you resume it.',
                ) as string
              }
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
            >
              <ListChecks size={14} /> {t('trainingStudio.yue2.batch.cta', 'Train multiple…')}
            </button>
          )}
          <button
            onClick={() => setBatchWizardOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
          >
            <FolderPlus size={14} /> {t('trainingStudio.batch.cta')}
          </button>
          <button
            onClick={() => setWizardOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 transition-colors"
          >
            <Plus size={14} /> {t('trainingStudio.list.new')}
          </button>
        </div>
      </div>

      <div className="flex items-center gap-2 flex-wrap">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={
            t('trainingStudio.list.filter', 'Filter by dataset, artist or album…') as string
          }
          className="flex-1 max-[1023px]:max-w-full max-w-md rounded-lg bg-zinc-100 dark:bg-black/20 px-3 py-1.5 text-xs"
        />
        {batchFamily && (
          <div className="flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.list.filterStatusLabel', 'Adapter status')}
              className="sr-only"
              info={t(
                'trainingStudio.list.filterStatusInfo',
                'Narrows the grid below to datasets by whether their YuE2 AR and NAR adapters have both finished training. All datasets shows everything; AR + NAR adapters done shows only datasets with both adapters built; Not done yet shows the rest.',
              )}
            />
            <StyledSelect
              accent="amber"
              value={doneFilter}
              onChange={(v) => setDoneFilter(v)}
              size="sm"
              className="rounded-lg"
              aria-label={t('trainingStudio.list.filterStatusLabel', 'Adapter status') as string}
              options={[
                { value: 'all', label: t('trainingStudio.list.filterAll', 'All datasets') },
                {
                  value: 'done',
                  label:
                    batchFamily === 'yue2'
                      ? t('trainingStudio.list.filterDone', 'AR + NAR adapters done')
                      : t('trainingStudio.list.filterDoneAdapter', 'Adapter done'),
                },
                { value: 'todo', label: t('trainingStudio.list.filterTodo', 'Not done yet') },
              ]}
            />
          </div>
        )}
        <span className="text-[11px] text-zinc-500">
          {visible.length} / {datasets.length}
        </span>
      </div>

      <div className="grid grid-cols-[repeat(auto-fill,minmax(280px,1fr))] gap-3">
        {visible.map((ds) => (
          <div
            key={ds.id}
            onClick={() => void openDataset(ds.id)}
            className={`${CARD} group cursor-pointer hover:border-amber-500/40 transition-colors flex flex-col gap-2`}
          >
            <div className="flex items-start gap-2">
              <Database size={16} className="text-amber-500 mt-0.5 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <div className="text-sm font-semibold text-zinc-900 dark:text-white truncate">
                  {ds.name}
                </div>
                {ds.artistName && (
                  <div className="text-[11px] text-zinc-600 dark:text-zinc-400 truncate">
                    {ds.artistName}
                  </div>
                )}
                <div className="text-[11px] font-mono text-zinc-500 truncate" data-tooltip={ds.sourceDir}>
                  {ds.sourceDir}
                </div>
              </div>
              <a
                href={`${getTrainingWorker() ? `/api/workers/${encodeURIComponent(getTrainingWorker()!)}/api/training` : '/api/training'}/datasets/${encodeURIComponent(ds.id)}/export`}
                onClick={(e) => e.stopPropagation()}
                data-tooltip={
                  t(
                    'trainingStudio.list.exportHint',
                    'Download source audio, sidecars and manifest as a ZIP',
                  ) as string
                }
                aria-label={t('trainingStudio.list.export', 'Export dataset') as string}
                className="p-1 rounded text-zinc-500 hover:text-amber-500 hover:bg-amber-500/10 flex-shrink-0"
              >
                <Download size={14} />
              </a>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  setConfirmId(ds.id);
                }}
                aria-label={t('trainingStudio.list.delete')} data-tooltip={t('trainingStudio.list.delete')}
                className="p-1 rounded text-zinc-500 hover:text-red-400 hover:bg-red-500/10 opacity-0 group-hover:opacity-100 transition-all flex-shrink-0"
              >
                <Trash2 size={13} />
              </button>
            </div>

            {ds.albumName && (
              <div
                className="flex items-center gap-1.5 text-[11px] text-zinc-600 dark:text-zinc-400 min-w-0"
                data-tooltip={t('trainingStudio.list.albumTitle')}
              >
                <Disc3 size={11} className="flex-shrink-0 text-zinc-400 dark:text-zinc-500" />
                <span className="truncate">{ds.albumName}</span>
              </div>
            )}

            <div className="flex items-center gap-2 flex-wrap text-[11px] text-zinc-600 dark:text-zinc-400">
              <span>{t('trainingStudio.list.samples', { count: ds.sampleCount })}</span>
              <span className="text-zinc-400 dark:text-zinc-600">·</span>
              <span>
                {t('trainingStudio.list.labeled', { done: ds.labeledCount, total: ds.sampleCount })}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <span
                className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full border ${STATUS_STYLE[ds.status] || STATUS_STYLE.draft}`}
              >
                {ds.status}
              </span>
              <span className="text-[11px] text-zinc-500">
                {ds.builtAt
                  ? t('trainingStudio.list.built', { when: formatDayYear(ds.builtAt, ds.builtAt) })
                  : t('trainingStudio.list.notBuilt')}
              </span>
            </div>

            {/* What the pipeline has actually produced for this dataset. */}
            <DatasetAssetChips
              assets={ds.assets}
              labeledCount={ds.labeledCount}
              sampleCount={ds.sampleCount}
            />

            {ds.customTag && (
              <div className="flex items-center gap-1.5 text-[11px] text-amber-600 dark:text-amber-400">
                <FolderOpen size={11} /> {ds.customTag}
              </div>
            )}
          </div>
        ))}
      </div>

      <NewDatasetWizard open={wizardOpen} onClose={() => setWizardOpen(false)} />
      <BatchImportWizard open={batchWizardOpen} onClose={() => setBatchWizardOpen(false)} />
      <Yue2AitkBatchWizard
        open={yue2BatchOpen}
        family={batchFamily ?? 'yue2'}
        onClose={() => setYue2BatchOpen(false)}
      />

      <ConfirmDialog
        isOpen={!!confirmTarget}
        title={t('trainingStudio.list.delete')}
        message={t('trainingStudio.list.deleteConfirm', { name: confirmTarget?.name ?? '' })}
        danger
        onConfirm={() => {
          const id = confirmId;
          setConfirmId(null);
          if (id) void deleteDataset(id);
        }}
        onCancel={() => setConfirmId(null)}
      />
    </>
  );
};

