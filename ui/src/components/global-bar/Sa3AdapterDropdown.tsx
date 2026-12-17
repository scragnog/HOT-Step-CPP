import { useQuery } from '@tanstack/react-query';
import { Loader2, Search } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Slider } from '@/components/shared/controls/Slider';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { stableStepAdaptersOptions } from '@/queries/global-models/options';
import { serverKey } from '@/queries/keys';
import { dataFolderOptions } from '@/queries/shell-queue/settings';
import { trainingQueries } from '@/queries/training-data/queries';
import { getSa3TrainingStatus } from '@/services/trainingApi';
import { useGlobalParamsSlice, type Sa3AdapterSelection } from '@/stores/globalParamsStore';

const DEFAULT_STRENGTH = 1;
const SA3_ADAPTER_KEYS = ['sa3Adapters', 'setSa3Adapters'] as const;

function useSa3Adapters() {
  return useGlobalParamsSlice(SA3_ADAPTER_KEYS);
}

function Sa3AdapterInfo({ name, sizeMb }: { name: string; sizeMb: number }) {
  const { t } = useTranslation();
  const datasets = useQuery(trainingQueries.datasets(null));
  const training = useQuery({
    queryKey: serverKey('global-models/sa3-adapter-training', { id: name }),
    enabled: datasets.data !== undefined,
    queryFn: async ({ signal }) => {
      const candidates = (datasets.data ?? []).filter((ds) => ds.assets?.sa3?.adapter);
      const known = candidates.find((ds) => ds.assets?.sa3?.adapter?.name === name);
      const order = known ? [known, ...candidates.filter((ds) => ds !== known)] : candidates;
      for (const dataset of order) {
        const { runs } = await getSa3TrainingStatus(dataset.id, { worker: null, signal });
        // Copied files and exported snapshots may have no exact run association.
        const run = runs.find((run) => run.published === name);
        if (run) return { rank: run.recipe.rank, steps: run.recipe.steps };
      }
      return null;
    },
  });
  return (
    <div className="px-3 py-2 rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 space-y-1">
      <p className="text-xs font-mono text-emerald-600 dark:text-emerald-400 break-all">{name}</p>
      <p className="text-[10px] text-zinc-600 dark:text-zinc-500 leading-relaxed">
        {[
          t('globalBar.sa3AdapterSize', '{{size}} MB', { size: sizeMb }),
          training.data &&
            t('globalBar.sa3AdapterRank', 'rank {{rank}}', { rank: training.data.rank }),
          training.data &&
            t('globalBar.sa3AdapterSteps', '{{steps}} steps', { steps: training.data.steps }),
        ]
          .filter(Boolean)
          .join(' · ')}
      </p>
    </div>
  );
}

export function Sa3AdapterDropdown() {
  const { t } = useTranslation();
  const catalogue = useQuery(stableStepAdaptersOptions());
  const location = useQuery(dataFolderOptions()).data;
  const { sa3Adapters, setSa3Adapters } = useSa3Adapters();
  const selected = sa3Adapters[0];
  const adapters = catalogue.data?.adapters ?? [];
  const picked = adapters.find((adapter) => adapter.name === selected?.name);
  const modelsOverride = location?.externals.find(
    (entry) => entry.key === 'ACESTEPCPP_MODELS',
  )?.path;
  const root = location?.dataRoot ?? location?.appRoot;
  const separator = (modelsOverride ?? root)?.includes('\\') ? '\\' : '/';
  const models =
    modelsOverride ?? (root ? [root.replace(/[\\/]$/, ''), 'models'].join(separator) : '<models>');
  const folder = [models.replace(/[\\/]$/, ''), 'sa3-adapters'].join(separator);
  const none = t('globalBar.sa3AdapterNone', 'None');
  const folderLabel = t('globalBar.yue2AdapterFolder', 'Adapter folder');
  const adapterLabel = t('globalBar.sa3Adapter', 'SA3 adapter');
  const scanLabel = t('adapter.scanFolder', 'Rescan adapter folder');

  return (
    <div className="space-y-4">
      <div>
        <ParamLabel
          label={folderLabel}
          info={t(
            'globalBar.sa3AdapterFolderHint',
            'Add SA3 adapter GGUF files to this folder, then rescan to update the list.',
          )}
          rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
        />
        <div className="flex gap-1.5">
          <input
            readOnly
            value={folder}
            data-tooltip={folder}
            aria-label={folderLabel}
            className="w-full min-w-0 px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-emerald-500/50"
          />
          <button
            type="button"
            aria-label={scanLabel}
            data-tooltip={scanLabel}
            disabled={catalogue.isFetching}
            onClick={() => void catalogue.refetch()}
            className="px-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 disabled:opacity-40"
          >
            {catalogue.isFetching ? (
              <Loader2 size={14} className="animate-spin" />
            ) : (
              <Search size={14} />
            )}
          </button>
        </div>
      </div>
      {catalogue.isError && (
        <QueryError error={catalogue.error} onRetry={() => void catalogue.refetch()} compact />
      )}
      <div className="space-y-3">
        <div>
          <ParamLabel
            label={adapterLabel}
            info={t(
              'globalBar.sa3AdapterHint',
              'Choose one adapter for SA3 renders. None uses the base model.',
            )}
            rootClassName="flex mb-1.5"
            className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
          />
          <StyledSelect
            accent="emerald"
            className="w-full"
            value={selected?.name ?? ''}
            aria-label={adapterLabel}
            placeholder={none}
            options={[
              { value: '', label: none },
              ...adapters.map(({ name }) => ({ value: name, label: name })),
              ...(selected && !picked
                ? [
                    {
                      value: selected.name,
                      label: catalogue.isSuccess
                        ? `${selected.name} ${t('globalBar.yue2AdapterMissing', '(file not found)')}`
                        : selected.name,
                    },
                  ]
                : []),
            ]}
            onChange={(name) => {
              if (name === (selected?.name ?? '')) return;
              setSa3Adapters(name ? [{ name, enabled: true, scale: DEFAULT_STRENGTH }] : [] as Sa3AdapterSelection[]);
            }}
          />
        </div>
        {picked && <Sa3AdapterInfo name={picked.name} sizeMb={picked.sizeMb} />}
        {selected && (
          <Slider
            label={t('globalBar.yue2AdapterStrength', 'Strength')}
            info={t(
              'globalBar.sa3AdapterStrengthHint',
              '1 uses the trained strength. 0 bypasses the adapter for the render.',
            )}
            value={selected.scale}
            onChange={(scale) => setSa3Adapters([{ ...selected, scale }])}
            min={0}
            max={2}
            step={0.05}
            showInput
            defaultValue={DEFAULT_STRENGTH}
          />
        )}
        {selected &&
          (['attn', 'mlp'] as const).map((dial) => (
            <Slider
              key={dial}
              label={
                dial === 'attn'
                  ? t('globalBar.yue2AdapterAttn', 'Attention')
                  : t('globalBar.yue2AdapterMlp', 'MLP')
              }
              info={t(
                'globalBar.yue2AdapterGroupHint',
                'Hold the attention and MLP sites at different strengths. Timbre tends to sit in attention and phrasing in the MLPs, so pulling one back is how you keep half of what an adapter learned.',
              )}
              value={selected[dial] ?? 1}
              onChange={(v) => setSa3Adapters([{ ...selected, [dial]: v }])}
              min={0}
              max={2}
              step={0.05}
              showInput
              defaultValue={1}
            />
          ))}
        {catalogue.isSuccess && adapters.length === 0 && (
          <p className="text-[11px] text-zinc-500">
            {t('globalBar.sa3AdaptersEmpty', 'No SA3 adapters are available.')}
          </p>
        )}
      </div>
    </div>
  );
}

export function Sa3AdapterBadge() {
  const { t } = useTranslation();
  const { sa3Adapters } = useSa3Adapters();
  const selected = sa3Adapters[0];
  const catalogue = useQuery(stableStepAdaptersOptions());
  if (!selected) {
    return (
      <span className="text-[10px] text-zinc-600 dark:text-zinc-500 truncate">
        {catalogue.isSuccess && catalogue.data.adapters.length === 0
          ? t('globalBar.sa3AdaptersUnavailable', 'not available')
          : t('globalBar.sa3AdapterNone', 'None')}
      </span>
    );
  }

  return (
    <div className="flex items-center gap-1.5 min-w-0">
      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
      <span
        className="text-[10px] text-emerald-400 font-mono truncate max-w-[150px]"
        data-tooltip={selected.name}
      >
        {selected.name}
      </span>
    </div>
  );
}
