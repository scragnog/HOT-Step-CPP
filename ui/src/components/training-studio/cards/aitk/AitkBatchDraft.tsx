// AitkBatchDraft.tsx — the batch draft panel of the joint training card.

import { useTranslation } from 'react-i18next';
import { Loader2, Play } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';

export function AitkBatchDraft({
  batchDraft,
  datasets,
  batchClearCache,
  setBatchClearCache,
  batchStarting,
  yue2RunAllActive,
  trainingWorker,
  workers,
  runOn,
  setRunOn,
  runBatch,
  presetLoading,
  setBatchDraft,
}: {
  batchDraft: string[] | null;
  datasets: Array<{ id: string; name?: string }>;
  batchClearCache: boolean;
  setBatchClearCache: (value: boolean) => void;
  batchStarting: boolean;
  yue2RunAllActive: boolean;
  trainingWorker: string | null;
  workers: Array<{ name: string; online: boolean }>;
  runOn: string;
  setRunOn: (value: string) => void;
  runBatch: () => void | Promise<void>;
  presetLoading: boolean;
  setBatchDraft: (draft: string[] | null) => void;
}) {
  const { t } = useTranslation();
  return (
    <>
      {batchDraft && batchDraft.length > 0 && (
        <div className="mt-4 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3">
          <p className="text-xs font-semibold text-amber-700 dark:text-amber-300">
            {t(
              'trainingStudio.yue2.aitkBatch.draftTitle',
              'Batch: these settings apply to {{count}} dataset(s)',
              { count: batchDraft.length },
            )}
          </p>
          <p className="mt-1 text-[11px] text-zinc-600 dark:text-zinc-400 break-words">
            {batchDraft.map((id) => datasets.find((d) => d.id === id)?.name ?? id).join(' · ')}
          </p>
          <p className="mt-1 text-[11px] text-zinc-500">
            {t(
              'trainingStudio.yue2.aitkBatch.draftHint',
              'Each dataset runs its caches, lead sheets, timing (when enabled), preparation and joint training in order with this recipe. The batch runs on the server; the page follows the dataset being trained.',
            )}
          </p>
          <Toggle
            accent="amber"
            className="mt-2"
            checked={batchClearCache}
            disabled={batchStarting || yue2RunAllActive}
            onChange={setBatchClearCache}
            label={t('trainingStudio.yue2.aitkBatch.clearCache', 'Clear out all cached data')}
            info={t(
              'trainingStudio.yue2.aitkBatch.clearCacheHint',
              "Deletes each dataset's YuE2 caches (latents, codes, lead sheets, vocal stems, lyric timing, prepared datasets) before it starts, so everything is rebuilt from the audio. Source audio, captions and trained adapters are not touched. Each album then takes as long as a first-time preparation.",
            )}
          />
          {!trainingWorker && workers.length > 0 && (
            <div className="mt-2 flex items-center gap-3 flex-wrap">
              <ParamLabel
                label={t('trainingStudio.workers.runOn', 'Run on')}
                className="text-[11px] font-semibold text-zinc-700 dark:text-zinc-300"
                info={t(
                  'trainingStudio.workers.runOnInfo',
                  'A training worker trains the batch on its own GPU. Each dataset is captioned here first (Gemini, when captioning is on), its audio and sidecars are sent to the worker (only files it does not already have), and it joins the worker\'s batch. Switch "Train on" at the top to that worker to follow the run. The ladder, its previews and scoring stay here: they open on this run once it lands in this machine\'s own index.',
                )}
              />
              <StyledSelect
                accent="amber"
                value={runOn}
                disabled={batchStarting}
                onChange={(value) => setRunOn(String(value))}
                options={[
                  { value: '', label: t('trainingStudio.workers.thisPc', 'This PC') },
                  ...workers.map((w) => ({
                    value: w.name,
                    label: w.online ? w.name : `${w.name} (offline)`,
                    disabled: !w.online,
                  })),
                ]}
                className="w-48"
              />
            </div>
          )}
          <div className="mt-2 flex items-center gap-3">
            <button
              type="button"
              onClick={() => void runBatch()}
              disabled={presetLoading || batchStarting || yue2RunAllActive}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 flex items-center gap-2"
            >
              {batchStarting ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
              {t('trainingStudio.yue2.aitkBatch.start', 'Start batch ({{count}})', {
                count: batchDraft.length,
              })}
            </button>
            <button
              type="button"
              onClick={() => setBatchDraft(null)}
              className="text-xs text-zinc-500 hover:underline"
            >
              {t('trainingStudio.yue2.aitkBatch.discard', 'Discard batch')}
            </button>
          </div>
        </div>
      )}
    </>
  );
}
