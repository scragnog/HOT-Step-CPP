// Yue2ClearPreparedCard.tsx — "clear prepared data", beside "Perform all stages"
// on the YuE2 Prepare page. The Joint Training card still owns the stored form
// and prepare keys this resets after a full wipe.
//
// By default it keeps YuE2's core prepared data (latents, codes, lead sheets,
// alignment, prepared set): ~40 MiB an album that costs minutes of GPU to
// rebuild, and rebuilt anyway when it goes stale. It deletes the vocal stems
// and the other backends' caches. A toggle deletes the core too.

import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Trash2 } from 'lucide-react';
import { clearPreparedData } from '@/services/trainingApi';
import { confirmAction } from '@/stores/confirmStore';
import { trainingQueries } from '@/queries/training-data/queries';
import { queryManager } from '@/queries/invalidation';
import { useTrainingStore } from '@/stores/trainingStore';
import { Toggle } from '@/components/shared/controls/Toggle';
import { useTranslation } from 'react-i18next';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { FORM_KEY, PREP_KEY } from './yue2AitkFormStorage';
import { errorMessage } from '@/utils/format/errorMessage';
import { readJson, removeKey, writeJson } from '@/utils/storage/storageJson';
import { formatDecimal } from '@/utils/format/format';

const CARD = 'rounded-xl border border-red-500/20 bg-white dark:bg-zinc-900 p-4';
const mib = (bytes: number) => `${formatDecimal(bytes / 1048576, 1)} MiB`;

export const Yue2ClearPreparedCard: React.FC<{
  datasetId: string;
  disabled: boolean;
  target?: 'yue2' | 'heartmula';
}> = ({ datasetId, disabled, target = 'yue2' }) => {
  const queryClient = useQueryClient();
  const { t } = useTranslation();
  const worker = useTrainingStore((s) => s.trainingWorker);
  const prepared = trainingQueries.preparedData(
    worker,
    datasetId,
    target === 'heartmula' ? target : undefined,
  );
  // A failed read shows nothing to clear, as before.
  const infoQuery = useQuery(prepared);
  const info = infoQuery.data ?? null;
  const [clearing, setClearing] = useState(false);
  const [includeCore, setIncludeCore] = useState(false);
  const [note, setNote] = useState('');

  const load = () => queryManager.invalidate(queryClient, prepared.queryKey);
  const [datasetOf, setDatasetOf] = useState(datasetId);
  if (datasetOf !== datasetId) {
    setDatasetOf(datasetId);
    setIncludeCore(false);
  }

  const allowCore = target === 'yue2' && includeCore;
  const targets = info ? info.caches.filter((c) => allowCore || !c.core) : [];
  const kept = info ? info.caches.filter((c) => c.core && !allowCore) : [];
  const clear = async () => {
    if (!info || clearing || !targets.length) return;
    const summary = targets
      .map((item) => `${item.name}: ${item.files} files, ${mib(item.bytes)}`)
      .join('\n');
    const keptLine = kept.length
      ? `\n\nKept: the YuE2 latents, codes, lead sheets and prepared set (${mib(kept.reduce((s, c) => s + c.bytes, 0))}).`
      : '';
    const confirmed = await confirmAction({
      title: `Clear prepared data for ${info.slug}?`,
      message: `${summary}${keptLine}\n\nSource tracks, sidecars, labels and adapters will remain.`,
      confirmLabel: 'Clear',
      danger: true,
    });
    if (!confirmed) return;
    setClearing(true);
    setNote('');
    try {
      await clearPreparedData(
        datasetId,
        info.slug,
        allowCore,
        { worker },
        target === 'heartmula' ? target : undefined,
      );
      if (target === 'heartmula')
        void queryManager.invalidate(
          queryClient,
          trainingQueries.heartmulaStatus(worker, datasetId, true).queryKey,
        );
      if (allowCore) {
        // The prepared manifest the form points at is gone with the core.
        const form = readJson<Record<string, unknown>>(`${FORM_KEY}${datasetId}`, {});
        writeJson(`${FORM_KEY}${datasetId}`, { ...form, resume: '', dataset: '' });
        removeKey(`${PREP_KEY}${datasetId}:manifest`);
        removeKey(`${PREP_KEY}${datasetId}:applied`);
        window.location.reload();
        return;
      }
      setNote('Cleared.');
      void load();
    } catch (err) {
      setNote(errorMessage(err));
      void load();
    } finally {
      setClearing(false);
    }
  };

  const bytes = targets.reduce((sum, item) => sum + item.bytes, 0);
  return (
    <div className={CARD}>
      {infoQuery.isError && (
        <QueryError
          error={infoQuery.error}
          onRetry={() => void infoQuery.refetch()}
          className="mb-3"
        />
      )}
      <p className="text-[11px] text-zinc-500 leading-relaxed mb-3">
        {target === 'yue2' ? (
          <>
            Clears the vocal stems and this dataset&apos;s MM3 and ACE caches. The YuE2 latents,
            codes, lead sheets and prepared set are kept: they are small, slow to rebuild, and
            rebuilt anyway when the audio, captions or loudness change. Source files, labels and
            adapters are always kept.
          </>
        ) : (
          t(
            'trainingStudio.heartmula.clearCachesInfo',
            "Clears only this dataset's prepared HeartMuLa audio. YuE2, ACE and MM3 caches, source files, labels and adapters are kept.",
          )
        )}
      </p>
      {target === 'yue2' && (
        <div className="mb-3">
          <Toggle
            accent="amber"
            checked={includeCore}
            disabled={clearing || disabled}
            onChange={setIncludeCore}
            label="Also delete the YuE2 latents, codes, lead sheets and prepared set"
            info="For a deliberate rebuild from scratch. The next preparation runs every stage again: about 3-5 minutes of GPU per album, most of it the lead sheets. Older runs may then be unavailable to resume."
          />
        </div>
      )}
      <button
        type="button"
        onClick={() => void clear()}
        disabled={!targets.length || info?.busy || clearing || disabled}
        className="px-4 py-2 rounded-lg text-sm font-semibold border border-red-500/50 text-red-600 dark:text-red-400 hover:bg-red-500/10 disabled:opacity-40 flex items-center gap-2"
      >
        <Trash2 size={15} />
        {clearing
          ? 'Clearing…'
          : target === 'heartmula'
            ? t('trainingStudio.heartmula.clearCaches', 'Clear HeartMuLa caches')
            : allowCore
              ? 'Clear all prepared data'
              : 'Clear stems and other caches'}
      </button>
      {info && (
        <p className="mt-2 text-[11px] text-zinc-500">
          {targets.length} cache folders · {mib(bytes)}
          {kept.length ? ` · keeps ${mib(kept.reduce((s, c) => s + c.bytes, 0))}` : ''}
        </p>
      )}
      {note && <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">{note}</p>}
    </div>
  );
};
