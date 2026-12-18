// Mm3TrainActions.tsx — the MM3 card's footer: which datasets the recipe will be
// applied to, where the batch runs, and the one button that starts it.
//
// Split out of `Mm3TrainCard.tsx`. "Run on" only appears once a batch is open and
// a training worker is online with no worker already selected at the top of the
// studio: a single run always trains on this PC, so the picker would be a
// one-option dropdown the rest of the time.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2, Play } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';

/** Everything the footer needs to know about the open batch draft. */
type Mm3BatchDraftView = {
  count: number;
  /** The draft's dataset names, joined for the summary line. */
  label: string;
  clearCache: boolean;
  onClearCache: (v: boolean) => void;
  runOn: string;
  onRunOn: (v: string) => void;
  workers: Array<{ name: string; online: boolean }>;
  /** True once a training worker is already selected at the top of the studio. */
  workerSet: boolean;
};

export type Mm3TrainActionsProps = {
  batch: Mm3BatchDraftView;
  /** A start is in flight. */
  busy: boolean;
  jobRunning: boolean;
  /** The running job is this card's. */
  mine: boolean;
  phase: string | undefined;
  onStart: () => void;
  onDiscard: () => void;
};

export const Mm3TrainActions: React.FC<Mm3TrainActionsProps> = ({
  batch,
  busy,
  jobRunning,
  mine,
  phase,
  onStart,
  onDiscard,
}) => {
  const { t } = useTranslation();
  const hasBatch = batch.count > 0;

  return (
    <>
      {hasBatch && (
        <div className="mt-4 rounded-lg border border-amber-500/40 bg-amber-500/10 p-3">
          <p className="text-xs font-semibold text-amber-700 dark:text-amber-300">
            {t('trainingStudio.mm3.batchSelected', 'Recipe applies to {{count}} datasets, in order.', {
              count: batch.count,
            })}
          </p>
          <p className="mt-1 text-[11px] text-zinc-600 dark:text-zinc-400 break-words">
            {batch.label}
          </p>
          <Toggle
            accent="amber"
            className="mt-2"
            checked={batch.clearCache}
            disabled={busy}
            onChange={batch.onClearCache}
            label={t('trainingStudio.yue2.aitkBatch.clearCache', 'Clear out all cached data')}
            info={t(
              'trainingStudio.mm3.batchClearCacheHint',
              "Deletes each dataset's MM3 caches (RVQ codes) before it starts, so they are rebuilt from the audio. Source audio, captions and trained adapters are not touched. Each dataset then takes as long as a first-time code export.",
            )}
          />
        </div>
      )}
      {hasBatch && !batch.workerSet && batch.workers.length > 0 && (
        <div className="mt-4 flex items-center gap-3 flex-wrap">
          <ParamLabel
            label={t('trainingStudio.workers.runOn', 'Run on')}
            className="text-[11px] font-semibold text-zinc-700 dark:text-zinc-300"
            info={t(
              'trainingStudio.workers.runOnInfoMm3',
              "A training worker trains the batch on its own GPU. Each dataset's audio, .mm3.txt captions and dataset.json are sent to the worker (only files it does not already have), and it joins the worker's batch: codes, then training. Switch \"Train on\" at the top to that worker to follow the run. Each checkpoint and preview is copied back here as it lands, so the run then opens here like one trained on this PC. The recipe is sized for this PC's GPU; check it fits the worker's.",
            )}
          />
          <StyledSelect
            accent="amber"
            value={batch.runOn}
            disabled={busy}
            onChange={(value) => batch.onRunOn(String(value))}
            options={[
              { value: '', label: t('trainingStudio.workers.thisPc', 'This PC') },
              ...batch.workers.map((w) => ({
                value: w.name,
                label: w.online ? w.name : `${w.name} (offline)`,
                disabled: !w.online,
              })),
            ]}
            className="w-48"
          />
        </div>
      )}

      <button
        onClick={onStart}
        disabled={busy || (jobRunning && !batch.runOn)}
        className="mt-4 px-4 py-2 rounded-lg text-sm font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 transition-colors flex items-center gap-2"
      >
        {busy ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />}
        {hasBatch
          ? t('trainingStudio.mm3.startBatch', 'Start batch ({{count}})', { count: batch.count })
          : busy
            ? t('trainingStudio.mm3.starting', 'Starting…')
            : mine && jobRunning
              ? phase === 'preparing'
                ? t('trainingStudio.mm3.preparing', 'Preparing…')
                : t('trainingStudio.mm3.running', 'Training is running')
              : t('trainingStudio.mm3.start', 'Start training')}
      </button>
      {hasBatch && (
        <button
          type="button"
          disabled={busy}
          onClick={onDiscard}
          className="mt-2 text-xs text-zinc-500 hover:underline"
        >
          {t('trainingStudio.yue2.aitkBatch.discard', 'Discard batch')}
        </button>
      )}
    </>
  );
};
