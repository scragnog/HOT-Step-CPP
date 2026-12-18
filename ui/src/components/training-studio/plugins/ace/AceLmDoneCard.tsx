import React from 'react';
import { Check, Copy, Flag, Target } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { TrainingChart } from '@/components/training-studio/charts/TrainingChart';
import { copyTextThen } from '@/utils/storage/clipboard';
import { formatBytes, formatDecimal, formatLoss } from '@/utils/format/format';
import { formatDurationMs, totalEpochMs } from '@/utils/training/trainingEta';
import { useCopiedFlag } from '@/hooks/useCopyFeedback';
import { CARD } from '@/components/training-studio/lib/yue2CardUi';
import type { TrainLmStatus } from '@/services/trainingApi';

export function AceLmDoneCard({ status }: { status: TrainLmStatus }): React.ReactElement | null {
  const { t } = useTranslation();
  const [copied, markCopied] = useCopiedFlag();
  const copyAdapterDir = () => {
    const dir = status.adapterDir;
    if (!dir) return;
    copyTextThen(dir, markCopied);
  };
  if (!status.adapterExists) return null;
  return (
    <div className={`${CARD} flex flex-col gap-3 border-emerald-500/30`}>
          <div className="flex items-center gap-2">
            <Check size={15} className="text-emerald-500 flex-shrink-0" />
            <h3 className="text-sm font-bold text-zinc-900 dark:text-white">
              {t('trainingStudio.train.done')}
            </h3>
            {status.stoppedOnTarget && (
              <span className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-emerald-500 bg-emerald-500/10 border-emerald-500/20">
                <Target size={10} /> {t('trainingStudio.train.stoppedOnTarget')}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <code
              className="flex-1 min-w-0 truncate font-mono text-[11px] text-zinc-600 dark:text-zinc-400"
              data-tooltip={status.adapterDir}
            >
              {status.adapterDir}
            </code>
            <button
              onClick={copyAdapterDir}
              className="p-1.5 rounded-lg text-zinc-500 hover:text-amber-500 hover:bg-amber-500/10 transition-colors flex-shrink-0"
              aria-label={status.adapterDir} data-tooltip={status.adapterDir}
            >
              {copied ? <Check size={13} className="text-emerald-500" /> : <Copy size={13} />}
            </button>
          </div>

          <div className="flex items-center gap-3 flex-wrap text-[11px] text-zinc-600 dark:text-zinc-400">
            {status.finalLoss >= 0 && (
              <span className="tabular-nums">
                {t('trainingStudio.train.finalLoss')}:{' '}
                <strong>{formatLoss(status.finalLoss)}</strong>
              </span>
            )}
            {status.epochsRun > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.epochsRun')}: <strong>{status.epochsRun}</strong>
                </span>
              </>
            )}
            {/* Time taken, summed from the persisted per-epoch durations — the
              job (and its startedAt) is long gone by the time this card is
              read off disk. Train stage only; extract/export are not in it. */}
            {totalEpochMs(status.epochs) > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">
                  {t('trainingStudio.train.timeTaken')}:{' '}
                  <strong>{formatDurationMs(totalEpochMs(status.epochs))}</strong>
                </span>
              </>
            )}
            {status.adapterBytes > 0 && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span className="tabular-nums">{formatBytes(status.adapterBytes)}</span>
              </>
            )}
            {status.lmSize && (
              <>
                <span className="text-zinc-400 dark:text-zinc-600">·</span>
                <span>{status.lmSize}</span>
              </>
            )}
          </div>

          {/* Done state: only the epoch series survives to disk, so no step
            layer here — TrainingChart degrades to the epoch + MA5 curves. */}
          {status.epochs.length >= 2 && (
            <TrainingChart
              epochs={status.epochs}
              milestones={status.milestones}
              target={status.targetLoss}
              maxEpochs={status.epochsRun}
            />
          )}

          {status.milestones.length > 0 && (
            <div className="flex flex-col gap-1">
              <span className="text-[10px] uppercase tracking-wide text-zinc-500">
                {t('trainingStudio.train.milestones')}
              </span>
              <div className="flex items-center gap-2 flex-wrap">
                {status.milestones.map((m) => (
                  <span
                    key={m.path}
                    data-tooltip={m.path}
                    className="flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5 rounded-full border text-sky-500 bg-sky-500/10 border-sky-500/20 tabular-nums"
                  >
                    <Flag size={10} /> {formatDecimal(m.loss, 1)} · #{m.epoch}
                  </span>
                ))}
              </div>
            </div>
          )}

          <p className="text-xs text-emerald-600 dark:text-emerald-400">
            {t('trainingStudio.train.visibleNow')}
          </p>
          </div>
  );
}
