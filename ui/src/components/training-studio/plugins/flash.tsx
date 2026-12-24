// flash.tsx — the Flash LM plug-in: Dataset, Prepare, Train, Review, with
// YuE2's components. Prepare is the stage shell with a Perform-all card; Train
// is FlashTrainCard (the run's ladder shows under it as rungs land); Review
// lists every dataset's runs and draws the ladder of the one picked.
import { Cpu, Loader2, RefreshCw } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { FlashPrepareCard } from '@/components/training-studio/cards/FlashPrepareCard';
import { FlashTrainCard } from '@/components/training-studio/cards/FlashTrainCard';
import { TrainingAllStagesCard } from '@/components/training-studio/cards/Yue2StageCard';
import { useFlashController, type FlashTrainingView } from '@/components/training-studio/hooks/useFlashController';
import { TRAINING_TARGETS } from '@/components/training-studio/lib/trainingTargets';
import type { TrainingPlugin, TrainingRenderContext } from '@/components/training-studio/lib/trainingPluginTypes';
import { FlashCheckpointLadder } from '@/components/training-studio/runs/FlashCheckpointLadder';
import { TrainingReviewHeader, TrainingReviewRunRow } from '@/components/training-studio/runs/ReviewPanel';
import { queryManager } from '@/queries/invalidation';
import { trainingQueries } from '@/queries/training-data/queries';
import { useTrainingStore } from '@/stores/trainingStore';
import { flashChips, flashReadiness } from './chips';
import { flashLatentEncoderFor, type FlashReviewRow } from '../../../../../server/src/contracts/flashTraining';

// eslint-disable-next-line react-refresh/only-export-components -- The registry exports the plug-in; the page is private to it.
function FlashPage({ context }: { context: TrainingRenderContext }) {
  const { t } = useTranslation();
  const view: FlashTrainingView = useFlashController(context);
  const status = view.status;
  return <div className="flex flex-col gap-4">
    <div className="flex items-start gap-3">
        <Cpu size={18} className="text-amber-500 mt-0.5 flex-shrink-0" />
        <div className="min-w-0">
          <h2 className="text-sm font-bold text-zinc-900 dark:text-white">{context.section === 'prepare' ? t('trainingStudio.phase.prepare', 'Prepare') : t('trainingStudio.train.title')}</h2>
          <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">{context.section === 'prepare'
            ? t('trainingStudio.flash.prepareSubtitle', 'Turn the album into the music tokens the Flash language model trains on.')
            : t('trainingStudio.train.subtitle')}</p>
        </div>
      </div>
    {view.error && !status && <p role="alert" className="text-xs text-red-500">{view.error}</p>}
    {view.loading && !status && <div role="status" className="flex items-center justify-center py-20 text-zinc-500 text-sm"><Loader2 size={18} className="animate-spin mr-2" />{t('trainingStudio.flash.loading', 'Loading Flash training status…')}</div>}
    {status && (context.section === 'prepare'
        ? <>
          <TrainingAllStagesCard description={t('trainingStudio.flash.allPrepare', 'Prepares music tokens, transcribing any missing ABC scores first. Training is on the Train page.')}
            disabled={view.busy || !!view.prepareBlockedReason}
            onRun={() => {
              const encoderId = flashLatentEncoderFor(status.latentEncoders);
              view.onPrepare({ modelWrittenPlans: true, ...(status.latentEncoders.some(e => e.id === encoderId && e.installed) ? { latentEncoderId: encoderId } : {}) });
            }} />
          <FlashPrepareCard key={view.scopeKey} datasetId={context.datasetId} status={status} busy={view.busy} preparing={view.preparing}
            blockedReason={view.prepareBlockedReason} onPrepare={view.onPrepare} />
        </>
        : <FlashTrainCard key={view.scopeKey} view={view} />)}
  </div>;
}

/** Every dataset's Flash runs, newest first: a Train multiple batch spreads them over datasets, and a
 *  worker's runs land here by the mirror. Opening one opens its dataset, so its ladder and Use this
 *  rung act on the open dataset as everywhere else. */
// eslint-disable-next-line react-refresh/only-export-components -- The registry exports the plug-in; the page is private to it.
function FlashReviewPage({ context }: { context: TrainingRenderContext }) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const openDataset = useTrainingStore(s => s.openDataset);
  const error = useTrainingStore(s => s.error);
  const query = useQuery(trainingQueries.flashReview());
  const rows = query.data?.rows ?? [];
  const [picked, setPicked] = useState({ datasetId: '', run: '' });
  const mine = rows.filter(r => r.datasetId === context.datasetId);
  const selected = picked.datasetId === context.datasetId && mine.some(r => r.run === picked.run) ? picked.run : mine[0]?.run ?? '';
  const open = (r: FlashReviewRow) => {
    setPicked({ datasetId: r.datasetId, run: r.run });
    if (r.datasetId !== context.datasetId || useTrainingStore.getState().loading) void openDataset(r.datasetId);
  };
  // A fresh pick also scrolls a second click on the same run. The ladder
  // renders nothing until its query answers, so wait for the first child.
  const reveal = useCallback((node: HTMLDivElement | null) => {
    if (!node || picked.datasetId !== context.datasetId || picked.run !== selected) return;
    if (node.firstElementChild) return node.scrollIntoView({ block: 'start' });
    const observer = new MutationObserver(() => {
      observer.disconnect();
      node.scrollIntoView({ block: 'start' });
    });
    observer.observe(node, { childList: true });
    return () => observer.disconnect();
  }, [picked, context.datasetId, selected]);
  return <div className="flex flex-col gap-4">
    <TrainingReviewHeader title={t('trainingStudio.review.title', 'Awaiting review')}
      description={t('trainingStudio.flash.reviewIntroAll', 'Every Flash run, newest first. Choose one to listen to its saved rungs, score them blind and pick one.')}
      actions={<button type="button" disabled={query.isFetching} aria-label={t('trainingStudio.flash.refresh', 'Refresh') as string}
        onClick={() => { void queryManager.invalidate(client, trainingQueries.flashReview().queryKey); }}
        className="p-1.5 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:bg-zinc-500/10"><RefreshCw size={13} className={query.isFetching ? 'animate-spin' : ''} /></button>} />
    {query.error && <p role="alert" className="text-xs text-red-500">{query.error.message}</p>}
    {query.isPending
      ? <div role="status" className="flex items-center justify-center py-20 text-zinc-500 text-sm"><Loader2 size={18} className="animate-spin mr-2" />{t('trainingStudio.flash.loading', 'Loading Flash training status…')}</div>
      : rows.length === 0
        ? <p className="text-xs text-zinc-500">{t('trainingStudio.flash.noRunsAll', 'No Flash runs yet. Train one on the Train page.')}</p>
        : <div className="flex flex-col gap-2">{rows.map(r => <div key={`${r.datasetId}:${r.run}`}
            className={r.datasetId === context.datasetId && r.run === selected ? 'rounded-lg ring-1 ring-amber-500/50' : ''}>
          <TrainingReviewRunRow onOpen={() => open(r)}>
            <span className="flex flex-col max-[1023px]:min-w-0 min-[1024px]:min-w-[220px]">
              <span className="font-semibold text-sm text-zinc-800 dark:text-zinc-100">{r.datasetName}</span>
              <span className="text-[10px] text-zinc-500 break-all">{r.run}</span>
            </span>
            <span className="text-[11px] text-zinc-600 dark:text-zinc-300 tabular-nums">
              {r.ditCheckpoints !== null
                ? t('trainingStudio.flash.reviewRungsDit', '{{lm}} LM · {{dit}} DiT rungs', { lm: r.checkpoints, dit: r.ditCheckpoints })
                : t('trainingStudio.review.rungs', '{{n}} rungs', { n: r.checkpoints })} · {r.step}/{r.steps}</span>
            {r.origin && <span className="text-[10px] px-1.5 py-0.5 rounded bg-sky-500/10 text-sky-700 dark:text-sky-300">{t('trainingStudio.review.fromWorker', 'from {{worker}}', { worker: r.origin })}</span>}
            <span className="flex-1" />
            {(r.finished || r.reviewed) && <span className="text-[11px] text-zinc-500">{r.finished ? t('trainingStudio.flash.reviewFinished', 'Rung picked') : t('trainingStudio.flash.reviewReviewed', 'Reviewed')}</span>}
            <span className="text-[11px] text-emerald-600 dark:text-emerald-400">{t(`trainingStudio.flash.runState.${r.state}`, r.state)}</span>
          </TrainingReviewRunRow>
          {error && picked.datasetId === r.datasetId && picked.run === r.run && r.datasetId !== context.datasetId &&
            <p role="alert" className="mt-1 text-xs text-red-500">{error}</p>}
        </div>)}
        </div>}
    {context.datasetId && selected && <div ref={reveal}>
      <FlashCheckpointLadder key={`${context.datasetId}:${selected}`} datasetId={context.datasetId} run={selected} />
    </div>}
  </div>;
}

export const flashPlugin: TrainingPlugin = {
  ...TRAINING_TARGETS.flash,
  chips: flashChips,
  readiness: flashReadiness,
  renderPrepare: context => <FlashPage context={context} />,
  renderTrain: context => <FlashPage context={context} />,
  renderReview: context => <FlashReviewPage context={context} />,
};
