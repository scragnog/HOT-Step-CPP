// flash.tsx — the Flash LM plug-in: Dataset, Prepare, Train, Review, with
// YuE2's components. Prepare is the stage shell with a Perform-all card; Train
// is FlashTrainCard (the run's ladder shows under it as rungs land); Review
// lists the dataset's runs and draws the ladder of the one picked.
import { Cpu, Loader2, RefreshCw } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useQueryClient } from '@tanstack/react-query';
import { FlashPrepareCard } from '@/components/training-studio/cards/FlashPrepareCard';
import { FlashSheetCard } from '@/components/training-studio/cards/FlashSheetCard';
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
import { FLASH_DEFAULT_LATENT_ENCODER } from '../../../../../server/src/contracts/flashTraining';

// eslint-disable-next-line react-refresh/only-export-components -- The registry exports the plug-in; the page is private to it.
function FlashPage({ context, review = false }: { context: TrainingRenderContext; review?: boolean }) {
  const { t } = useTranslation();
  const view: FlashTrainingView = useFlashController(context);
  const client = useQueryClient();
  const worker = useTrainingStore(s => s.trainingWorker);
  const [picked, setPicked] = useState({ scope: '', run: '' });
  const status = view.status;
  const runs = status?.runs ?? [];
  const selected = picked.scope === view.scopeKey && runs.some(r => r.run === picked.run) ? picked.run : runs.at(-1)?.run ?? '';
  return <div className="flex flex-col gap-4">
    {review ? <TrainingReviewHeader title={t('trainingStudio.review.title', 'Awaiting review')}
      description={t('trainingStudio.flash.reviewIntro', 'Choose a run to listen to its saved rungs, score them blind and pick one.')}
      actions={<button type="button" disabled={view.loading} aria-label={t('trainingStudio.flash.refresh', 'Refresh') as string}
        onClick={() => { void queryManager.invalidate(client, trainingQueries.flashStatus(worker, context.datasetId, false).queryKey); }}
        className="p-1.5 rounded-lg border border-zinc-300/70 dark:border-white/10 text-zinc-500 hover:bg-zinc-500/10"><RefreshCw size={13} className={view.loading ? 'animate-spin' : ''} /></button>} />
      : <div className="flex items-start gap-3">
        <Cpu size={18} className="text-amber-500 mt-0.5 flex-shrink-0" />
        <div className="min-w-0">
          <h2 className="text-sm font-bold text-zinc-900 dark:text-white">{context.section === 'prepare' ? t('trainingStudio.phase.prepare', 'Prepare') : t('trainingStudio.train.title')}</h2>
          <p className="text-xs text-zinc-600 dark:text-zinc-400 mt-0.5">{context.section === 'prepare'
            ? t('trainingStudio.flash.prepareSubtitle', 'Turn the album into the music tokens the Flash language model trains on.')
            : t('trainingStudio.train.subtitle')}</p>
        </div>
      </div>}
    {view.error && !review && !status && <p role="alert" className="text-xs text-red-500">{view.error}</p>}
    {view.loading && !status && <div role="status" className="flex items-center justify-center py-20 text-zinc-500 text-sm"><Loader2 size={18} className="animate-spin mr-2" />{t('trainingStudio.flash.loading', 'Loading Flash training status…')}</div>}
    {status && (review
      ? runs.length === 0
        ? <p className="text-xs text-zinc-500">{t('trainingStudio.flash.noRuns', 'No Flash runs for this dataset yet. Train one on the Train page.')}</p>
        : <>
          <div className="flex flex-col gap-2">{[...runs].reverse().map(r => <div key={r.run} className={r.run === selected ? 'rounded-lg ring-1 ring-amber-500/50' : ''}>
            <TrainingReviewRunRow onOpen={() => setPicked({ scope: view.scopeKey, run: r.run })}>
              <span className="font-semibold text-sm text-zinc-800 dark:text-zinc-100 max-[1023px]:min-w-0 min-[1024px]:min-w-[180px]">{r.run}</span>
              <span className="text-[11px] text-zinc-600 dark:text-zinc-300 tabular-nums">{t('trainingStudio.review.rungs', '{{n}} rungs', { n: r.checkpoints })} · {r.step}/{r.steps}</span>
              <span className="flex-1" />
              <span className="text-[11px] text-emerald-600 dark:text-emerald-400">{t(`trainingStudio.flash.runState.${r.state}`, r.state)}</span>
            </TrainingReviewRunRow></div>)}
          </div>
          {selected && <FlashCheckpointLadder key={selected} datasetId={context.datasetId} run={selected} />}
        </>
      : context.section === 'prepare'
        ? <>
          <TrainingAllStagesCard description={t('trainingStudio.flash.allPrepare', 'Runs lead sheets, then prepares music tokens. Training is on the Train page.')}
            disabled={view.busy || !!view.prepareBlockedReason}
            onRun={() => view.onPrepare({ modelWrittenPlans: true, ...(status.latentEncoders.some(e => e.id === FLASH_DEFAULT_LATENT_ENCODER && e.installed)
              ? { latentEncoderId: FLASH_DEFAULT_LATENT_ENCODER } : {}) })} />
          <FlashSheetCard datasetId={context.datasetId} status={status} busy={view.busy} remote={worker !== null} onPrepare={view.onPrepare} />
          <FlashPrepareCard key={view.scopeKey} datasetId={context.datasetId} status={status} busy={view.busy} preparing={view.preparing}
            blockedReason={view.prepareBlockedReason} onPrepare={view.onPrepare} />
        </>
        : <FlashTrainCard key={view.scopeKey} view={view} />)}
  </div>;
}

export const flashPlugin: TrainingPlugin = {
  ...TRAINING_TARGETS.flash,
  chips: flashChips,
  readiness: flashReadiness,
  renderPrepare: context => <FlashPage context={context} />,
  renderTrain: context => <FlashPage context={context} />,
  renderReview: context => <FlashPage context={context} review />,
};
