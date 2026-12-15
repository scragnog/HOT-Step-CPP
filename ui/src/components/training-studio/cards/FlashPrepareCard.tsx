// FlashPrepareCard.tsx — the Flash Prepare stage on YuE2's stage shell: the
// album's audio becomes Flash music tokens (ace-train flash-prepare).
import { Database, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { FlashPrepareRequest, FlashStatusResponse } from '../../../../../server/src/contracts/flashTraining';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { Yue2StageCard } from './Yue2StageCard';

export function FlashPrepareCard({ datasetId, status, busy, preparing, blockedReason, onPrepare }: {
  datasetId: string;
  status: FlashStatusResponse;
  busy: boolean;
  preparing: boolean;
  blockedReason?: string;
  onPrepare: (request?: FlashPrepareRequest) => void;
}) {
  const { t } = useTranslation();
  const job = useActiveTrainingJob();
  const mine = job?.kind === 'flash-prepare' && job.datasetId === datasetId;
  const p = status.prepared;
  const ready = !!p && !p.stale && p.songs > 0;
  return <Yue2StageCard icon={<Database size={16} className="text-amber-500" />}
    title={t('trainingStudio.flash.prepare', 'Music tokens')}
    done={ready}
    action={<div className="flex items-center gap-3 flex-wrap">
      <p className="text-xs text-zinc-500" aria-live="polite">
        {p ? t('trainingStudio.flash.prepareCounts', '{{songs}} song(s) · {{tokens}} tokens{{stale}}', {
          songs: p.songs, tokens: p.tokens.toLocaleString(), stale: p.stale ? ` · ${t('trainingStudio.flash.stale', 'dataset changed since: prepare again')}` : '' })
          : t('trainingStudio.flash.notPrepared', 'Not prepared yet')}
      </p>
      {blockedReason && <p className="text-xs text-amber-600 dark:text-amber-400">{blockedReason}</p>}
      <button type="button" className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 disabled:opacity-40 transition-colors flex items-center gap-1.5"
        disabled={busy || !!blockedReason} onClick={() => onPrepare()}>
        {preparing && <Loader2 size={12} className="animate-spin" />}
        {preparing ? t('trainingStudio.flash.preparing', 'Preparing…') : p ? t('trainingStudio.flash.prepareAgain', 'Prepare again') : t('trainingStudio.flash.prepareStart', 'Prepare tokens')}
      </button>
    </div>}
    footer={mine && <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10"><JobProgress /></div>}>
    <p className="text-xs text-zinc-500">{t('trainingStudio.flash.prepareInfo',
      'Listens to every labelled song with the MERT audio model and turns it into the music tokens the Flash language model writes. Each song needs its caption and lyrics, and a song marked excluded is skipped. Preparing again replaces the earlier tokens, so do it after the dataset changes.')}</p>
    {p && <p className="mt-2 text-xs text-zinc-500">{t('trainingStudio.flash.prepareSoft', p.hasTopK
      ? 'The head\'s top eight guesses per frame are saved too, so soft targets are available.'
      : 'No top-eight files: soft targets are off for this preparation.')}</p>}
  </Yue2StageCard>;
}
