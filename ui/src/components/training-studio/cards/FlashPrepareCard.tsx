// FlashPrepareCard.tsx — the Flash Prepare stage on YuE2's stage shell: the
// album's audio becomes Flash music tokens (ace-train flash-prepare).
import { Database, Loader2 } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FLASH_DEFAULT_LATENT_ENCODER } from '../../../../../server/src/contracts/flashTraining';
import { Toggle } from '@/components/shared/controls/Toggle';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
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
  const [includeLatents, setIncludeLatents] = useState(true);
  const [modelWrittenPlans, setModelWrittenPlans] = useState(true);
  const [encoderId, setEncoderId] = useState(FLASH_DEFAULT_LATENT_ENCODER);
  const latentsLabel = t('trainingStudio.flash.prepareLatents', 'Also prepare DiT latents');
  const planLabel = t('trainingStudio.flash.modelWrittenPlans', 'Model-written plans');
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
        disabled={busy || !!blockedReason || (includeLatents && !status.latentEncoders.some(e => e.id === encoderId && e.installed))}
        onClick={() => onPrepare({
          ...(includeLatents ? { latentEncoderId: encoderId } : {}),
          ...(modelWrittenPlans ? { modelWrittenPlans: true } : {}),
        })}>
        {preparing && <Loader2 size={12} className="animate-spin" />}
        {preparing ? t('trainingStudio.flash.preparing', 'Preparing…') : p ? t('trainingStudio.flash.prepareAgain', 'Prepare again') : t('trainingStudio.flash.prepareStart', 'Prepare tokens')}
      </button>
    </div>}
    footer={mine && <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10"><JobProgress /></div>}>
    <p className="text-xs text-zinc-500">{t('trainingStudio.flash.prepareInfo',
      'Listens to every labelled song with the MERT audio model and turns it into the music tokens the Flash language model writes. Each song needs its caption and lyrics, and a song marked excluded is skipped. Preparing again replaces the earlier tokens, so do it after the dataset changes.')}</p>
    <p className="mt-2 text-xs text-zinc-500">{t('trainingStudio.flash.sheetsInfo', 'Lead sheets: missing scores are transcribed before music tokens. Existing scores are kept.')}</p>
    {p?.scoredSongs !== undefined && <p className="mt-1 text-xs text-zinc-500">{t('trainingStudio.flash.sheetCounts', '{{done}} of {{total}} prepared songs have a lead sheet.', { done: p.scoredSongs, total: p.songs })}</p>}
    <div className="mt-3 space-y-2">
      <Toggle accent="amber" disabled={busy} checked={includeLatents} aria-label={latentsLabel} defaultValue={true} onChange={setIncludeLatents}
        label={latentsLabel}
        info={t('trainingStudio.flash.prepareLatentsInfo', 'Encode audio as Flash latents for DiT adapter training.')} />
      {includeLatents && <StyledSelect accent="amber" value={encoderId} disabled={busy} onChange={setEncoderId}
        options={status.latentEncoders.map(e => ({ value: e.id, label: e.name + (e.installed ? '' : ' (install from Models)'), disabled: !e.installed }))} />}
      {p?.latentEncoderId && <p className="text-xs text-zinc-500">{t('trainingStudio.flash.latentsReady', 'DiT latents: {{encoder}}', { encoder: p.latentEncoderId })}</p>}
      <Toggle accent="amber" disabled={busy} checked={modelWrittenPlans} defaultValue={true} onChange={setModelWrittenPlans}
        label={planLabel} aria-label={planLabel}
        info={t('trainingStudio.flash.modelWrittenPlansInfo', "The base Flash LM writes each song's plan description and keeps the dataset's tempo, key, time signature and duration when available. Adds about 1–2 seconds per song.")} />
    </div>
    {p && <p className="mt-2 text-xs text-zinc-500">{t('trainingStudio.flash.prepareSoft', p.hasTopK
      ? 'The head\'s top eight guesses per frame are saved too, so soft targets are available.'
      : 'No top-eight files: soft targets are off for this preparation.')}</p>}
  </Yue2StageCard>;
}
