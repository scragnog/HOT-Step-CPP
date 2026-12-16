import { FileMusic, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import type { FlashPrepareRequest, FlashStatusResponse } from '../../../../../server/src/contracts/flashTraining';
import { JobProgress } from '@/components/training-studio/panels/JobProgress';
import { useActiveTrainingJob } from '@/queries/training-runs/hooks';
import { Yue2StageCard } from './Yue2StageCard';

export function FlashSheetCard({ datasetId, status, busy, remote, onPrepare }: {
  datasetId: string; status: FlashStatusResponse; busy: boolean; remote: boolean;
  onPrepare: (request?: FlashPrepareRequest) => void;
}) {
  const { t } = useTranslation();
  const job = useActiveTrainingJob();
  const transcribing = job?.datasetId === datasetId && job.kind === 'flash-prepare' && job.phase === 'transcribing';
  const { total, scored, missing, model, missingModels } = status.sheets;
  return <Yue2StageCard icon={<FileMusic size={16} className="text-amber-500" />}
    title={t('trainingStudio.yue2ar.sheetTitle', 'Lead sheets')}
    done={total > 0 && missing === 0}
    action={<div className="flex items-center gap-3 flex-wrap">
      <p className="text-xs text-zinc-500" aria-live="polite">{t('trainingStudio.flash.sheetStatus', '{{scored}} of {{total}} songs have a lead sheet · {{missing}} missing', { scored, total, missing })} · {model} · {missingModels.length ? t('trainingStudio.flash.sheetNotInstalled', 'not installed') : t('trainingStudio.flash.sheetInstalled', 'installed')}</p>
      {missingModels.length > 0 && <p className="text-xs text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.sheetMissingModels', 'Install the SheetSage2 transcriber from Models: {{files}}', { files: missingModels.join(', ') })}</p>}
      {remote && <p className="text-xs text-amber-600 dark:text-amber-400">{t('trainingStudio.flash.localOnly', 'Flash training runs on this PC only. Set Train on to this PC.')}</p>}
      <button type="button" disabled={busy || remote || !missing || missingModels.length > 0 || !status.trainable}
        onClick={() => onPrepare({ sheetOnly: true })}
        className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 disabled:opacity-40 transition-colors flex items-center gap-1.5">
        {transcribing && <Loader2 size={12} className="animate-spin" />}{t('trainingStudio.yue2ar.sheetRun', 'Transcribe')}
      </button>
    </div>}
    footer={transcribing && <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/10"><JobProgress /></div>}>
    <p className="text-xs text-zinc-500">{t('trainingStudio.flash.sheetDescription', 'Transcribes missing lead sheets from each usable song. Existing scores are kept; a song whose transcription fails can still be prepared without a score.')}</p>
  </Yue2StageCard>;
}
