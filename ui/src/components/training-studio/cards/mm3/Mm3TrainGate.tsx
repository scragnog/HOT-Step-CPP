// Mm3TrainGate.tsx — what stands between the MM3 form and the Start button.
//
// Split out of `Mm3TrainCard.tsx`: the loading spinner, the missing-model
// warning and the "export the codes first" block. They are gates, not fields —
// the form below them never renders until one of them is satisfied.
//
// For MM3, codes are what preprocessing means, so this card only GATES on them
// (the export itself is phase 2, `Mm3CodesCard`): there is one place to run the
// export and one place to run training. A batch exports its own codes, which is
// why it never reads as "needs codes".

import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, Loader2 } from 'lucide-react';

import type { Mm3Status } from '@/services/training/mm3-types';

export type Mm3TrainGateProps = {
  status: Mm3Status | null;
  /** The status request's own failure; `null` while it is still in flight. */
  error: string | null;
  /** A batch draft is open, so it will export the codes it needs. */
  hasBatch: boolean;
  onGoToCodes: () => void;
  children: React.ReactNode;
};

export const Mm3TrainGate: React.FC<Mm3TrainGateProps> = ({
  status,
  error,
  hasBatch,
  onGoToCodes,
  children,
}) => {
  const { t } = useTranslation();

  if (!status && !error) {
    return (
      <div className="flex min-h-[320px] w-full flex-1 items-center justify-center text-zinc-500 text-sm">
        <Loader2 size={18} className="animate-spin mr-2" /> …
      </div>
    );
  }

  const trainBlocked = (status?.missingForTrain.length ?? 0) > 0;
  if (trainBlocked) {
    return (
      <div className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400">
        <AlertTriangle size={14} className="mt-0.5 flex-shrink-0" />
        <span>
          {t('trainingStudio.mm3.missing', 'Missing model files')}:{' '}
          {status?.missingForTrain.join(', ')}
        </span>
      </div>
    );
  }

  const hasCodes = (status?.codes ?? 0) > 0;
  const hasLaundered = (status?.codesLaundered ?? 0) > 0;
  if (!hasCodes && !hasLaundered && !hasBatch) {
    return (
      <div className="flex flex-col items-start gap-3">
        <div className="flex items-start gap-2 text-xs text-zinc-500">
          <AlertTriangle size={14} className="mt-0.5 flex-shrink-0" />
          {t(
            'trainingStudio.mm3.needsCodes',
            'Export the RVQ codes first — training reads them, not the audio.',
          )}
        </div>
        <button
          onClick={onGoToCodes}
          className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500/15 border border-amber-500/25 text-amber-600 dark:text-amber-400 hover:bg-amber-500/25 transition-colors"
        >
          {t('trainingStudio.mm3.goToCodes', 'Go to Codes')}
        </button>
      </div>
    );
  }

  return <>{children}</>;
};
