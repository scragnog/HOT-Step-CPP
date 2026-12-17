// ModelsMissingBanner.tsx — dismissible strip pointing at the Model Manager when
// the active backend is up but its own weight files are absent.
//
// Never auto-starts a download; opening the manager is the user's choice. Moved
// out of GlobalParamBar.
import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle, Download, X } from 'lucide-react';
import type { ModelsMissing } from './useBarVisibility';

export interface ModelsMissingBannerProps {
  missing: ModelsMissing;
  onOpenManager: () => void;
  onDismiss: () => void;
}

export const ModelsMissingBanner: React.FC<ModelsMissingBannerProps> = ({
  missing,
  onOpenManager,
  onDismiss,
}) => {
  const { t } = useTranslation();

  return (
    <div className="flex items-center gap-2 px-4 py-2 border-t border-amber-500/20 bg-amber-500/10 text-xs text-amber-700 dark:text-amber-400">
      <AlertTriangle size={14} className="flex-shrink-0" />
      <span className="flex-1">
        {t('globalBar.modelsMissing', {
          backend: missing.backendName,
          hint: missing.hint ? ` — ${missing.hint}` : '',
        })}
      </span>
      <button
        onClick={onOpenManager}
        className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 text-amber-700 dark:text-amber-300 font-medium transition-colors"
      >
        <Download size={12} />
        {t('globalBar.getModels')}
      </button>
      <button
        onClick={onDismiss}
        className="p-1 rounded-lg hover:bg-amber-500/15 text-amber-600 dark:text-amber-400 transition-colors"
        aria-label={t('common.dismiss')} data-tooltip={t('common.dismiss')}
      >
        <X size={12} />
      </button>
    </div>
  );
};
