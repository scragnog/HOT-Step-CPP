import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { RefreshCw } from 'lucide-react';
import type { UpdateApplyResult, UpdateRestartAttempt } from '../../services/updatesApi';
import { updateReconnectOptions } from '../../queries/shell-queue/settings';
import { updateVersion } from '../../stores/updatesViewState';
import { formatDateTime } from '@/utils/format/dateUtils';
export function UpdateOutcome({ result }: { result: UpdateApplyResult }) {
  const { t } = useTranslation();
  return (
    <>
      <p>{t(`settings.updates.outcome.${result.outcome}`, { version: updateVersion(result) })}</p>
      {result.message && <p className="setting-description">{result.message}</p>}
      <time className="setting-description" dateTime={result.at}>
        {formatDateTime(result.at)}
      </time>
    </>
  );
}

export function UpdateReconnectOverlay({ attempt }: { attempt: UpdateRestartAttempt }) {
  const { t } = useTranslation();
  const result = useQuery(updateReconnectOptions(attempt)).data;
  const [overdue, setOverdue] = useState(false);
  // The dialog opens from its ref callback, which runs on mount. The overdue
  // deadline is measured from the attempt's own start, so the remaining time is
  // read once, in an effect, rather than during render.
  useEffect(() => {
    const left = Math.max(0, 300_000 - (Date.now() - attempt.startedAt));
    const id = window.setTimeout(() => setOverdue(true), left);
    return () => window.clearTimeout(id);
  }, [attempt.startedAt]);
  const openDialog = (el: HTMLDialogElement | null) => {
    if (el && !el.open) el.showModal();
  };

  return createPortal(
    <dialog
      ref={openDialog}
      className="settings-update-overlay"
      aria-labelledby="update-reconnect-title"
      onCancel={(e) => e.preventDefault()}
    >
      <div className="settings-update-overlay-card" role="status" aria-live="polite">
        <RefreshCw size={24} className={result ? '' : 'animate-spin'} aria-hidden="true" />
        <h2 id="update-reconnect-title">
          {t(result ? 'settings.updates.finished' : 'settings.updates.restarting')}
        </h2>
        {result ? (
          <>
            <UpdateOutcome result={result} />
            <button
              type="button"
              className="settings-save-btn"
              onClick={() => window.location.reload()}
              autoFocus
            >
              {t('settings.updates.reload')}
            </button>
          </>
        ) : (
          <p>
            {t(overdue ? 'settings.updates.reconnectTimeout' : 'settings.updates.reconnectWaiting')}
          </p>
        )}
      </div>
    </dialog>,
    document.body,
  );
}
