import { useTranslation } from 'react-i18next';
import { useAppEvent } from '@/hooks/useAppEvent';
import { revealDownload } from '@/services/shellTransport';
import { toastError, toastSuccess } from '@/utils/toast';

/** Download-saved events: say where the file went, with a shortcut to the folder. */
export function useDownloadSavedToast(): void {
  const { t } = useTranslation();
  useAppEvent('hotstep:download-saved', ({ path, error }) => {
    if (error) {
      toastError(t('download.saveFailed', 'Download failed: {{error}}', { error }));
      return;
    }
    if (!path) return;
    toastSuccess(
      <div className="flex flex-col gap-1">
        <span className="break-all">{t('download.savedTo', 'Saved to {{path}}', { path })}</span>
        <button
          className="self-start text-sm font-medium text-pink-500 hover:text-pink-400 underline"
          onClick={() => {
            void revealDownload(path);
          }}
        >
          {t('download.openFolder', 'Open folder')}
        </button>
      </div>,
    );
  });
}
