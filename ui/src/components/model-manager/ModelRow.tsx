// ModelRow.tsx — Single model entry in the catalogue

import React, { useState } from 'react';
import { Download, Trash2, CheckCircle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { DownloadProgressBar } from './DownloadProgressBar';
import type { RegistryFile, DownloadJob } from '@/types';
import { formatBytes } from '@/utils/format/format';
import { IconButton } from '@/components/shared/controls/IconButton';

interface Props {
  file: RegistryFile;
  downloadJob?: DownloadJob;
  onDownload: (fileId: string) => void;
  onCancel: (jobId: string) => void;
  onResume: (jobId: string) => void;
  onDelete: (filename: string) => void;
}

const quantColors: Record<string, string> = {
  BF16: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/20',
  F32: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/20',
  F16: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/20',
  Q8_0: 'bg-sky-500/15 text-sky-400 border-sky-500/20',
  Q6_K: 'bg-violet-500/15 text-violet-400 border-violet-500/20',
  Q5_K_M: 'bg-amber-500/15 text-amber-400 border-amber-500/20',
  Q4_K_M: 'bg-orange-500/15 text-orange-400 border-orange-500/20',
  MXFP4: 'bg-pink-500/15 text-pink-400 border-pink-500/20',
};

export const ModelRow: React.FC<Props> = ({
  file,
  downloadJob,
  onDownload,
  onCancel,
  onResume,
  onDelete,
}) => {
  const { t } = useTranslation();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const isDownloading =
    downloadJob &&
    (downloadJob.status === 'downloading' ||
      downloadJob.status === 'queued' ||
      downloadJob.status === 'paused' ||
      downloadJob.status === 'failed');

  return (
    <div className="group rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-100/30 dark:bg-zinc-800/30 hover:bg-zinc-100 dark:bg-zinc-800/60 hover:border-zinc-300 dark:border-white/10 transition-all p-3">
      {/* Main row */}
      <div className="flex items-center gap-3">
        {/* Name + quant badge */}
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2 mb-0.5">
            <span className="text-sm font-medium text-zinc-800 dark:text-zinc-200">
              {file.displayName}
            </span>
            {file.quant && (
              <span
                className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${quantColors[file.quant] || 'bg-zinc-200 dark:bg-zinc-700 text-zinc-600 dark:text-zinc-400 border-zinc-600'}`}
              >
                {file.quant}
              </span>
            )}
            {(file.tags ?? []).includes('recommended') && (
              <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded bg-pink-500/15 text-pink-400 border border-pink-500/20 uppercase tracking-wider">
                {t('models.recommended')}
              </span>
            )}
          </div>
          <p className="text-xs text-zinc-500 leading-relaxed truncate">{file.description}</p>
        </div>

        {/* Size */}
        <span className="text-xs text-zinc-500 font-mono flex-shrink-0 w-16 text-right">
          {formatBytes(file.sizeBytes, { zero: '—' })}
        </span>

        {/* Actions */}
        <div className="flex items-center gap-1.5 flex-shrink-0 w-28 justify-end">
          {file.installed && !file.outdated && !isDownloading && (
            <>
              {confirmDelete ? (
                <div className="flex items-center gap-1">
                  <button
                    onClick={() => {
                      onDelete(file.muscriptorModel ? file.id : file.filename);
                      setConfirmDelete(false);
                    }}
                    className="text-[10px] px-2 py-1 rounded bg-red-500/20 text-red-400 hover:bg-red-500/30 transition-colors"
                  >
                    {t('common.delete')}
                  </button>
                  <button
                    onClick={() => setConfirmDelete(false)}
                    className="text-[10px] px-2 py-1 rounded bg-zinc-200 dark:bg-zinc-700 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-600 transition-colors"
                  >
                    {t('common.cancel')}
                  </button>
                </div>
              ) : (
                <>
                  <span className="flex items-center gap-1 text-xs text-emerald-400">
                    <CheckCircle size={12} />
                    <span className="text-[10px]">{t('models.installed')}</span>
                  </span>
                  <IconButton
                    label={t('models.deleteModel')}
                    hint={t(
                      'models.deleteModelHint',
                      'Removes this file from disk. It can be downloaded again from the catalogue.',
                    )}
                    onClick={() => setConfirmDelete(true)}
                    className="p-1 rounded-lg text-zinc-600 hover:text-red-400 hover:bg-white/5 transition-colors opacity-0 group-hover:opacity-100"
                  >
                    <Trash2 size={12} />
                  </IconButton>
                </>
              )}
            </>
          )}
          {file.outdated && !isDownloading && (
            <button
              onClick={() => onDownload(file.id)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-amber-500 to-amber-600 text-white text-xs font-medium hover:from-amber-400 hover:to-amber-500 transition-all shadow-lg shadow-amber-500/10"
            >
              <Download size={12} />
              {t('models.update')}
            </button>
          )}
          {!file.installed && !isDownloading && (
            <button
              onClick={() => onDownload(file.id)}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-pink-500 to-pink-600 text-white text-xs font-medium hover:from-pink-400 hover:to-pink-500 transition-all shadow-lg shadow-pink-500/10"
            >
              <Download size={12} />
              {t('models.download')}
            </button>
          )}
        </div>
      </div>

      {/* Download progress (inline) */}
      {isDownloading && downloadJob && (
        <div className="mt-2">
          <DownloadProgressBar job={downloadJob} onCancel={onCancel} onResume={onResume} compact />
        </div>
      )}
    </div>
  );
};
