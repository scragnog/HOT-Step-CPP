// ImportTracksModal.tsx — bring audio you already have into the library.
//
// The post-processing chain only runs on a song row backed by a raw WAV, so a
// FLAC sitting in a folder had no way of reaching it. This is that way in:
// pick files, they are converted into the shape a render has and inserted as
// songs. Nothing here involves the generation engine — an imported track is
// just a track, and everything the library offers (post-processing, stems,
// export, playlists) works on it.
//
// Mounted once at the App root; opened from anywhere with openImportTracks().
//
// The pieces: `importTracks/files.ts` decides which files qualify,
// `importTracks/runImport.ts` is the upload → convert → post-process job,
// `DropZone` owns the hover state of the drop target, `PickedFileList` draws the
// queue. What is left here is the modal's own state machine and its markup.

import React, { useCallback, useState } from 'react';
import { readString, writeString } from '@/utils/storage/storageJson';
import { AlertTriangle, Loader2, Upload, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAuth } from '@/context/AuthContext';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { formatBytes, formatPercent } from '@/utils/format/format';
import { useAppEvent } from '@/hooks/useAppEvent';
import { errorMessage } from '@/utils/format/errorMessage';
import { Modal } from '@/components/shared/overlays/Modal';
import { mergePickedFiles } from './importTracks/files';
import { runImport, type ImportFailure } from './importTracks/runImport';
import { DropZone } from './importTracks/DropZone';
import { PickedFileList } from './importTracks/PickedFileList';

/** Whether to run post-processing on what was imported. Remembered because it
 *  is a per-user habit, not a per-import decision. */
const PP_PREF_KEY = 'hs-import-runPostProcess';

type Phase = 'picking' | 'uploading' | 'converting' | 'done';

export const ImportTracksModal: React.FC = () => {
  const { t } = useTranslation();
  const { token } = useAuth();
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<File[]>([]);
  const [phase, setPhase] = useState<Phase>('picking');
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState('');
  const [failures, setFailures] = useState<ImportFailure[]>([]);
  const [importedCount, setImportedCount] = useState(0);
  const [description, setDescription] = useState('');
  const [runPp, setRunPp] = useState(() => readString(PP_PREF_KEY) === '1');

  const busy = phase === 'uploading' || phase === 'converting';

  const close = useCallback(() => {
    setOpen(false);
    setFiles([]);
    setPhase('picking');
    setProgress(0);
    setError('');
    setFailures([]);
    setImportedCount(0);
  }, []);

  useAppEvent('open-import-tracks', () => {
    setOpen(true);
    setPhase('picking');
    setFiles([]);
    setError('');
    setFailures([]);
    setImportedCount(0);
    setProgress(0);
  });

  const addFiles = useCallback(
    (incoming: FileList | null) => {
      const merged = mergePickedFiles(files, incoming);
      setError(
        merged.rejected > 0
          ? t('library.importSkippedTypes', {
              defaultValue: '{{n}} file(s) skipped — not an audio type this can read.',
              n: merged.rejected,
            })
          : '',
      );
      setFiles(merged.files);
    },
    [files, t],
  );

  // StableStep refines towards a text description. A generated track gets one
  // from the prompt it came from; an imported one has only this field and the
  // file's own genre tag, and with neither the server refuses that stage
  // rather than refining towards a generic "Instrumental track".
  const ppNeedsDescription = runPp && !description.trim();

  const doImport = useCallback(async () => {
    if (!token || files.length === 0) return;
    setError('');
    setFailures([]);
    setPhase('uploading');
    setProgress(0);

    try {
      const outcome = await runImport({
        files,
        description,
        runPp,
        onProgress: setProgress,
        onConverting: () => setPhase('converting'),
      });
      setImportedCount(outcome.imported);
      setFailures(outcome.failures);
      if (outcome.failures.length === 0) {
        close();
        return;
      }
      setPhase('done');
    } catch (err) {
      setError(errorMessage(err) || 'Import failed');
      setPhase('picking');
    }
  }, [token, files, runPp, description, close]);

  if (!open) return null;

  const totalBytes = files.reduce((sum, f) => sum + f.size, 0);

  return (
    <Modal
      onClose={close}
      busy={busy}
      labelledBy="import-tracks-title"
      panelClassName="w-full max-w-lg max-h-[90vh] flex flex-col rounded-2xl overflow-hidden"
    >
        {/* Header */}
        <div className="flex items-center gap-2 px-5 py-4 border-b border-zinc-200 dark:border-white/10">
          <Upload size={16} className="text-pink-400 flex-shrink-0" />
          <div className="flex-1 min-w-0">
            <h3 id="import-tracks-title" className="text-sm font-semibold text-zinc-800 dark:text-zinc-100">
              {t('library.importTitle', 'Upload into Library')}
            </h3>
            <p className="text-xs text-zinc-500">
              {t('library.importSubtitle', 'Add tracks you already have — no generation involved.')}
            </p>
          </div>
          <button
            onClick={close}
            disabled={busy}
            className="p-1 rounded text-zinc-500 hover:text-zinc-800 dark:hover:text-white hover:bg-black/5 dark:hover:bg-white/10 transition-colors disabled:opacity-40"
          >
            <X size={16} />
          </button>
        </div>

        {/* Body */}
        <div className="px-5 py-4 space-y-3 flex-1 min-h-0 overflow-y-auto">
          <DropZone busy={busy} onFiles={addFiles} />
          <PickedFileList
            files={files}
            busy={busy}
            onRemove={(index) => setFiles((prev) => prev.filter((_, idx) => idx !== index))}
          />

          {/* What the track sounds like */}
          <div className="space-y-1">
            <ParamLabel
              label={t('library.importDescription', 'Description (optional)')}
              className="text-xs font-medium text-zinc-500"
              info={t(
                'library.importDescriptionHint',
                'Applied to every file in this batch, and used as the genre tag when the file has none. ' +
                  'StableStep refines towards it — without one, that stage is refused.',
              )}
            />
            <input
              type="text"
              value={description}
              disabled={busy}
              onChange={(e) => setDescription(e.target.value)}
              placeholder={t(
                'library.importDescriptionPlaceholder',
                'dark synthwave, analog bass, driving 4/4',
              )}
              className="w-full px-3 py-2 rounded-lg text-xs bg-transparent border border-zinc-200 dark:border-white/10 text-zinc-800 dark:text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-pink-400/60 disabled:opacity-50"
            />
          </div>

          {/* Post-processing opt-in */}
          <Toggle
            accent="pink"
            checked={runPp}
            disabled={busy}
            onChange={(checked) => {
              setRunPp(checked);
              writeString(PP_PREF_KEY, checked ? '1' : '0');
            }}
            label={t('library.importRunPp', 'Run post-processing after import')}
            info={t(
              'library.importRunPpHint',
              'Uses the chain configured in the Post-Processing menu, one track at a time. ' +
                'You can also run it later from a track’s menu.',
            )}
          />

          {ppNeedsDescription && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-500">
              <AlertTriangle size={12} className="mt-0.5 flex-shrink-0" />
              <span>
                {t(
                  'library.importPpNoDescription',
                  'No description given. If StableStep is on in your chain it will be refused for any ' +
                    'file without a genre tag of its own — every other stage still runs.',
                )}
              </span>
            </div>
          )}

          {/* Progress */}
          {busy && (
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
                <Loader2 size={13} className="animate-spin text-pink-400" />
                {phase === 'uploading'
                  ? t('library.importUploading', 'Uploading {{size}}…', {
                      size: formatBytes(totalBytes),
                    })
                  : t('library.importConverting', 'Converting and adding to the library…')}
              </div>
              <div className="h-1 rounded-full bg-zinc-200 dark:bg-white/10 overflow-hidden">
                <div
                  className={`h-full bg-pink-500 transition-all ${phase === 'converting' ? 'animate-pulse' : ''}`}
                  style={{ width: formatPercent(phase === 'converting' ? 1 : progress) }}
                />
              </div>
            </div>
          )}

          {/* Errors */}
          {!!error && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-amber-500/10 border border-amber-500/20 text-[11px] text-amber-500">
              <AlertTriangle size={12} className="mt-0.5 flex-shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {failures.length > 0 && (
            <div className="px-3 py-2 rounded-lg bg-red-500/10 border border-red-500/20 text-[11px] text-red-400 space-y-1">
              <div className="font-semibold">
                {t('library.importPartial', '{{ok}} imported, {{bad}} failed', {
                  ok: importedCount,
                  bad: failures.length,
                })}
              </div>
              {failures.map((f) => (
                <div key={f.file} className="text-red-300/90">
                  <span className="font-medium">{f.file}</span> — {f.error}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-zinc-200 dark:border-white/10">
          <button
            onClick={close}
            disabled={busy}
            className="px-3 py-1.5 rounded-lg text-xs text-zinc-600 dark:text-zinc-400 hover:bg-black/5 dark:hover:bg-white/10 transition-colors disabled:opacity-40"
          >
            {phase === 'done' ? t('common.close', 'Close') : t('common.cancel', 'Cancel')}
          </button>
          <button
            onClick={doImport}
            disabled={busy || files.length === 0 || !token}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-pink-500/15 text-pink-400 border border-pink-500/25 hover:bg-pink-500/25 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {busy ? <Loader2 size={12} className="animate-spin" /> : <Upload size={12} />}
            {files.length === 1
              ? t('library.importActionOne', 'Import 1 track')
              : t('library.importActionMany', 'Import {{n}} tracks', { n: files.length })}
          </button>
        </div>
    </Modal>
  );
};
