// NewDatasetWizard.tsx — "New dataset" import step
//
// Pick a folder, name it, choose a trigger word. The scan preview is a
// read-only look at what the server found on disk before anything is created.

import React, { useEffect, useState } from 'react';
import { Modal } from '@/components/shared/overlays/Modal';
import { AlertTriangle, FolderOpen, Info, Loader2, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useQuery } from '@tanstack/react-query';
import { trainingQueries as tq } from '@/queries/training-data/queries';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { useTrainingStore } from '@/stores/trainingStore';
import { FolderPicker } from '@/components/training-studio/panels/FolderPicker';
import { VOCAL_LANGUAGES } from '@/constants/languages';
import { baseName } from '@/utils/paths/baseName';
import { errorMessage } from '@/utils/format/errorMessage';

/** Same shape as the server's slugify: lowercase, [a-z0-9-_], collapsed. */
function slugify(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9\-_]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^[-_]+|[-_]+$/g, '')
    .slice(0, 64);
}

interface NewDatasetWizardProps {
  open: boolean;
  onClose: () => void;
}

/** The path field is free text; a scan per keystroke would recursive-readdir the
 *  server once per character and flash "Directory not found" for every prefix. */
const SCAN_DEBOUNCE_MS = 400;

export const NewDatasetWizard: React.FC<NewDatasetWizardProps> = ({ open, onClose }) => {
  const { t } = useTranslation();
  const createDataset = useTrainingStore((s) => s.createDataset);
  const worker = useTrainingStore((s) => s.trainingWorker);

  const [sourceDir, setSourceDir] = useState('');
  const [recursive, setRecursive] = useState(true);
  const [name, setName] = useState('');
  const [nameTouched, setNameTouched] = useState(false);
  const [triggerTouched, setTriggerTouched] = useState(false);
  const [customTag, setCustomTag] = useState('');
  const [language, setLanguage] = useState('en');
  const [pickerOpen, setPickerOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  // Reset each time the modal is opened fresh. (The scan preview below is
  // derived from sourceDir, so clearing it clears the preview too.) Render-time,
  // keyed on the open transition, so the dialog never paints the last draft.
  const [wasOpen, setWasOpen] = useState(open);
  if (open !== wasOpen) {
    setWasOpen(open);
    if (open) {
      setSourceDir('');
      setRecursive(true);
      setName('');
      setNameTouched(false);
      setTriggerTouched(false);
      setCustomTag('');
      setLanguage('en');
      setCreateError(null);
    }
  }

  // The path field is free text; scan only the settled value, not every
  // keystroke. Debouncing here (not inside the query) keeps useQuery's key
  // stable per edit-burst, so a slow scan of an earlier prefix can never land
  // over the one the user stopped on — each dir is its own cache entry.
  const [scanDir, setScanDir] = useState('');
  useEffect(() => {
    if (!sourceDir) return; // cleared path → the query disables via `enabled` below
    const handle = window.setTimeout(() => setScanDir(sourceDir), SCAN_DEBOUNCE_MS);
    return () => window.clearTimeout(handle);
  }, [sourceDir]);

  const scanQuery = useQuery({
    ...tq.scanPreview(worker, scanDir, recursive),
    // Never scan an empty or not-yet-settled path; a cleared field disables it.
    enabled: open && sourceDir !== '' && scanDir !== '',
  });
  const showScan = sourceDir !== '';
  const preview = showScan ? (scanQuery.data ?? null) : null;
  // Spinner only while a not-yet-cached path is scanning (a cached revisit
  // shows instantly and refetches in the background).
  const scanning = showScan && scanQuery.isFetching && !scanQuery.data;
  const scanError =
    showScan && scanQuery.error
      ? scanQuery.error instanceof Error
        ? scanQuery.error.message
        : 'Scan failed'
      : null;

  if (!open) return null;

  // Name defaults to the selected folder's own name; trigger word follows the
  // name. Each stops auto-following the moment the user edits it.
  const folderName = baseName(sourceDir.replace(/[\\/]+$/, ''));
  const effectiveName = nameTouched ? name : folderName;
  const effectiveTag = triggerTouched ? customTag : slugify(effectiveName);
  const canCreate =
    !!sourceDir && !!effectiveName.trim() && !creating && !!preview && preview.audioFiles > 0;

  const handleCreate = async () => {
    if (!canCreate) return;
    setCreating(true);
    setCreateError(null);
    try {
      await createDataset({
        name: effectiveName.trim(),
        sourceDir,
        recursive,
        customTag: effectiveTag,
        defaultLanguage: language || 'en',
      });
      onClose();
    } catch (err) {
      setCreateError(err instanceof Error ? errorMessage(err) : 'Failed to create dataset');
    } finally {
      setCreating(false);
    }
  };

  const field =
    'w-full rounded-lg px-3 py-2 text-sm bg-zinc-100 dark:bg-black/20 border border-zinc-300 dark:border-white/10 text-zinc-800 dark:text-zinc-200 placeholder-zinc-400 dark:placeholder-zinc-600 focus:outline-none focus:border-amber-500';

  return (
    <>
      <Modal
        onClose={onClose}
        labelledBy="new-dataset-wizard-title"
        panelClassName="w-full max-[1023px]:max-w-full min-[1024px]:w-[620px] max-h-[85vh] max-[1023px]:max-h-[100dvh] flex flex-col overflow-hidden rounded-xl"
      >
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-zinc-200 dark:border-white/5">
          <h3
            id="new-dataset-wizard-title"
            className="text-sm font-semibold text-zinc-900 dark:text-white"
          >
            {t('trainingStudio.wizard.title')}
          </h3>
          <button
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-800 dark:hover:text-white transition-colors"
          >
            <X size={16} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-5 py-4 flex flex-col gap-4">
          {/* Folder */}
          <div className="flex flex-col gap-1.5">
            <ParamLabel
              label={t('trainingStudio.wizard.folder')}
              info={t('trainingStudio.wizard.folderInfo')}
            />
            <div className="flex gap-2">
              <input
                type="text"
                value={sourceDir}
                onChange={(e) => setSourceDir(e.target.value)}
                placeholder={t('trainingStudio.wizard.pathPlaceholder')}
                className={`${field} font-mono text-xs`}
              />
              <button
                onClick={() => setPickerOpen(true)}
                className="flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors whitespace-nowrap"
              >
                <FolderOpen size={14} /> {t('trainingStudio.wizard.browse')}
              </button>
            </div>
            <Toggle
              accent="amber"
              checked={recursive}
              onChange={setRecursive}
              label={t('trainingStudio.wizard.recursive')}
              info={t('trainingStudio.wizard.recursiveInfo')}
              className="mt-1"
            />
          </div>

          {/* Scan preview */}
          {scanning && (
            <div className="flex items-center gap-2 text-xs text-zinc-500">
              <Loader2 size={14} className="animate-spin" /> {t('trainingStudio.wizard.scanning')}
            </div>
          )}
          {scanError && (
            <div className="px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">
              {scanError}
            </div>
          )}
          {preview && !scanning && (
            <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20 p-3 flex flex-col gap-2">
              <div className="text-sm font-semibold text-zinc-800 dark:text-zinc-200">
                {preview.audioFiles > 0
                  ? t('trainingStudio.wizard.found', { count: preview.audioFiles })
                  : t('trainingStudio.wizard.foundNone')}
              </div>
              {preview.withSidecar > 0 && (
                <div className="text-xs text-zinc-600 dark:text-zinc-400">
                  {t('trainingStudio.wizard.withSidecar', { count: preview.withSidecar })}
                </div>
              )}
              {Object.keys(preview.extensions).length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(preview.extensions).map(([ext, n]) => (
                    <span
                      key={ext}
                      className="text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-zinc-200/70 dark:bg-white/5 text-zinc-600 dark:text-zinc-400"
                    >
                      {ext} {n}
                    </span>
                  ))}
                </div>
              )}
              {preview.sampleNames.length > 0 && (
                <div
                  className="text-[11px] text-zinc-500 font-mono truncate"
                  data-tooltip={preview.sampleNames.join('\n')}
                >
                  {preview.sampleNames.slice(0, 10).join(' · ')}
                </div>
              )}
              {preview.hasDatasetJson && (
                <div className="flex items-start gap-2 text-xs text-sky-600 dark:text-sky-400">
                  <Info size={13} className="mt-0.5 flex-shrink-0" />
                  {t('trainingStudio.wizard.hasDatasetJson')}
                </div>
              )}
              {preview.audioFiles > 0 && preview.audioFiles < 10 && (
                <div className="flex items-start gap-2 text-xs text-amber-600 dark:text-amber-400">
                  <AlertTriangle size={13} className="mt-0.5 flex-shrink-0" />
                  {t('trainingStudio.wizard.smallWarning', { count: preview.audioFiles })}
                </div>
              )}
            </div>
          )}

          {/* Name + trigger */}
          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1.5">
              <ParamLabel
                label={t('trainingStudio.wizard.name')}
                info={t('trainingStudio.wizard.nameInfo')}
              />
              <input
                type="text"
                value={effectiveName}
                onChange={(e) => {
                  setNameTouched(true);
                  setName(e.target.value);
                }}
                placeholder={t('trainingStudio.wizard.namePlaceholder')}
                maxLength={100}
                className={field}
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <ParamLabel
                label={t('trainingStudio.wizard.trigger')}
                info={t('trainingStudio.wizard.triggerInfo')}
              />
              <input
                type="text"
                value={effectiveTag}
                onChange={(e) => {
                  setTriggerTouched(true);
                  setCustomTag(e.target.value);
                }}
                placeholder={t('trainingStudio.wizard.namePlaceholder')}
                className={field}
              />
            </div>
          </div>

          {/* Lyric language — declared, never guessed by the local AI */}
          <div className="flex flex-col gap-1.5">
            <ParamLabel
              label={t('trainingStudio.wizard.language')}
              info={t('trainingStudio.wizard.languageInfo')}
            />
            <StyledSelect
              accent="amber"
              className="max-w-56"
              value={language}
              onChange={setLanguage}
              options={[
                {
                  value: 'auto',
                  label: t('trainingStudio.wizard.languageAuto', 'Auto / mixed (per file)'),
                },
                ...VOCAL_LANGUAGES,
              ]}
              searchPlaceholder="Filter languages…"
            />
          </div>

          {createError && (
            <div className="px-3 py-2 rounded-lg border border-red-500/25 bg-red-500/10 text-xs text-red-500 dark:text-red-400">
              {createError}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-zinc-200 dark:border-white/5 bg-zinc-50 dark:bg-black/20">
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-zinc-200 dark:bg-zinc-700 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-300 dark:hover:bg-zinc-600 transition-colors"
          >
            {t('trainingStudio.wizard.cancel')}
          </button>
          <button
            onClick={handleCreate}
            disabled={!canCreate}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg text-xs font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            {creating && <Loader2 size={13} className="animate-spin" />}
            {t('trainingStudio.wizard.create')}
          </button>
        </div>
      </Modal>

      <FolderPicker
        open={pickerOpen}
        onClose={() => setPickerOpen(false)}
        onSelect={(p) => {
          setSourceDir(p);
          setPickerOpen(false);
        }}
      />
    </>
  );
};
