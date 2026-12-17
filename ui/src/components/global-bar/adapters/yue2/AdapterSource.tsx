// AdapterSource.tsx — where YuE2 adapters come from: the extra folder to scan
// and the ComfyUI import.
//
// Both are optional. Adapters trained here appear on their own; the folder is
// for files copied from another machine, and the import is for the upstream
// single-file format that holds both halves at once.
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FileInput, FolderOpen, Search } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { FileBrowserModal } from '@/components/shared/overlays/FileBrowserModal';
import { inputClasses } from './model';

export interface AdapterSourceProps {
  folder: string;
  onFolder: (folder: string) => void;
  onScan: (folder: string) => void;
  onImport: (file: string) => void;
  disabled: boolean;
}

export const AdapterSource: React.FC<AdapterSourceProps> = ({
  folder,
  onFolder,
  onScan,
  onImport,
  disabled,
}) => {
  const { t } = useTranslation();
  const [browsing, setBrowsing] = useState(false);
  const [importing, setImporting] = useState(false);

  return (
    <>
      <div>
        <ParamLabel
          label={t('globalBar.yue2AdapterFolder', 'Adapter folder')}
          info={t(
            'globalBar.yue2AdapterFolderHint',
            'Adapters trained here appear on their own. For ones trained on another machine, point this at the folder you copied them into. Every AR and NAR adapter file inside it, including in subfolders, is added to the lists below.',
          )}
          rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
        />
        <div className="flex gap-1.5">
          <input
            className={inputClasses}
            value={folder}
            disabled={disabled}
            onChange={(e) => onFolder(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') onScan(folder);
            }}
            placeholder={
              t(
                'globalBar.yue2AdapterFolderPlaceholder',
                'Optional: folder with copied adapters',
              ) as string
            }
          />
          <button
            type="button"
            disabled={disabled}
            onClick={() => onScan(folder)}
            aria-label={t('adapter.scanFolder') as string} data-tooltip={t('adapter.scanFolder') as string}
            className="px-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 disabled:opacity-40"
          >
            <Search size={14} />
          </button>
          <button
            type="button"
            disabled={disabled}
            onClick={() => setBrowsing(true)}
            aria-label={t('adapter.browseFolder') as string} data-tooltip={t('adapter.browseFolder') as string}
            className="px-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 disabled:opacity-40"
          >
            <FolderOpen size={14} />
          </button>
        </div>
      </div>
      <FileBrowserModal
        open={browsing}
        onClose={() => setBrowsing(false)}
        onSelect={(p) => {
          setBrowsing(false);
          onScan(p);
        }}
        mode="folder"
        startPath={folder || undefined}
        title={t('adapter.selectAdapterFolder') as string}
      />

      <div>
        <ParamLabel
          label={t('globalBar.yue2AdapterImport', 'Import ComfyUI adapter')}
          info={t(
            'globalBar.yue2AdapterImportHint',
            'For YuE2 LoRA or LoKr adapters made in ComfyUI or ai-toolkit. Those come as a single .safetensors file that holds both halves (NAR and AR) at once, which this app cannot load directly. Importing splits it into an AR and a NAR adapter, lists them under "Imported" below and selects both. The original file is left untouched. Adapters trained in this app never need importing.',
          )}
          rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
        />
        <button
          type="button"
          disabled={disabled}
          onClick={() => setImporting(true)}
          data-tooltip={
            t(
              'globalBar.yue2AdapterImportButtonHint',
              'Pick a ComfyUI / ai-toolkit YuE2 adapter (.safetensors) to convert',
            ) as string
          }
          className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 text-sm text-zinc-600 dark:text-zinc-300 hover:text-zinc-800 dark:hover:text-white disabled:opacity-40"
        >
          <FileInput size={14} />
          {t('globalBar.yue2AdapterImportButton', 'Import adapter…')}
        </button>
      </div>
      <FileBrowserModal
        open={importing}
        onClose={() => setImporting(false)}
        onSelect={(p) => {
          setImporting(false);
          onImport(p);
        }}
        mode="file"
        filter="adapters"
        title={t('globalBar.yue2AdapterImportPick', 'Select a ComfyUI YuE2 adapter') as string}
      />
    </>
  );
};
