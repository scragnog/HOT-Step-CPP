// FileBrowserModal.tsx — Reusable file/folder browser modal
//
// Navigates the server filesystem via /api/adapters/browse.
// Supports both file-selection and folder-selection modes.
// Remembers last-visited directory per filter type in localStorage.

import React, { useState, useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Folder, FileText, ChevronUp, X, Loader2 } from 'lucide-react';
import { Modal } from './Modal';
import { browseOptions } from '@/queries/shell-queue/settings';
import type { BrowseEntry } from '@/types';
import { formatBytes } from '@/utils/format/format';
import { readString, writeString } from '@/utils/storage/storageJson';

interface FileBrowserModalProps {
  /** Controls visibility */
  open: boolean;
  /** Called when modal is dismissed without selection */
  onClose: () => void;
  /** Called with the selected path (file or folder) */
  onSelect: (path: string) => void;
  /** 'file' = only filtered files selectable, 'folder' = only directories */
  mode: 'file' | 'folder';
  /** Optional starting directory (overrides remembered dir) */
  startPath?: string;
  /** File filter: 'adapters' shows .safetensors, 'audio' shows audio files */
  filter?: string;
  /** Custom title for the modal header */
  title?: string;
}

/** localStorage key per filter type */
const STORAGE_KEY_PREFIX = 'hs-fileBrowser-lastDir';

function getLastDir(filter?: string): string {
  const key = filter ? `${STORAGE_KEY_PREFIX}-${filter}` : STORAGE_KEY_PREFIX;
  return readString(key);
}

function saveLastDir(dir: string, filter?: string): void {
  const key = filter ? `${STORAGE_KEY_PREFIX}-${filter}` : STORAGE_KEY_PREFIX;
  writeString(key, dir);
}

export const FileBrowserModal: React.FC<FileBrowserModalProps> = ({
  open,
  onClose,
  onSelect,
  mode,
  startPath,
  filter,
  title,
}) => {
  // The directory being browsed; changing it drives the query. Query handles
  // cancellation of stale navigations and loading/error state automatically.
  // null until the open effect picks the start dir; '' then means the server's
  // default folder.
  const [currentDir, setCurrentDir] = useState<string | null>(null);
  const [pathInput, setPathInput] = useState('');

  const browseQuery = useQuery({
    ...browseOptions(currentDir ?? '', filter),
    enabled: open && currentDir !== null,
  });

  // Sync the displayed path when a listing lands (the server returns its
  // canonical form). Render-time, keyed on that path, so the box never shows
  // the raw request after the answer is already here.
  const listingDir = browseQuery.data?.current ?? null;
  const [syncedDir, setSyncedDir] = useState<string | null>(null);
  if (listingDir !== null && listingDir !== syncedDir) {
    setSyncedDir(listingDir);
    setPathInput(listingDir);
  }
  // Persisting is a write, not a render decision, so it stays in an effect.
  useEffect(() => {
    if (listingDir !== null) saveLastDir(listingDir, filter);
  }, [listingDir, filter]);

  // Seed the browse directory whenever the modal opens for a given
  // (start path, filter) pair. Render-time, keyed on that pair; closing resets
  // the marker so reopening re-seeds.
  const openKey = open ? `${startPath ?? ''}|${filter ?? ''}` : null;
  const [openedFor, setOpenedFor] = useState<string | null>(null);
  if (openKey !== openedFor) {
    setOpenedFor(openKey);
    if (openKey !== null) {
      const dir = startPath || getLastDir(filter) || '';
      setCurrentDir(dir);
      setPathInput(dir);
    }
  }

  if (!open) return null;

  const entries = browseQuery.data?.entries ?? [];
  const loading = browseQuery.isPending;
  const error = browseQuery.error?.message ?? null;
  const displayDir = browseQuery.data?.current ?? currentDir ?? '';

  const navigateTo = (dir: string) => {
    setCurrentDir(dir);
    setPathInput(dir);
  };

  const handleEntryClick = (entry: BrowseEntry) => {
    if (entry.type === 'dir') {
      navigateTo(entry.path);
    } else if (mode === 'file') {
      onSelect(entry.path);
    }
  };

  const handleSelectFolder = () => {
    if (mode === 'folder' && displayDir) {
      onSelect(displayDir);
    }
  };

  const handlePathSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (pathInput.trim()) {
      navigateTo(pathInput.trim());
    }
  };

  return (
    <Modal
      onClose={onClose}
      labelledBy="file-browser-title"
      panelClassName="flex flex-col overflow-hidden w-[540px] max-w-full max-h-[70vh]"
    >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-white/5">
          <h3 id="file-browser-title" className="text-sm font-semibold text-zinc-900 dark:text-white">
            {title || (mode === 'file' ? 'Select File' : 'Select Folder')}
          </h3>
          <button
            onClick={onClose}
            className="text-zinc-600 dark:text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
            aria-label="Close"
          >
            <X size={16} />
          </button>
        </div>

        {/* Path bar */}
        <form onSubmit={handlePathSubmit} className="px-4 py-2 border-b border-zinc-200 dark:border-white/5">
          <div className="flex gap-2">
            <input
              type="text"
              value={pathInput}
              onChange={(e) => setPathInput(e.target.value)}
              placeholder="Enter path..."
              className="flex-1 bg-zinc-50 dark:bg-black/20 border border-zinc-300 dark:border-white/10 rounded-lg px-3 py-1.5 text-xs text-zinc-900 dark:text-white placeholder-zinc-500 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500 font-mono"
            />
            <button
              type="submit"
              className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200 dark:hover:bg-zinc-700 transition-colors"
            >
              Go
            </button>
          </div>
        </form>

        {/* Error */}
        {error && <div className="px-4 py-2 text-xs text-red-400 bg-red-900/20">{error}</div>}

        {/* File list */}
        <div className="flex-1 overflow-y-auto min-h-[200px] max-h-[400px]">
          {loading ? (
            <div className="flex h-full min-h-[200px] items-center justify-center text-zinc-600 dark:text-zinc-400">
              <Loader2 size={20} className="animate-spin mr-2" />
              <span className="text-xs">Loading...</span>
            </div>
          ) : (
            <div>
              {entries.map((entry) => (
                <button
                  key={entry.path}
                  onClick={() => handleEntryClick(entry)}
                  className="w-full flex items-center gap-3 px-4 py-2 text-left hover:bg-white/5 transition-colors group border-b border-white/[0.02]"
                >
                  {entry.type === 'dir' ? (
                    entry.name === '..' ? (
                      <ChevronUp
                        size={16}
                        className="text-zinc-600 dark:text-zinc-400 flex-shrink-0"
                      />
                    ) : (
                      <Folder size={16} className="text-amber-500 flex-shrink-0" />
                    )
                  ) : (
                    <FileText size={16} className="text-pink-500 flex-shrink-0" />
                  )}
                  <span
                    className={`text-xs truncate flex-1 ${
                      entry.type === 'dir'
                        ? 'text-zinc-700 dark:text-zinc-300 font-medium'
                        : 'text-zinc-600 dark:text-zinc-400'
                    }`}
                  >
                    {entry.name}
                  </span>
                  {entry.type === 'file' && entry.size != null && (
                    <span className="text-zinc-500 flex-shrink-0 text-[10px]">
                      {formatBytes(entry.size, { zero: '' })}
                    </span>
                  )}
                  {entry.type === 'file' && mode === 'file' && (
                    <span className="font-semibold text-pink-500 opacity-0 group-hover:opacity-100 transition-opacity flex-shrink-0 text-[10px]">
                      Select
                    </span>
                  )}
                </button>
              ))}
              {entries.length === 0 && !loading && (
                <div className="flex h-full min-h-[160px] items-center justify-center py-8 text-center text-xs text-zinc-600 dark:text-zinc-400">
                  {filter === 'adapters'
                    ? 'No .safetensors files found'
                    : 'No matching files found'}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between px-4 py-3 border-t border-zinc-200 dark:border-white/5 bg-zinc-100 dark:bg-black/20">
          <span
            className="text-zinc-500 truncate font-mono text-[10px] max-w-[60%]"
            data-tooltip={displayDir}
          >
            {displayDir}
          </span>
          <div className="flex gap-2">
            {mode === 'folder' && (
              <button
                onClick={handleSelectFolder}
                className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-pink-600 text-white hover:bg-pink-700 transition-colors"
              >
                Select This Folder
              </button>
            )}
            <button
              onClick={onClose}
              className="px-4 py-1.5 rounded-lg text-xs font-semibold bg-zinc-200 dark:bg-zinc-700 text-zinc-700 dark:text-zinc-300 hover:bg-zinc-600 transition-colors"
            >
              Cancel
            </button>
          </div>
        </div>
    </Modal>
  );
};
