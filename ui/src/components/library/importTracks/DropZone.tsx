// DropZone.tsx — the dashed "drop audio files here" area and its hidden input.
//
// Split out of `ImportTracksModal.tsx`. The drag highlight is local to the zone
// (nothing outside it cares whether a file is hovering), so it owns that state;
// the modal only hears about the files once they land.

import React, { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FileAudio } from 'lucide-react';

import { ACCEPTED_EXTENSIONS } from './files';

export type DropZoneProps = {
  /** A job is running: the zone stops accepting picks. */
  busy: boolean;
  onFiles: (files: FileList | null) => void;
};

export const DropZone: React.FC<DropZoneProps> = ({ busy, onFiles }) => {
  const { t } = useTranslation();
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!busy) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!busy) onFiles(e.dataTransfer?.files || null);
      }}
      onClick={() => {
        if (!busy) inputRef.current?.click();
      }}
      className={`
        rounded-xl border border-dashed px-4 py-6 text-center cursor-pointer transition-colors
        ${
          dragging
            ? 'border-pink-400 bg-pink-500/10'
            : 'border-zinc-300 dark:border-white/15 hover:border-pink-400/60 hover:bg-black/5 dark:hover:bg-white/5'
        }
        ${busy ? 'opacity-50 pointer-events-none' : ''}
      `}
    >
      <FileAudio size={22} className="mx-auto mb-2 text-zinc-400" />
      <div className="text-sm text-zinc-700 dark:text-zinc-300">
        {t('library.importDrop', 'Drop audio files here, or click to choose')}
      </div>
      <div className="text-[11px] text-zinc-500 mt-1">{ACCEPTED_EXTENSIONS.join('  ')}</div>
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={ACCEPTED_EXTENSIONS.join(',')}
        className="hidden"
        onChange={(e) => {
          onFiles(e.target.files);
          e.target.value = '';
        }}
      />
    </div>
  );
};
