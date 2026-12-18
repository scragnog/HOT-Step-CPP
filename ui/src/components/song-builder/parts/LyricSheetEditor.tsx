// LyricSheetEditor.tsx — correct the section sheet that later sections build on.
//
// The DiT can drop or alter lines, so this editor fixes what is fed forward
// without touching the audio. The draft and the save are the studio's.
//

import React from 'react';
import { Modal } from '@/components/shared/overlays/Modal';

export interface LyricSheetEditorProps {
  label: string;
  lyrics: string;
  onChangeLabel: (value: string) => void;
  onChangeLyrics: (value: string) => void;
  onClose: () => void;
  onSave: () => void;
}

const INPUT =
  'w-full px-3 py-2 rounded-lg bg-white/70 dark:bg-black/20 border border-zinc-300/70 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-100 placeholder-zinc-500 dark:placeholder-zinc-600 focus:outline-none focus:border-pink-500';

export const LyricSheetEditor: React.FC<LyricSheetEditorProps> = ({
  label,
  lyrics,
  onChangeLabel,
  onChangeLyrics,
  onClose,
  onSave,
}) => (
  <Modal
    onClose={onClose}
    labelledBy="lyric-sheet-editor-title"
    panelClassName="w-full max-w-lg rounded-2xl p-4"
  >
    <h3
      id="lyric-sheet-editor-title"
      className="text-sm font-semibold text-zinc-900 dark:text-white mb-1"
    >
      Edit section lyrics
    </h3>
    <p className="text-[11px] text-zinc-500 mb-3">
      This is what gets fed forward when generating later sections. If the model dropped or changed
      lines, correct it here to match what was actually sung — so later sections build on the real
      lyrics.
    </p>
    <input
      value={label}
      onChange={(e) => onChangeLabel(e.target.value)}
      placeholder="Label"
      className={`${INPUT} mb-2`}
    />
    <textarea
      value={lyrics}
      onChange={(e) => onChangeLyrics(e.target.value)}
      rows={8}
      placeholder="Lyrics for this section"
      className={`${INPUT} resize-y`}
    />
    <div className="flex justify-end gap-2 mt-3">
      <button
        onClick={onClose}
        className="px-3 py-1.5 rounded-lg bg-zinc-100 dark:bg-white/5 hover:bg-zinc-200 dark:hover:bg-white/10 text-xs text-zinc-700 dark:text-zinc-300"
      >
        Cancel
      </button>
      <button
        onClick={onSave}
        className="px-3 py-1.5 rounded-lg bg-pink-500 hover:bg-pink-400 text-xs text-white font-medium"
      >
        Save
      </button>
    </div>
  </Modal>
);
