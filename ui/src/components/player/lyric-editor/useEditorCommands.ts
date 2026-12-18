import { useState, type Dispatch, type SetStateAction } from 'react';
import type { TFunction } from 'i18next';
import { toastError, toastSuccess } from '@/utils/toast';
import { downloadLyricsLrcForAudio } from '@/utils/audio/downloadTrack';
import { convertLyricsSectionToMelody } from '@/services/api';
import { errorMessage } from '@/utils/format/errorMessage';
import { cloneLines, type EditLine, type SelectionSpan } from './timingModel';

/** How long an undo holds autosave off, so the state it landed in is visible. */
const UNDO_HOLD_MS = 2500;

interface Args {
  audioUrl: string;
  title?: string;
  dirty: boolean;
  stale: boolean;
  saving: boolean;
  savedLines: EditLine[];
  onClose: () => void;
  save: () => Promise<unknown>;
  reload: () => Promise<{ lines: EditLine[] }>;
  record: () => void;
  setLines: Dispatch<SetStateAction<EditLine[]>>;
  replace: (lines: EditLine[]) => void;
  undo: () => void;
  redo: () => void;
  delayAutosave: (ms: number) => void;
  setSelection: (value: SelectionSpan | null) => void;
  setWaveSpan: (value: { start: number; end: number } | null) => void;
  waveBand: { start: number; end: number } | null;
  melodyBusy: boolean;
  setMelodyBusy: (value: boolean) => void;
  t: TFunction;
}

export function useEditorCommands({
  audioUrl,
  title,
  dirty,
  stale,
  savedLines,
  onClose,
  save,
  reload,
  record,
  setLines,
  replace,
  undo,
  redo,
  delayAutosave,
  setSelection,
  setWaveSpan,
  waveBand,
  melodyBusy,
  setMelodyBusy,
  t,
}: Args) {
  const [confirmDiscard, setConfirmDiscard] = useState(false);

  const revert = () => {
    record();
    setLines(cloneLines(savedLines));
    setSelection(null);
    setWaveSpan(null);
  };

  /**
   * Undo still saves itself, a moment later: an undo that reverses an applied
   * diff should be visible, and redoable, before the file changes to match it.
   */
  const undoEdit = () => {
    undo();
    delayAutosave(UNDO_HOLD_MS);
  };
  const redoEdit = () => {
    redo();
    delayAutosave(UNDO_HOLD_MS);
  };

  const reloadFromDisk = async () => {
    const fresh = await reload();
    replace(fresh.lines);
    setSelection(null);
    setWaveSpan(null);
  };

  const requestClose = () => {
    // Clean or already refused on disk: closing loses nothing, so it just closes.
    if (!dirty || stale) {
      onClose();
      return;
    }
    setConfirmDiscard(true);
  };

  /** Download the .lrc for what is on screen; pending edits are written first. */
  const exportLyrics = async () => {
    if (stale) {
      toastError(
        t('lyrics.editor.exportStale', 'The timings changed on disk. Reload before exporting.'),
      );
      return;
    }
    if (dirty) await save();
    await downloadLyricsLrcForAudio(audioUrl);
  };

  /**
   * Turn the selected stretch of waveform into a song of its own.
   *
   * This is not an edit: the source stays untouched. The server cuts the range
   * into a new library render named after this track and the moment, transcribes
   * its YuE2 ABC lead sheet, and stores both, so the section can be arranged or
   * covered on its own.
   */
  const convertSectionToMelody = async () => {
    if (!waveBand || melodyBusy) return;
    setMelodyBusy(true);
    try {
      const result = await convertLyricsSectionToMelody(
        audioUrl,
        waveBand.start,
        waveBand.end,
        title,
      );
      toastSuccess(
        t('lyrics.editor.melodySaved', 'Saved “{{title}}” to the library with its YuE2 ABC score', {
          title: result.song.title,
        }),
      );
    } catch (err) {
      toastError(
        t('lyrics.editor.melodyFailed', 'Could not convert this section: {{error}}', {
          error: errorMessage(err),
        }),
      );
    } finally {
      setMelodyBusy(false);
    }
  };

  return {
    confirmDiscard,
    setConfirmDiscard,
    revert,
    undoEdit,
    redoEdit,
    reloadFromDisk,
    requestClose,
    exportLyrics,
    convertSectionToMelody,
  };
}
