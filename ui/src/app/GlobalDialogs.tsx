// GlobalDialogs.tsx — the app-wide modal stack.
//
// Split out of `App.tsx`, the pattern `ServerOverlays.tsx` already uses: the
// shell keeps the frame and passes the state these dialogs are driven by, so the
// render tree reads as layout. The three window-event modals (A/B compare,
// cover art, import) take no props: each owns its own listener and its one
// instance, and renders nothing until it is asked to.

import React from 'react';
import { useTranslation } from 'react-i18next';
import type { Song } from '@/types';
import type { PlaylistItem } from '@/stores/playlistStore';
import { HotkeyHelpModal } from '@/components/shared/overlays/HotkeyHelpModal';
import { CommandPalette } from '@/components/shared/overlays/CommandPalette';
import { ConfirmDialog } from '@/components/shared/overlays/ConfirmDialog';
import { ABCompareModal } from '@/components/shared/overlays/ABCompareModal';
import { Toggle } from '@/components/shared/controls/Toggle';
import { CoverArtPromptModal } from '@/components/library/CoverArtPromptModal';
import { ImportTracksModal } from '@/components/library/ImportTracksModal';
import { MetadataEditorModal } from '@/components/details/MetadataEditorModal';

/** The shell's one confirmation, shared by quit, restart and mobile delete. */
export type ConfirmRequest = {
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
};

export type GlobalDialogsProps = {
  /** Session token; the metadata editor writes, so it needs one. */
  token: string | null;
  songs: Song[];
  showHotkeyHelp: boolean;
  onCloseHotkeyHelp: () => void;
  showPalette: boolean;
  onClosePalette: () => void;
  onNavigate: (view: string) => void;
  onPlaySong: (song: Song) => void;
  onSelectSong: (song: Song) => void;
  /** The shell's shared confirmation, or null when it is closed. */
  confirm: ConfirmRequest | null;
  onDismissConfirm: () => void;
  /** Mobile playlist delete: the song waiting for its confirmation. */
  pendingDeleteItem: PlaylistItem | null;
  onDeleteConfirm: () => void;
  onDeleteCancel: () => void;
  deleteConfirmDismissed: boolean;
  onDeleteDismissedChange: (v: boolean) => void;
  metadataEditSong: Song | null;
  onCloseMetadata: () => void;
  onSongSaved: (song: Song) => void;
};

export const GlobalDialogs: React.FC<GlobalDialogsProps> = ({
  token,
  songs,
  showHotkeyHelp,
  onCloseHotkeyHelp,
  showPalette,
  onClosePalette,
  onNavigate,
  onPlaySong,
  onSelectSong,
  confirm,
  onDismissConfirm,
  pendingDeleteItem,
  onDeleteConfirm,
  onDeleteCancel,
  deleteConfirmDismissed,
  onDeleteDismissedChange,
  metadataEditSong,
  onCloseMetadata,
  onSongSaved,
}) => {
  const { t } = useTranslation();

  return (
    <>
      {showHotkeyHelp && <HotkeyHelpModal onClose={onCloseHotkeyHelp} />}
      {showPalette && (
        <CommandPalette
          onClose={onClosePalette}
          onNavigate={onNavigate}
          songs={songs}
          onPickSong={(id) => {
            const song = songs.find((s) => s.id === id);
            if (song) {
              onNavigate('library');
              onPlaySong(song);
              onSelectSong(song);
            } else {
              onNavigate('library');
            }
          }}
        />
      )}
      <ConfirmDialog
        isOpen={confirm !== null}
        title={confirm?.title ?? ''}
        message={confirm?.message ?? ''}
        confirmLabel={confirm?.confirmLabel}
        danger={confirm?.danger}
        onConfirm={() => confirm?.onConfirm()}
        onCancel={onDismissConfirm}
      />

      {/* Mobile playlist delete — the same dialog as every other confirmation,
          plus the phone-only "Don't ask again" preference. */}
      <ConfirmDialog
        isOpen={pendingDeleteItem !== null}
        title={t('app.confirm.deleteSongTitle', 'Delete song?')}
        message={t(
          'app.confirm.deleteSongMessage',
          'Delete "{{title}}"{{by}}? This cannot be undone.',
          {
            title: pendingDeleteItem?.title ?? '',
            by: pendingDeleteItem?.artistName
              ? t('app.confirm.deleteSongBy', ' by {{artist}}', {
                  artist: pendingDeleteItem.artistName,
                })
              : '',
          },
        )}
        confirmLabel={t('app.confirm.deleteSongConfirm', 'Delete')}
        danger
        onConfirm={onDeleteConfirm}
        onCancel={onDeleteCancel}
      >
        <Toggle
          size="sm"
          checked={deleteConfirmDismissed}
          onChange={onDeleteDismissedChange}
          label={t('app.confirm.dontAsk', "Don't ask again")}
          info={t(
            'app.confirm.dontAskInfo',
            "From now on a left swipe on the phone playlist deletes the song without asking, in this browser only. Clearing the site's data in the browser brings the prompt back.",
          )}
        />
      </ConfirmDialog>

      <ABCompareModal />

      {/* Per-track cover art prompt modal (#67) — single instance, driven by window events */}
      <CoverArtPromptModal />

      {/* "Upload into Library" — single instance, opened from the Library header */}
      <ImportTracksModal />

      {metadataEditSong && token && (
        <MetadataEditorModal
          song={metadataEditSong}
          onClose={onCloseMetadata}
          onSaved={onSongSaved}
        />
      )}
    </>
  );
};
