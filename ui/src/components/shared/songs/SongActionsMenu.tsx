// SongActionsMenu.tsx — the one 3-dot menu for a generated track.
//
// Every surface that lists songs (Library, Recent Songs, the Lyric Studio
// queue, the playlist, Song Details, Cover Studio) mounts this same component,
// so an action added here appears everywhere at once. Before it existed the
// menu was copy-pasted twice inside SongList alone, and most surfaces had no
// menu at all.
//
// Two kinds of action live here:
//   - self-contained ones the component implements itself (Export Params,
//     Retranscribe, Cover Art, A/B pinning, Post-Processing, Rename) — always present,
//     because they need nothing from the host
//   - host-supplied ones passed as callbacks (Edit, Download, Send to Cover,
//     Edit Metadata, Add to Playlist, Delete) — each hidden when its callback
//     is absent, since "Add to Playlist" makes no sense inside the playlist
//
// The dropdown portals to document.body to escape overflow clipping, and tags
// itself data-portal-layer so a click inside it does not read as a click
// outside to BarSection's dismiss handler (#129/#126).

import React, { useEffect, useRef, useState } from 'react';
import {
  MoreHorizontal,
  RotateCcw,
  Download,
  Disc3,
  Tags,
  Trash2,
  ListPlus,
  Loader2, AlertCircle,
  FileMusic,
  Pencil,
  Clipboard,
  FolderOpen,
} from 'lucide-react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { emit } from '@/utils/appEvents';
import { getSongFilePath, revealSongFile } from '@/services/shellTransport';
import { useTranslation } from 'react-i18next';
import type { Song } from '@/types';
import { cue, songToTrack } from '@/stores/playbackStore';
import { coerceDuration } from '@/stores/playbackConverters';
import { seedLinesFromLrc } from '@/components/player/lyric-editor/lrcSeed';
import type { EditLine } from '@/components/player/lyric-editor/timingModel';
import { useABCompareSelector } from '@/stores/abCompareStore';
import { usePostProcessRun } from '@/stores/postProcessStore';
import { lrcOptions, lyricsJsonOptions } from '@/queries/shell-queue/lyrics';
import { useRetranscribe } from '@/stores/retranscribeStore';
import { useBackendStore } from '@/stores/backendStore';

import { WordPlacementEditor } from './songActions/WordPlacementEditor';
import { PortalMenu, Item, Divider, MenuRow } from './songActions/menuChrome';
import { renameSong } from './songActions/ownedActions';
import { SelfContainedItems } from './songActions/SelfContainedItems';
import { PostProcessMenuItems } from './songActions/PostProcessMenuItems';
import { useIsMobile } from '@/hooks/useMediaQuery';
import { useLatest } from '@/hooks/useLatest';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { MeasureMetadataDialog } from '@/components/library/MeasureMetadataDialog';
import { openCoverArtPrompt } from '@/components/library/coverArtPrompt';
import { toastError, toastInfo, toastSuccess } from '@/utils/toast';
import { delay } from '@/utils/async/delay';

// The menu chrome (portalled panel, rows, dividers) and the actions the menu
// implements itself live in ./songActions/, so another 3-dot menu can reuse
// them instead of copying the markup and the rename/download wiring.

// ── Shape adapters ───────────────────────────────────────────────────────────
/** Words in a `.lyrics.json`, for deciding whether there is anything to place. */
function countSidecarWords(data: { lines?: Array<{ words?: unknown[] }> } | null): number {
  return data?.lines?.reduce((n, line) => n + (line.words?.length ?? 0), 0) ?? 0;
}

// ── Component ────────────────────────────────────────────────────────────────

export interface SongActionsMenuProps {
  song: Song;

  // Host-supplied actions. Each item is omitted when its handler is absent.
  onReuse?: () => void;
  onDownload?: () => void;
  onSendToCover?: () => void;
  onEditMetadata?: () => void;
  onAddToPlaylist?: () => void;
  onDelete?: () => void;

  /** Extra items appended before the destructive section — for surface-specific
   *  actions like the playlist's "Remove from playlist". */
  extraItems?: React.ReactNode;

  /** Hide the self-contained block (Export Params, Retranscribe, Cover Art,
   *  A/B) on surfaces where it is noise — a compact queue row, say. */
  compact?: boolean;

  /** Size of the trigger glyph. */
  size?: number;
  className?: string;
  /** Rendered instead of the default 3-dot button. */
  trigger?: React.ReactNode;
}

export const SongActionsMenu: React.FC<SongActionsMenuProps> = ({
  song,
  onReuse,
  onDownload,
  onSendToCover,
  onEditMetadata,
  onAddToPlaylist,
  onDelete,
  extraItems,
  compact = false,
  size = 16,
  className = '',
  trigger,
}) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [measureSongId, setMeasureSongId] = useState<string | null>(null);
  /** The word-placement editor is a modal of its own, opened from this menu.
   *  The row's song and the lines it opened with are held from the click until
   *  the modal closes, so a list that renders a different track into this
   *  position cannot rebind an open editor to another file mid-edit. */
  const [editing, setEditing] = useState<{ song: Song; seed: EditLine[] | null } | null>(null);
  /** A retranscription started from this item, whose result opens the editor. */
  const [waitingForTimings, setWaitingForTimings] = useState(false);
  const queryClient = useQueryClient();
  const isMobile = useIsMobile();
  const btnRef = useRef<HTMLButtonElement>(null);
  const abTrackAId = useABCompareSelector((s) => s.trackA?.id);
  const abTrackBId = useABCompareSelector((s) => s.trackB?.id);
  const run = usePostProcessRun(song.id);
  // Whisper runs for a while; the store keeps the spinner alive after this menu
  // closes, and the outcome arrives as a toast (retranscribeStore).
  const {
    data: { transcribing },
    start: startTranscribe,
  } = useRetranscribe(song);

  const ppBusy =
    !!run && (run.status === 'starting' || run.status === 'pending' || run.status === 'running');
  const ppFailed = run?.status === 'failed';
  const ppDone = run?.status === 'succeeded';

  // Rename edits in place inside the open menu, so no modal is needed.
  const [renaming, setRenaming] = useState(false);
  const [draft, setDraft] = useState('');
  // Enter closes the menu, and the input can then also blur: commit once.
  // Named apart from the word-placement `editing` state below.
  const renameCommitted = useRef(false);
  const close = () => {
    setOpen(false);
    setRenaming(false);
  };
  const commitRename = () => {
    if (!renameCommitted.current) return;
    renameCommitted.current = false;
    const title = draft.trim();
    close();
    if (title && title !== song.title) void renameSong(song, title);
  };
  const act = (fn: () => void) => {
    fn();
    close();
  };

  // Only the keys this menu probes: the backend the song was rendered with and
  // the lead sheet a YuE2 render stores beside it.
  const gp = song.generationParams as
    { backend?: string; yue2Abc?: string; yue2Request?: { abc?: string } } | undefined;
  const yue2Active = useBackendStore((s) => s.activeBackendId === YUE2_BACKEND_ID);
  const hasStoredScore =
    yue2Active &&
    (song.backend ?? gp?.backend) === YUE2_BACKEND_ID &&
    !!(gp?.yue2Abc ?? gp?.yue2Request?.abc);

  const hasMastered = !!(song.masteredAudioUrl || song.mastered_audio_url);
  // Only YuE2 renders have a lead sheet; probe for it once the menu opens.
  const audioUrl = song.audioUrl || song.audio_url || '';
  // The file actions talk to the local shell, so they are offered only where
  // one is listening (a loopback host).
  const canShowFileActions =
    !!(audioUrl || hasMastered) &&
    ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);
  const revealLabel = navigator.platform.startsWith('Win')
    ? t('songActions.showInExplorer', 'Show in Explorer')
    : navigator.platform.startsWith('Mac')
      ? t('songActions.revealInFinder', 'Reveal in Finder')
      : t('songActions.showInFileManager', 'Show in File Manager');

  const handleRevealFile = async () => {
    try {
      await revealSongFile(song.id);
    } catch {
      toastError(t('songActions.revealFileFailed', 'Could not show the track file.'));
    }
  };

  const handleCopyFilePath = async () => {
    try {
      const file = getSongFilePath(song.id);
      if (typeof ClipboardItem !== 'undefined' && navigator.clipboard.write) {
        // Start the write during the click so browsers that require user activation accept it.
        const text = file.then(({ path }) => new Blob([path], { type: 'text/plain' }));
        await Promise.all([
          navigator.clipboard.write([new ClipboardItem({ 'text/plain': text })]),
          text,
        ]);
      } else {
        await navigator.clipboard.writeText((await file).path);
      }
      toastSuccess(t('songActions.filePathCopied', 'File path copied.'));
    } catch {
      toastError(t('songActions.copyFilePathFailed', 'Could not copy the track file path.'));
    }
  };
  // Only offer the .lrc export when the track actually has synced lyrics —
  // either the engine's LRC or the word-level JSON a retranscription writes.
  const { data: lrc } = useQuery({ ...lrcOptions(audioUrl), enabled: open && !!audioUrl });
  const { data: lyricsJson } = useQuery({
    ...lyricsJsonOptions(audioUrl),
    enabled: open && !!audioUrl,
  });
  const hasSyncedLyrics = !!lrc || !!lyricsJson;

  /** Cue the track and open the editor, seeded when there is no sidecar. */
  const openEditor = (seed: EditLine[] | null) => {
    // The editor's transport and waveform are the player's own, so the track
    // has to be in the element — loaded, not played. Cueing is what lets the
    // item work on a row nobody has listened to yet, and on the restored track
    // that a reload put in the bar without ever handing its file to the engine.
    cue(songToTrack(song));
    setEditing({ song, seed });
  };

  const handleEditWordPlacement = async () => {
    close();
    if (!audioUrl) {
      toastError(
        t('songActions.editWordsNoAudio', 'This track has no audio file to place words against.'),
      );
      return;
    }
    // Read the sidecar rather than trusting whatever the menu happened to have
    // fetched: it is the difference between opening an empty editor and saying
    // why there is nothing to edit.
    const data = await queryClient.ensureQueryData(lyricsJsonOptions(audioUrl)).catch(() => null);
    if (countSidecarWords(data) > 0) {
      openEditor(null);
      return;
    }

    // No word timings, but maybe line timings: the `.lrc` gives every line a
    // start, and that is enough to open with each line's words spread across it.
    const lrc = await queryClient.ensureQueryData(lrcOptions(audioUrl)).catch(() => null);
    const seed = seedLinesFromLrc(lrc ?? '', coerceDuration(song.duration) || 0);
    if (seed.length > 0) {
      openEditor(seed);
      return;
    }

    // Nothing on this track is timed at all. The lyrics exist, so what is
    // missing is *when*, and that is what a retranscription supplies: Whisper
    // hears the audio and the reconciliation keeps this track's lyrics as the
    // text, taking only the times from what it heard. So run it and open the
    // editor when it lands — stacking every line at 0:00 would be a worse lie
    // than waiting a minute, and sending the person to press another menu item
    // was a step for nobody.
    if (transcribing) {
      toastInfo(
        t(
          'songActions.editWordsAligning',
          'Whisper is already fitting this track’s lyrics to the audio. The editor opens as soon as the timings are written.',
        ),
        { autoClose: 6000 },
      );
      return;
    }
    setWaitingForTimings(true);
    void startTranscribe();
  };

  /**
   * Open the editor once the transcription this item started lands.
   *
   * The store's flag goes false on failure too, so the sidecar read is what
   * separates "there are timings now" from "that did not work"; a failure has
   * already said why in its own toast, and opening an empty editor would just
   * repeat it.
   */
  const editRef = useLatest({ queryClient, audioUrl, openEditor });
  useEffect(() => {
    if (!waitingForTimings || transcribing) return;
    void (async () => {
      // A session refresh can land between the run finishing and this read, and
      // one refused request is not "there are no timings": the sidecar is on
      // disk either way. A run that took a minute must not come out looking like
      // nothing happened because of an expired token, so try again before
      // deciding to keep the editor closed. Three tries, 1.2 s apart.
      for (let attempt = 0; attempt < 3; attempt++) {
        const data = await editRef.current.queryClient
          .ensureQueryData({ ...lyricsJsonOptions(editRef.current.audioUrl), staleTime: 0 })
          .catch(() => null);
        if (countSidecarWords(data) > 0) {
          // After the read, not before it: a state write in an effect's own body
          // makes React render twice for nothing.
          setWaitingForTimings(false);
          editRef.current.openEditor(null);
          return;
        }
        await delay(1200);
      }
      setWaitingForTimings(false);
    })();
    // The read is fresh because the store invalidates the sidecar queries before
    // it clears its flag; the latest query client, track and opener live in refs.
  }, [transcribing, waitingForTimings, editRef]);

  // The trigger doubles as the progress indicator: this menu is the only place
  // a re-run can be started from, so it is the natural place to watch one.
  const triggerIcon = ppBusy ? (
    <Loader2 size={size} className="animate-spin text-violet-400" />
  ) : ppFailed ? (
    <AlertCircle size={size} className="text-red-400" />
  ) : (
    <MoreHorizontal size={size} />
  );

  const triggerTitle = ppBusy
    ? `Post-processing: ${run?.stage || 'running'}`
    : ppFailed
      ? `Post-processing failed: ${run?.error || 'unknown error'}`
      : ppDone
        ? 'Post-processing complete'
        : 'Song actions';

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        data-tooltip={triggerTitle}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((o) => !o);
        }}
        className={`p-1.5 rounded-lg text-zinc-600 dark:text-zinc-400 hover:text-white hover:bg-white/10 transition-colors ${className}`}
      >
        {trigger ?? triggerIcon}
      </button>

      {open && (
        <PortalMenu anchorRef={btnRef} onClose={close} sheet={isMobile} title={song.title}>
          <PostProcessMenuItems song={song} audioUrl={audioUrl} t={t} close={close} act={act} />

          {onReuse && (
            <Item
              icon={<RotateCcw size={14} />}
              label={t('library.edit')}
              onClick={() => act(onReuse)}
            />
          )}
          {onReuse && hasStoredScore && (
            <Item
              icon={<FileMusic size={14} />}
              label={t('songActions.reuseScore', 'Reuse score')}
              onClick={() => act(() => emit('song-reuse-score', { song }))}
              title={t(
                'songActions.reuseScoreHint',
                'Open Create with the ABC score of this track, so a new prompt, genre or singer keeps the same score',
              )}
            />
          )}
          {onAddToPlaylist && (
            <Item
              icon={<ListPlus size={14} />}
              label={t('library.addToPlaylist')}
              onClick={() => act(onAddToPlaylist)}
              tone="text-pink-400 hover:bg-pink-500/10"
            />
          )}
          {onDownload && (
            <Item
              icon={<Download size={14} />}
              label={t('library.download')}
              onClick={() => act(onDownload)}
            />
          )}
          {canShowFileActions && (
            <Item
              icon={<FolderOpen size={14} />}
              label={revealLabel}
              onClick={() =>
                act(() => {
                  void handleRevealFile();
                })
              }
            />
          )}
          {canShowFileActions && navigator.clipboard && (
            <Item
              icon={<Clipboard size={14} />}
              label={t('songActions.copyFilePath', 'Copy file path')}
              onClick={() =>
                act(() => {
                  void handleCopyFilePath();
                })
              }
            />
          )}
          {onSendToCover && (
            <Item
              icon={<Disc3 size={14} />}
              label={t('library.sendToCover', 'Send to Cover Studio')}
              onClick={() => act(onSendToCover)}
              tone="text-cyan-400 hover:bg-cyan-500/10"
            />
          )}
          {renaming ? (
            <MenuRow className="text-zinc-700 dark:text-zinc-300">
              <Pencil size={14} className="flex-shrink-0" />
              <input
                autoFocus
                value={draft}
                aria-label={t('library.rename', 'Rename')}
                onChange={(e) => setDraft(e.target.value)}
                onFocus={(e) => e.target.select()}
                // The menu portals out of the row, but React still bubbles
                // portal events to the row, which would start playback.
                onClick={(e) => e.stopPropagation()}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === 'Enter') commitRename();
                  if (e.key === 'Escape') {
                    renameCommitted.current = false;
                    setRenaming(false);
                  }
                }}
                onBlur={commitRename}
                className="flex-1 min-w-0 bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 rounded px-1.5 py-0.5 text-sm outline-none focus:border-violet-400"
              />
            </MenuRow>
          ) : (
            <Item
              icon={<Pencil size={14} />}
              label={t('library.rename', 'Rename')}
              onClick={() => {
                setDraft(song.title || '');
                renameCommitted.current = true;
                setRenaming(true);
              }}
            />
          )}
          {onEditMetadata && (
            <Item
              icon={<Tags size={14} />}
              label={t('metadata.editTitle', 'Edit Metadata')}
              onClick={() => act(onEditMetadata)}
              tone="text-amber-400 hover:bg-amber-500/10"
            />
          )}

          <Item
            icon={<Tags size={14} />}
            label={t('metadata.measure', 'Measure BPM and key')}
            onClick={() => act(() => setMeasureSongId(song.id))}
            disabled={!audioUrl}
          />

          {extraItems}

          {!compact && (
            <SelfContainedItems
              song={song}
              transcribing={transcribing}
              hasSyncedLyrics={hasSyncedLyrics}
              onEditWordPlacement={() => {
                void handleEditWordPlacement();
              }}
              onRetranscribe={() => {
                void startTranscribe();
              }}
              onOpenCoverArt={() => openCoverArtPrompt(song)}
              abTrackAId={abTrackAId}
              abTrackBId={abTrackBId}
              act={act}
            />
          )}

          {onDelete && (
            <>
              <Divider />
              <Item
                icon={<Trash2 size={14} />}
                label={t('library.delete')}
                onClick={() => act(onDelete)}
                tone="text-red-400 hover:bg-red-500/10"
              />
            </>
          )}
        </PortalMenu>
      )}
      {measureSongId && (
        <MeasureMetadataDialog
          key={measureSongId}
          songId={measureSongId}
          onClose={() => setMeasureSongId(null)}
        />
      )}

      {editing && (
        <WordPlacementEditor
          song={editing.song}
          audioUrl={editing.song.audioUrl || editing.song.audio_url || ''}
          seed={editing.seed}
          onClose={() => setEditing(null)}
        />
      )}
    </>
  );
};
