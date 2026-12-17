import React from 'react';
import type { TFunction } from 'i18next';
import { useQuery } from '@tanstack/react-query';
import { AlertCircle, FileMusic, Loader2, Sparkles, Undo2 } from 'lucide-react';
import type { Song } from '@/types';
import {
  canPostProcess,
  dismissRun,
  revertPostProcessing,
  startPostProcessing,
  usePostProcessRun,
} from '@/stores/postProcessStore';
import { scoreAbcOptions } from '@/queries/shell-queue/lyrics';
import { logError } from '@/utils/log';
import { errorMessage } from '@/utils/format/errorMessage';
import { Item, Divider } from './menuChrome';
import { downloadScoreAbc } from './ownedActions';

interface Props {
  song: Song;
  audioUrl: string;
  t: TFunction;
  close: () => void;
  act: (fn: () => void) => void;
}

export function PostProcessMenuItems({ song, audioUrl, t, close, act }: Props): React.ReactElement {
  const run = usePostProcessRun(song.id);
  const pp = canPostProcess(song);
  const ppBusy =
    !!run && (run.status === 'starting' || run.status === 'pending' || run.status === 'running');
  const ppFailed = run?.status === 'failed';
  const hasMastered = !!(song.masteredAudioUrl || song.mastered_audio_url);
  const { data: scoreAbc } = useQuery({
    ...scoreAbcOptions(audioUrl),
    enabled: !!audioUrl,
  });

  const handleRevert = async () => {
    close();
    try {
      await revertPostProcessing(song);
    } catch (err) {
      logError('SongActionsMenu', '[PostProcess] Revert failed:', errorMessage(err));
    }
  };

  const handlePostProcess = async () => {
    close();
    try {
      await startPostProcessing(song);
    } catch (err) {
      // startPostProcessing has already parked the message on the run, which
      // the trigger badge surfaces. Nothing to do but keep it out of the void.
      logError('SongActionsMenu', '[PostProcess]', errorMessage(err));
    }
  };

  return (
    <>
      {/* Post-processing — the reason this menu exists. Deliberately first
          and deliberately shown (disabled) rather than hidden when it can't
          run, so "why can't I master this?" has an answer on hover. */}
      <Item
        icon={ppBusy ? <Loader2 size={14} className="animate-spin" /> : <Sparkles size={14} />}
        label={
          ppBusy ? run?.stage || 'Post-processing...' : t('songActions.postProcess', 'Run Post-Processing')
        }
        onClick={handlePostProcess}
        disabled={!pp.enabled}
        title={
          pp.enabled
            ? t(
                'songActions.postProcessHint',
                'Runs the full PP chain with your current settings, even if the global toggle is off',
              )
            : pp.reason
        }
        tone="text-violet-400 hover:bg-violet-500/10"
      />
      {/* The way back out. Without it a single bad pass — wrong settings,
          or a chain that was half-configured — locks the track out of
          post-processing for good. */}
      {hasMastered && (
        <Item
          icon={<Undo2 size={14} />}
          label={t('songActions.removePostProcess', 'Remove Post-Processed Version')}
          onClick={handleRevert}
          title="Deletes the processed file so the chain can be run again. The raw render is untouched."
          tone="text-amber-400 hover:bg-amber-500/10"
        />
      )}
      {scoreAbc && (
        <Item
          icon={<FileMusic size={14} />}
          label={t('songActions.downloadLeadSheet', 'Download ABC Lead Sheet')}
          onClick={() => act(() => downloadScoreAbc(song, scoreAbc))}
          title={t('songActions.downloadLeadSheetHint', 'The ABC score YuE2 planned this track from')}
        />
      )}
      {ppFailed && (
        <Item
          icon={<AlertCircle size={14} />}
          label="Dismiss PP error"
          onClick={() => act(() => dismissRun(song.id))}
          title={run?.error}
          tone="text-red-400 hover:bg-red-500/10"
        />
      )}

      <Divider />
    </>
  );
}
