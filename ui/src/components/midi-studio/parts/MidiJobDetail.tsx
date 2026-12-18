import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { queryManager } from '@/queries/invalidation';
import { midiJobsOptions, midiNotesOptions } from '@/queries/studios/midi';
import {
  exportMidi,
  getMidiFileUrl,
  type MidiExportOptions,
  type MidiJobSummary,
} from '@/services/midiStudioApi';
import { errorMessage } from '@/utils/format/errorMessage';
import { MidiExportPanel, MidiGridPlaceholder } from '../MidiExportPanel';
import { MidiPlayer } from '../MidiPlayer';
import { MidiSoundFontPicker } from '../MidiSoundFontPicker';
import { MidiFullVelocity } from '../MidiTrackControls';

/** The selected job: its player, export settings and download. */
export function MidiJobDetail({ job }: { job: MidiJobSummary }) {
  const { t } = useTranslation();
  const client = useQueryClient();
  const {
    data,
    error,
    isPending: busy,
    mutate,
  } = useMutation({
    mutationFn: async (next: MidiExportOptions) => {
      await exportMidi(job.id, next);
      return next;
    },
    onSuccess: () =>
      Promise.all([
        queryManager.invalidate(client, midiNotesOptions(job.id).queryKey),
        queryManager.invalidate(client, midiJobsOptions().queryKey),
      ]),
  });
  const applied = data ?? job.exportOptions ?? {};
  const apply = (next: MidiExportOptions, onSuccess?: () => void) => mutate(next, { onSuccess });
  const performance =
    job.status === 'done'
      ? {
          busy,
          onProgram: (source: number, target: number) => {
            const programOverrides = { ...applied.programOverrides };
            if (source === target) delete programOverrides[source];
            else programOverrides[source] = target;
            apply({ ...applied, programOverrides });
          },
        }
      : undefined;

  const soundAndVelocity = (
    <>
      <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
        <MidiFullVelocity
          checked={applied.fullVelocity === true}
          disabled={busy || job.status !== 'done'}
          onChange={(fullVelocity) => apply({ ...applied, fullVelocity })}
        />
      </div>
      <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
        <MidiSoundFontPicker />
      </div>
    </>
  );
  return (
    <>
      <div className="min-w-0 rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
        <div className="mb-2 break-words text-sm font-semibold text-zinc-900 dark:text-white">
          {job.sourceFileName}
        </div>
        <MidiPlayer
          jobId={job.id}
          sourceAudioUrl={job.sourceAudioUrl}
          live={job.status === 'transcribing'}
          performance={performance}
        />
      </div>
      <div className="min-w-0 flex flex-col gap-4">
        {error && (
          <p role="alert" className="text-xs text-red-500 dark:text-red-400">
            {errorMessage(error)}
          </p>
        )}
        {job.status === 'done' ? (
          <MidiExportPanel
            jobId={job.id}
            applied={applied}
            apply={apply}
            busy={busy}
            afterGrid={soundAndVelocity}
          />
        ) : (
          <>
            <MidiGridPlaceholder />
            {soundAndVelocity}
          </>
        )}
        {job.status !== 'transcribing' && (
          <a
            href={getMidiFileUrl(job.id)}
            download
            className="rounded-lg bg-pink-500 px-4 py-2 text-center text-sm font-semibold text-white hover:bg-pink-400"
          >
            {t('midiStudio.downloadMid')}
          </a>
        )}
      </div>
    </>
  );
}
