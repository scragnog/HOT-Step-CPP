// MidiStudio.tsx — MIDI Studio orchestrator (audio → MIDI transcription)
//
// Pick any track from the library, transcribe it to multi-instrument MIDI,
// preview the result as a piano roll, and download the .mid.
//
// Transcription runs on the NATIVE ace-midi engine (a GGML port of
// MuScriptor by Kyutai & Mirelo — full attribution in the footer card).
// Model weights are gated on Hugging Face and downloaded in-app with the
// user's read token.

import React, { useCallback, useMemo, useState } from 'react';
import { Piano, Download, Loader2, AlertTriangle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAuth } from '@/context/AuthContext';
import { readStringOrNull } from '@/utils/storage/storageJson';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { midiJobsOptions, midiStatusOptions, removeMidiJob } from '@/queries/studios/midi';
import { queryManager } from '@/queries/invalidation';
import { useStudioSongs } from '@/queries/studios/shared';
import type { Song } from '@/types';
import {
  submitTranscription,
  saveHfToken,
  startModelDownload,
  BEAT_MODEL,
  dettatoReady,
  isMidiModel,
  type MidiJobSummary,
  type MidiModel,
} from '@/services/midiStudioApi';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useUpload } from '@/queries/writes';
import { errorMessage } from '@/utils/format/errorMessage';
import { writeString } from '@/utils/storage/storageJson';
import { MidiEmptyWorkspace } from './parts/MidiEmptyWorkspace';
import { MidiJobDetail } from './parts/MidiJobDetail';
import { MidiHfAccess } from './parts/MidiHfAccess';
import { MidiModelChooser } from './parts/MidiModelChooser';
import { MidiJobsCard } from './parts/MidiJobsCard';
import { MidiCredits } from './parts/MidiCredits';
import { MidiSourcePicker } from './parts/MidiSourcePicker';

/** Jobs the centre player can show: finished, live, or a failed run with partial MIDI. */
function isPreviewable(job: MidiJobSummary): boolean {
  return (
    job.status === 'done' ||
    job.status === 'transcribing' ||
    (job.status === 'failed' && !!job.partial)
  );
}

function newestJob(
  jobs: MidiJobSummary[],
  match: (job: MidiJobSummary) => boolean,
): MidiJobSummary | undefined {
  return [...jobs].filter(match).sort((a, b) => b.createdAt.localeCompare(a.createdAt))[0];
}

export const MidiStudio: React.FC = () => {
  const { t } = useTranslation();
  const { sessionEpoch } = useAuth();
  void sessionEpoch;
  const client = useQueryClient();
  const statusQuery = useQuery(midiStatusOptions());
  const jobsQuery = useQuery(midiJobsOptions());
  const status = statusQuery.data;
  const jobs = jobsQuery.data ?? [];
  const refreshStatus = () => queryManager.invalidate(client, midiStatusOptions().queryKey);
  const refreshJobs = () => queryManager.invalidate(client, midiJobsOptions().queryKey);
  // No per-mutation retry: the client default is already off (queries/client.ts).
  const deletion = useMutation({ mutationFn: (id: string) => removeMidiJob(client, id) });

  // ── HF access token (gated weights) ──
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [hfTokenError, setHfTokenError] = useState('');
  // Once a token is saved the card collapses to a slim row; "Change" reopens it
  const [showTokenEditor, setShowTokenEditor] = useState(false);

  // ── Source selection ──
  const [showLibrary, setShowLibrary] = useState(false);
  const [librarySearch, setLibrarySearch] = useState('');
  const songsQuery = useStudioSongs(showLibrary);
  const librarySongs = (songsQuery.data?.songs ?? []).filter((song) => song.audioUrl);
  const [sourceAudioUrl, setSourceAudioUrl] = useState('');
  const [sourceName, setSourceName] = useState('');
  const [sourceSongId, setSourceSongId] = useState<string | undefined>(undefined);
  // Validated, not just cast: a model id saved by a build that offered a size
  // this one no longer ships would otherwise be sent to the engine as the model.
  const [model, setModel] = useState<MidiModel>(() => {
    const stored = readStringOrNull('hs-midi-model');
    return isMidiModel(stored) ? stored : 'small';
  });
  const [electricGuitarProgram, setElectricGuitarProgram] = usePersistedState(
    'hs-midi-electric-guitar-program',
    30,
  );
  const [repair, setRepair] = useState(() => readStringOrNull('hs-midi-repair') !== '0');
  const [speculative, setSpeculative] = useState(
    () => readStringOrNull('hs-midi-speculative') !== '0',
  );

  // ── Jobs ──
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [followJob, setFollowJob] = useState<string | null>(null);
  const liveJob = jobs.find((j) => j.status === 'transcribing')?.id;
  if (liveJob && liveJob !== followJob) {
    setFollowJob(liveJob);
    setSelectedJobId(liveJob);
  }
  const selectedJob =
    jobs.find((j) => j.id === selectedJobId && isPreviewable(j)) ??
    (sourceAudioUrl
      ? newestJob(jobs, (j) => j.sourceAudioUrl === sourceAudioUrl && isPreviewable(j))
      : newestJob(jobs, (j) => j.status === 'done'));
  const [submitError, setSubmitError] = useState('');
  const filteredSongs = useMemo(() => {
    if (!librarySearch.trim()) return librarySongs;
    const q = librarySearch.toLowerCase();
    return librarySongs.filter(
      (s) =>
        s.title?.toLowerCase().includes(q) ||
        s.artistName?.toLowerCase().includes(q) ||
        s.style?.toLowerCase().includes(q),
    );
  }, [librarySongs, librarySearch]);

  const handleSelectSong = useCallback((song: Song) => {
    setSourceAudioUrl(song.audioUrl || song.audio_url || '');
    setSourceName(song.title || 'Library Track');
    setSourceSongId(song.id);
    setShowLibrary(false);
    setSelectedJobId(null);
    setFollowJob(null);
    setSubmitError('');
  }, []);

  // ── Upload a track from the user's PC (same endpoint Repaint uses) ──
  const { mutate: uploadAudio, isPending: isUploading } = useUpload<{ audio_url?: string }>();
  const handleFileUpload = useCallback(
    (file: File) => {
      setSubmitError('');
      uploadAudio({
        path: '/upload/audio',
        files: [{ field: 'audio', file }],
        // The inline submitError line below is the sole notifier for this upload.
        silent: true,
        onSuccess: (data) => {
          if (!data.audio_url) return;
          setSourceAudioUrl(data.audio_url);
          setSourceName(file.name);
          setSourceSongId(undefined);
          setShowLibrary(false);
          setSelectedJobId(null);
          setFollowJob(null);
        },
        onError: (err) => setSubmitError(errorMessage(err)),
      });
    },
    [uploadAudio],
  );
  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      const file = e.dataTransfer.files?.[0];
      if (file) handleFileUpload(file);
    },
    [handleFileUpload],
  );

  const handleRepairChange = (v: boolean) => {
    setRepair(v);
    writeString('hs-midi-repair', v ? '1' : '0');
  };
  const handleModelChange = (m: MidiModel) => {
    setModel(m);
    writeString('hs-midi-model', m);
  };
  const handleSpeculativeChange = (v: boolean) => {
    setSpeculative(v);
    writeString('hs-midi-speculative', v ? '1' : '0');
  };

  // All three model-download buttons share this mutation: the inline
  // submitError line is the sole notifier (startModelDownload is silent).
  const downloadMut = useMutation({
    mutationFn: (m: MidiModel | typeof BEAT_MODEL) => startModelDownload(m),
    onSuccess: () => refreshStatus(),
    onError: (err) => setSubmitError(errorMessage(err)),
  });

  const transcribeMut = useMutation({
    mutationFn: () =>
      submitTranscription({
        sourceAudioUrl,
        sourceFileName: sourceName,
        songId: sourceSongId,
        model,
        speculative,
        repair,
        electricGuitarProgram,
      }),
    onSuccess: () => refreshJobs(),
    onError: (err) => setSubmitError(errorMessage(err)),
  });
  const handleTranscribe = () => {
    if (!sourceAudioUrl) return;
    setSubmitError('');
    transcribeMut.mutate();
  };

  const hfTokenMut = useMutation({
    mutationFn: (tok: string) => saveHfToken(tok),
    onSuccess: (_data, tok) => {
      setHfTokenInput('');
      if (tok.trim()) setShowTokenEditor(false);
      refreshStatus();
    },
    onError: (err) => setHfTokenError(errorMessage(err)),
  });
  const handleSaveHfToken = (tok: string) => {
    setHfTokenError('');
    hfTokenMut.mutate(tok);
  };

  const handleDelete = async (jobId: string) => {
    try {
      await deletion.mutateAsync(jobId);
      if (selectedJobId === jobId) setSelectedJobId(null);
      if (followJob === jobId) setFollowJob(null);
    } catch (err) {
      setSubmitError(errorMessage(err));
    }
  };

  const engineMissing = !!status && !status.engineAvailable;
  const modelState = status?.models?.[model];
  // dettato is ready when the folders this run reads are there: the repairer's only while its switch is on.
  const modelReady =
    model === 'dettato' ? dettatoReady(status?.models, repair) : !!modelState?.downloaded;
  // The transcribe in flight is a duplicate-job guard: the job list only shows
  // it after the status refresh, so the mutation's own pending covers the gap.
  const canTranscribe =
    !!status?.engineAvailable &&
    modelReady &&
    !!sourceAudioUrl &&
    !isUploading &&
    !transcribeMut.isPending;

  return (
    <div className="h-full w-full overflow-y-auto">
      <div className="w-full min-w-0 max-[1023px]:px-3 min-[1024px]:px-6 py-8 flex flex-col gap-6">
        {/* ── Header ── */}
        <div>
          <h1 className="text-2xl font-bold text-zinc-900 dark:text-white flex items-center gap-3">
            <Piano size={26} className="text-pink-500 dark:text-pink-400" />
            {t('midiStudio.title')}
          </h1>
          <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
            {t('midiStudio.subtitle')}
          </p>
        </div>

        {/* ── Engine missing banner (broken install / old build) ── */}
        {engineMissing && (
          <div className="rounded-xl border border-red-300/60 dark:border-red-500/20 bg-red-50 dark:bg-red-500/5 p-4 flex items-start gap-3">
            <AlertTriangle size={18} className="text-red-500 mt-0.5 flex-shrink-0" />
            <div className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
              <div className="text-sm font-semibold text-zinc-900 dark:text-white mb-1">
                {t('midiStudio.engineMissingTitle')}
              </div>
              {t('midiStudio.engineMissingBody')}
            </div>
          </div>
        )}

        <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-[minmax(340px,380px)_minmax(0,1fr)_minmax(260px,320px)] items-start">
          <div className="min-w-0 flex flex-col gap-6">
            {/* ── Hugging Face model access (weights are gated) ──
             Collapses to a slim confirmation row once a token is saved. */}
            {status && (
              <MidiHfAccess
                status={status}
                showTokenEditor={showTokenEditor}
                onShowTokenEditor={setShowTokenEditor}
                tokenInput={hfTokenInput}
                onTokenInputChange={setHfTokenInput}
                tokenError={hfTokenError}
                saving={hfTokenMut.isPending}
                onSave={handleSaveHfToken}
              />
            )}

            {/* ── New transcription ── */}
            <div
              className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4"
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
            >
              <div className="text-sm font-semibold text-zinc-900 dark:text-white mb-3">
                {t('midiStudio.newTranscription')}
              </div>

              {/* Source picker: library track or a file from the user's PC */}
              <MidiSourcePicker
                showLibrary={showLibrary}
                onToggleLibrary={() => setShowLibrary((v) => !v)}
                songs={filteredSongs}
                librarySearch={librarySearch}
                onLibrarySearchChange={setLibrarySearch}
                onSelectSong={handleSelectSong}
                sourceName={sourceName}
                onClearSource={() => {
                  setSourceAudioUrl('');
                  setSourceName('');
                  setSourceSongId(undefined);
                  setSelectedJobId(null);
                  setFollowJob(null);
                }}
                isUploading={isUploading}
                onUploadFile={handleFileUpload}
              />

              <MidiModelChooser
                model={model}
                onModelChange={handleModelChange}
                status={status}
                onDownload={(m) => downloadMut.mutate(m)}
                repair={repair}
                onRepairChange={handleRepairChange}
                electricGuitarProgram={electricGuitarProgram}
                onElectricGuitarProgramChange={(program) =>
                  setElectricGuitarProgram(program)
                }
                speculative={speculative}
                onSpeculativeChange={handleSpeculativeChange}
              />

              {/* Primary action morphs with the selected model's state:
              download weights -> downloading progress -> transcribe. */}
              <div className="mt-4 flex items-center gap-3 flex-wrap">
                {modelState &&
                  !modelReady &&
                  !modelState.downloading &&
                  !status?.hfTokenSet &&
                  model !== 'dettato' && (
                    <span className="text-xs text-amber-600 dark:text-amber-400">
                      {t('midiStudio.needTokenHint')}
                    </span>
                  )}
                {modelReady && !sourceAudioUrl && (
                  <span className="text-xs text-zinc-400 dark:text-zinc-500">
                    {t('midiStudio.pickTrackHint')}
                  </span>
                )}
                {submitError && (
                  <span className="text-xs text-red-500 dark:text-red-400">{submitError}</span>
                )}
                {modelState && !modelReady ? (
                  <button
                    onClick={() => {
                      if (modelState.downloading) return;
                      setSubmitError('');
                      downloadMut.mutate(model);
                    }}
                    disabled={modelState.downloading || engineMissing}
                    className="ml-auto px-5 py-2.5 rounded-lg text-sm font-semibold bg-pink-500 hover:bg-pink-400 text-white disabled:opacity-60 disabled:cursor-wait transition-colors flex items-center gap-2"
                  >
                    {modelState.downloading ? (
                      <>
                        <Loader2 size={16} className="animate-spin" />
                        {t('midiStudio.downloadingCta', {
                          model,
                          pct: modelState.totalBytes
                            ? Math.round((100 * modelState.receivedBytes) / modelState.totalBytes)
                            : 0,
                        })}
                      </>
                    ) : (
                      <>
                        <Download size={16} /> {t('midiStudio.downloadCta', { model })}
                      </>
                    )}
                  </button>
                ) : (
                  <button
                    onClick={handleTranscribe}
                    disabled={!canTranscribe}
                    className="ml-auto px-5 py-2.5 rounded-lg text-sm font-semibold bg-pink-500 hover:bg-pink-400 text-white disabled:opacity-40 disabled:cursor-not-allowed transition-colors flex items-center gap-2"
                  >
                    <Piano size={16} /> {t('midiStudio.transcribe')}
                  </button>
                )}
              </div>
            </div>

            <MidiJobsCard
              jobs={jobs}
              selectedJobId={selectedJob?.id ?? null}
              onSelectJob={setSelectedJobId}
              onDelete={(jobId) => {
                void handleDelete(jobId);
              }}
            />
          </div>
          {selectedJob ? (
            <MidiJobDetail key={selectedJob.id} job={selectedJob} />
          ) : (
            <MidiEmptyWorkspace />
          )}
        </div>

        {/* ── Attribution ── */}
        <MidiCredits />
      </div>
    </div>
  );
};
