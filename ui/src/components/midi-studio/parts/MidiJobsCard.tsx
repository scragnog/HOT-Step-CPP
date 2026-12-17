import { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, Download, Loader2, Search, Trash2, X } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { IconButton } from '@/components/shared/controls/IconButton';
import { PaginationControls } from '@/components/shared/controls/PaginationControls';
import { usePagination, type PageSize } from '@/components/shared/controls/usePagination';
import {
  HF_MODEL_URLS,
  getMidiFileUrl,
  midiPhaseLabel,
  type MidiJobSummary,
} from '@/services/midiStudioApi';

interface Props {
  jobs: MidiJobSummary[];
  selectedJobId: string | null;
  onSelectJob: (id: string) => void;
  onDelete: (id: string) => void;
}

const MIDI_PAGE_SIZE_KEY = 'hs-midi-jobs-pageSize';
const MIDI_PAGE_SIZE_DEFAULT = 10;
const MIDI_PAGE_SIZE_OPTIONS: readonly PageSize[] = [5, 10, 20, 50, 'all'];

/** The transcription list: progress, failures and per-job actions. */
export function MidiJobsCard({ jobs, selectedJobId, onSelectJob, onDelete }: Props) {
  const { t } = useTranslation();
  const [search, setSearch] = useState('');

  const filteredJobs = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return jobs;
    return jobs.filter(
      (job) =>
        job.sourceFileName.toLowerCase().includes(q) ||
        job.model.toLowerCase().includes(q) ||
        job.status.toLowerCase().includes(q) ||
        (job.error ?? '').toLowerCase().includes(q),
    );
  }, [jobs, search]);

  const { pageRows, controls, reset } = usePagination(filteredJobs, {
    storageKey: MIDI_PAGE_SIZE_KEY,
    pageSizeOptions: MIDI_PAGE_SIZE_OPTIONS,
    defaultPageSize: MIDI_PAGE_SIZE_DEFAULT,
  });

  const updateSearch = (value: string) => {
    setSearch(value);
    reset();
  };

  return (
    <div className="rounded-xl border border-zinc-200 dark:border-white/5 bg-white dark:bg-zinc-900 p-4">
      <div className="flex items-center justify-between gap-2 mb-3">
        <div className="text-sm font-semibold text-zinc-900 dark:text-white">
          {t('midiStudio.transcriptions')}
        </div>
        {jobs.length > 0 && (
          <span className="text-[11px] text-zinc-500 tabular-nums">
            {filteredJobs.length === jobs.length
              ? jobs.length
              : `${filteredJobs.length} / ${jobs.length}`}
          </span>
        )}
      </div>

      {jobs.length === 0 ? (
        <div className="text-xs text-zinc-400 dark:text-zinc-500">
          {t('midiStudio.noJobs', 'No transcriptions yet.')}
        </div>
      ) : (
        <>
          <div className="relative mb-3">
            <Search
              size={13}
              className="absolute left-2.5 top-1/2 -translate-y-1/2 text-zinc-400 pointer-events-none"
            />
            <input
              type="text"
              value={search}
              onChange={(e) => updateSearch(e.target.value)}
              placeholder={t('midiStudio.searchJobs', 'Search transcriptions')}
              aria-label={t('midiStudio.searchJobs', 'Search transcriptions')}
              className="w-full pl-8 pr-8 py-1.5 rounded-lg bg-zinc-100 dark:bg-black/20 border border-zinc-200 dark:border-white/10 text-xs text-zinc-900 dark:text-white placeholder-zinc-400 outline-none focus:border-pink-500/50"
            />
            {search && (
              <IconButton
                label={t('midiStudio.clearSearch', 'Clear search')}
                onClick={() => updateSearch('')}
                className="absolute right-1 top-1/2 -translate-y-1/2 p-1 rounded-md text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200 transition-colors"
              >
                <X size={12} />
              </IconButton>
            )}
          </div>

          {filteredJobs.length === 0 ? (
            <div className="px-1 py-4 text-xs text-zinc-400 dark:text-zinc-500">
              {t('midiStudio.noMatchingJobs', 'No transcriptions match your search.')}
            </div>
          ) : (
            <>
              <div className="flex flex-col gap-2">
                {pageRows.map((job) => {
                  const running = job.status === 'queued' || job.status === 'transcribing';
                  // A failed job can still hold a partial .mid (the failed badge stays).
                  const hasMidi = job.status === 'done' || (job.status === 'failed' && !!job.partial);
                  const selectable = hasMidi || job.status === 'transcribing';
                  const open = selectedJobId === job.id;
                  const pct = job.chunksTotal
                    ? (100 * ((job.chunksDone || 0) + (job.sub || 0))) / job.chunksTotal
                    : 0;
                  return (
                    <div
                      key={job.id}
                      className={`rounded-lg border px-3 py-2.5 transition-colors ${
                        open
                          ? 'border-pink-500/80 bg-pink-500/10 dark:bg-pink-500/20'
                          : 'border-zinc-200 dark:border-white/5 bg-white dark:bg-transparent hover:bg-zinc-50 dark:hover:bg-white/5'
                      }`}
                    >
                      <div className="flex items-center gap-3">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              disabled={!selectable}
                              aria-current={open ? 'true' : undefined}
                              onClick={() => onSelectJob(job.id)}
                              className="min-w-0 text-left text-sm font-medium text-zinc-800 dark:text-zinc-200 disabled:cursor-default"
                              style={{
                                display: '-webkit-box',
                                WebkitLineClamp: 2,
                                WebkitBoxOrient: 'vertical',
                                overflow: 'hidden',
                                overflowWrap: 'anywhere',
                              }}
                            >
                              {job.sourceFileName}
                            </button>
                            <span className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-200 dark:bg-white/10 text-zinc-500 dark:text-zinc-400 capitalize flex-shrink-0">
                              {job.model}
                            </span>
                          </div>
                          {running && (
                            <div className="mt-1">
                              <span className="flex items-center gap-1.5 text-[11px] text-zinc-500 dark:text-zinc-400">
                                <Loader2 size={11} className="animate-spin flex-shrink-0" />
                                {job.status === 'queued'
                                  ? t('midiStudio.statusQueued')
                                  : (midiPhaseLabel(t, job.phase, job.sub) ??
                                    t('midiStudio.statusTranscribing', {
                                      done: job.chunksDone || 0,
                                      total: job.chunksTotal || 0,
                                      notes: job.noteCount,
                                    }))}
                              </span>
                              {job.status === 'transcribing' && (
                                <span className="block h-1 mt-1 rounded bg-zinc-200 dark:bg-white/10 overflow-hidden">
                                  <span
                                    className="block h-full bg-pink-500 transition-all"
                                    style={{ width: `${pct}%` }}
                                  />
                                </span>
                              )}
                            </div>
                          )}
                          {/* live player appears as soon as transcription starts —
                          play immediately, crossfade original <-> MIDI */}
                          {job.status === 'done' && (
                            <div className="flex items-center gap-1.5 mt-0.5 text-[11px] text-emerald-600 dark:text-emerald-400">
                              <CheckCircle2 size={11} />
                              {t('midiStudio.doneSummary', {
                                notes: job.noteCount,
                                seconds: Math.round(job.durationSec),
                              })}
                            </div>
                          )}
                          {job.status === 'failed' && (
                            <>
                              <div className="mt-0.5 text-[11px] text-red-500 dark:text-red-400 truncate">
                                {job.error || t('midiStudio.statusFailed')}
                              </div>
                              {job.gated && job.model !== 'dettato' && (
                                <div className="mt-1 text-[11px] text-amber-600 dark:text-amber-400 flex items-start gap-1">
                                  <AlertTriangle size={11} className="mt-0.5 flex-shrink-0" />
                                  <span>
                                    {t('midiStudio.gatedHint')}{' '}
                                    <a
                                      href={HF_MODEL_URLS[job.model]}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="underline"
                                    >
                                      {t('midiStudio.gatedHintLink', { model: job.model })}
                                    </a>
                                  </span>
                                </div>
                              )}
                            </>
                          )}
                        </div>
                        <div className="flex items-center gap-1 flex-shrink-0">
                          {hasMidi && (
                            <>
                              <a
                                href={getMidiFileUrl(job.id)}
                                className="p-1.5 rounded-md text-zinc-500 hover:text-pink-600 dark:hover:text-pink-400 hover:bg-zinc-200 dark:hover:bg-white/10 transition-colors"
                                aria-label={t('midiStudio.downloadMid')}
                                data-tooltip={t('midiStudio.downloadMid')}
                                download
                              >
                                <Download size={15} />
                              </a>
                            </>
                          )}
                          <IconButton
                            label={running ? t('midiStudio.cancel') : t('midiStudio.delete')}
                            hint={
                              running
                                ? t(
                                    'midiStudio.cancelHint',
                                    'Stops this transcription. The partial MIDI is discarded.',
                                  )
                                : t(
                                    'midiStudio.deleteHint',
                                    'Removes this transcription and its MIDI file.',
                                  )
                            }
                            onClick={() => onDelete(job.id)}
                            className="p-1.5 rounded-md text-zinc-500 hover:text-red-500 hover:bg-zinc-200 dark:hover:bg-white/10 transition-colors"
                          >
                            {running ? <X size={15} /> : <Trash2 size={15} />}
                          </IconButton>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="mt-3 pt-3 border-t border-zinc-200 dark:border-white/5">
                <PaginationControls {...controls} accent="pink" />
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
