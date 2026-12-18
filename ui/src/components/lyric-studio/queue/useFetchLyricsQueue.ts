// useFetchLyricsQueue.ts — the "Fetch Lyrics" mode of the Lyric Studio bulk queue.
//
// Split out of QueuePanel.tsx: one hook per queue mode, so the
// panel is a shell that picks a mode instead of holding every mode's state.
// This mode owns its own input, its queue rows and the workflow job that
// fetches them; the panel only renders what the hook returns.

import { useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { lyricWorkflowApi } from '@/services/lyricWorkflowApi';
import { errorMessage } from '@/utils/format/errorMessage';
import type { LyricsSet } from '@/services/lireekApi';

interface FetchEntry {
  artist: string;
  album: string;
}
type FetchStatus = 'pending' | 'running' | 'done' | 'error' | 'skipped';
export interface FetchQueueItem extends FetchEntry {
  id: string;
  status: FetchStatus;
  error?: string;
  songsFetched?: number;
}
export type FetchInputMode = 'paste' | 'structured';

/** One entry per line: `Artist | Album`, `Artist - Album`, or a bare artist
 *  (which fetches that artist's top songs). `#` starts a comment line. */
function parseFetchEntries(text: string): FetchEntry[] {
  return text
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'))
    .map((line) => {
      let parts: string[];
      if (line.includes('|')) parts = line.split('|').map((s) => s.trim());
      else if (line.includes(' - ') && !line.startsWith('http'))
        parts = line.split(' - ', 2).map((s) => s.trim());
      else parts = [line.trim()];
      return { artist: parts[0] || '', album: parts[1] || '' };
    })
    .filter((e) => e.artist.length > 0);
}

export interface FetchLyricsQueueArgs {
  token: string | null | undefined;
  lyricsSets: LyricsSet[];
  showToast?: (msg: string) => void;
  onFetchComplete?: () => void;
}

export interface FetchLyricsQueueState {
  fetchInputMode: FetchInputMode;
  setFetchInputMode: (mode: FetchInputMode) => void;
  pasteText: string;
  setPasteText: (text: string) => void;
  structuredRows: FetchEntry[];
  addStructuredRow: () => void;
  removeStructuredRow: (index: number) => void;
  updateStructuredRow: (index: number, field: 'artist' | 'album', value: string) => void;
  fetchMaxSongs: number;
  setFetchMaxSongs: (count: number) => void;
  fetchQueue: FetchQueueItem[];
  fetchRunning: boolean;
  /** How many entries the current input would submit — drives the Fetch button. */
  parsedCount: number;
  startFetchQueue: () => Promise<void>;
  stopFetchQueue: () => void;
  clearFetchQueue: () => void;
  fetchQueuePending: number;
  fetchQueueDone: number;
  fetchQueueErrors: number;
  fetchQueueSkipped: number;
}

export function useFetchLyricsQueue({
  token,
  lyricsSets,
  showToast,
  onFetchComplete,
}: FetchLyricsQueueArgs): FetchLyricsQueueState {
  const { t } = useTranslation();
  const [fetchInputMode, setFetchInputMode] = useState<FetchInputMode>('paste');
  const [pasteText, setPasteText] = useState('');
  const [structuredRows, setStructuredRows] = useState<FetchEntry[]>([{ artist: '', album: '' }]);
  const [fetchMaxSongs, setFetchMaxSongs] = useState(50);
  const [fetchQueue, setFetchQueue] = useState<FetchQueueItem[]>([]);
  const [fetchRunning, setFetchRunning] = useState(false);
  const fetchJobRef = useRef<string | null>(null);

  const addStructuredRow = () => setStructuredRows((prev) => [...prev, { artist: '', album: '' }]);
  const removeStructuredRow = (idx: number) =>
    setStructuredRows((prev) => prev.filter((_, i) => i !== idx));
  const updateStructuredRow = (idx: number, field: 'artist' | 'album', value: string) => {
    setStructuredRows((prev) =>
      prev.map((row, i) => (i === idx ? { ...row, [field]: value } : row)),
    );
  };

  const startFetchQueue = async () => {
    if (!token) {
      showToast?.('Not authenticated');
      return;
    }
    const entries =
      fetchInputMode === 'paste'
        ? parseFetchEntries(pasteText)
        : structuredRows.filter((r) => r.artist.trim().length > 0);
    if (entries.length === 0) {
      showToast?.('No valid entries to fetch');
      return;
    }

    const existingArtistAlbums = new Set(
      lyricsSets.map(
        (ls) => `${(ls.artist_name || '').toLowerCase()}|||${(ls.album || '').toLowerCase()}`,
      ),
    );

    const items: FetchQueueItem[] = entries.map((e, i) => {
      const key = `${e.artist.toLowerCase()}|||${e.album.toLowerCase()}`;
      const alreadyExists = existingArtistAlbums.has(key);
      return {
        ...e,
        id: `fetch-${Date.now()}-${i}`,
        status: alreadyExists ? ('skipped' as FetchStatus) : ('pending' as FetchStatus),
        error: alreadyExists ? 'Already exists' : undefined,
      };
    });

    setFetchQueue(items);
    setFetchRunning(true);
    const pending = items
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => item.status === 'pending');
    let completed = 0,
      failed = 0;
    const skipped = items.length - pending.length;
    try {
      if (pending.length) {
        const job = await lyricWorkflowApi.submitBatch(
          pending.map(({ item }) => ({
            type: 'fetch',
            artist: item.artist,
            album: item.album,
            maxSongs: fetchMaxSongs,
          })),
        );
        fetchJobRef.current = job.id;
        const status = await lyricWorkflowApi.follow(job.id, {
          onEvent: (event) => {
            const data = event.data as {
              index?: number;
              value?: { songs_fetched?: number };
              error?: string;
            } | null;
            const row = data?.index === undefined ? undefined : pending[data.index];
            if (!row) return;
            if (event.type === 'item-start')
              setFetchQueue((prev) =>
                prev.map((q, i) => (i === row.index ? { ...q, status: 'running' } : q)),
              );
            if (event.type === 'item-result') {
              completed++;
              setFetchQueue((prev) =>
                prev.map((q, i) =>
                  i === row.index
                    ? { ...q, status: 'done', songsFetched: data?.value?.songs_fetched }
                    : q,
                ),
              );
            }
            if (event.type === 'item-error') {
              failed++;
              setFetchQueue((prev) =>
                prev.map((q, i) =>
                  i === row.index
                    ? { ...q, status: 'error', error: data?.error || 'Fetch failed' }
                    : q,
                ),
              );
            }
          },
        });
        if (status === 'succeeded') {
          const final = await lyricWorkflowApi.get(job.id);
          const results =
            (
              final.job.result as {
                results?: Array<{
                  index: number;
                  status: 'done' | 'error';
                  value?: { songs_fetched?: number };
                  error?: string;
                }>;
              } | null
            )?.results || [];
          completed = results.filter((result) => result.status === 'done').length;
          failed = results.filter((result) => result.status === 'error').length;
          setFetchQueue((prev) =>
            prev.map((q, i) => {
              const index = pending.findIndex((row) => row.index === i);
              const result = results.find((r) => r.index === index);
              return result
                ? {
                    ...q,
                    status: result.status,
                    songsFetched: result.value?.songs_fetched,
                    error: result.error,
                  }
                : q;
            }),
          );
        } else {
          setFetchQueue((prev) =>
            prev.map((q) =>
              q.status === 'pending' || q.status === 'running'
                ? { ...q, status: 'error', error: `Workflow ${status}` }
                : q,
            ),
          );
          showToast?.(`Fetch workflow ${status}`);
        }
      }
    } catch (err) {
      failed += pending.length;
      setFetchQueue((prev) =>
        prev.map((q) =>
          q.status === 'pending' || q.status === 'running'
            ? {
                ...q,
                status: 'error',
                error: errorMessage(err) || t('lyricStudio.queue.fetchFailed', 'Fetch failed'),
              }
            : q,
        ),
      );
    } finally {
      fetchJobRef.current = null;
      setFetchRunning(false);
    }
    const parts = [];
    if (completed > 0)
      parts.push(t('lyricStudio.queue.fetched', '{{count}} fetched', { count: completed }));
    if (skipped > 0)
      parts.push(t('lyricStudio.queue.skipped', '{{count}} skipped', { count: skipped }));
    if (failed > 0)
      parts.push(t('lyricStudio.queue.failed', '{{count}} failed', { count: failed }));
    showToast?.(parts.join(', ') || t('lyricStudio.queue.complete', 'Queue complete'));
    onFetchComplete?.();
  };

  const stopFetchQueue = () => {
    if (token && fetchJobRef.current) void lyricWorkflowApi.cancel(fetchJobRef.current);
  };
  const clearFetchQueue = () => {
    if (!fetchRunning) setFetchQueue([]);
  };

  return {
    fetchInputMode,
    setFetchInputMode,
    pasteText,
    setPasteText,
    structuredRows,
    addStructuredRow,
    removeStructuredRow,
    updateStructuredRow,
    fetchMaxSongs,
    setFetchMaxSongs,
    fetchQueue,
    fetchRunning,
    parsedCount:
      fetchInputMode === 'paste'
        ? parseFetchEntries(pasteText).length
        : structuredRows.filter((r) => r.artist.trim().length > 0).length,
    startFetchQueue,
    stopFetchQueue,
    clearFetchQueue,
    fetchQueuePending: fetchQueue.filter((q) => q.status === 'pending').length,
    fetchQueueDone: fetchQueue.filter((q) => q.status === 'done').length,
    fetchQueueErrors: fetchQueue.filter((q) => q.status === 'error').length,
    fetchQueueSkipped: fetchQueue.filter((q) => q.status === 'skipped').length,
  };
}
