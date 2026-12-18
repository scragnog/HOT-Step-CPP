// useInstaPreview.ts — the two-step path: preview first, then approve.
//
// Lyrics + AI and Lyrics both go through a revisioned server document: the
// preview job resolves metadata and lyrics, the user edits them on screen, and
// the render is a separate approval against that document's exact revision.
// Instrumental and preview-off skip all of it and submit directly.
//
// Split out of `InstaGenPanel.tsx` along with the reconnect recovery: if the tab
// reloads mid-preview, the document id in local storage is replayed here and the
// server document stays authoritative, including edits made by another client.

import { useCallback, useState } from 'react';
import { useAsyncEffect } from '@/hooks/useAsyncEffect';

import {
  instaWorkflowApi,
  followJob,
  type InstaWorkflowInput,
  type InspireResult,
} from '@/services/inspireApi';
import { addManualQueueItem } from '@/stores/audioGenQueueStore';
import { errorMessage } from '@/utils/format/errorMessage';
import { readStringOrNull, removeKey, writeJson, writeString } from '@/utils/storage/storageJson';

export type InstaPhase = 'input' | 'inspiring' | 'preview' | 'generating';
export type LyricMode = 'instrumental' | 'lyrics' | 'lyrics-ai';

/** Where the pending preview document id is remembered across a reload. */
const DOCUMENT_KEY = 'hs-instagen-preview-document';

export interface InstaPreviewDeps {
  token: string | null;
  canSubmit: boolean;
  captureInput: () => InstaWorkflowInput;
  trackRender: (jobId: string, queueId: string, token: string) => Promise<void>;
  lyricMode: LyricMode;
  vocalLanguage: string;
  /** MM3 and YuE2 have no duration input; a carried-over estimate would be ignored. */
  isAutoDurationRender: () => boolean;
  /** The panel's own error line; the two-step failures land there. */
  setError: (message: string) => void;
  onNavigate?: (view: string) => void;
}

export function useInstaPreview(deps: InstaPreviewDeps) {
  const {
    token,
    canSubmit,
    captureInput,
    trackRender,
    lyricMode,
    vocalLanguage,
    isAutoDurationRender,
    setError,
    onNavigate,
  } = deps;

  const [phase, setPhase] = useState<InstaPhase>('input');
  const [inspireResult, setInspireResult] = useState<InspireResult | null>(null);
  const [editedLyrics, setEditedLyrics] = useState('');
  const [editedCaption, setEditedCaption] = useState('');
  const [inspireProgress, setInspireProgress] = useState('');
  const [activePreviewJob, setActivePreviewJob] = useState<string | null>(null);
  const [previewDocument, setPreviewDocument] = useState<{
    id: string;
    revision: number;
    lyrics: string;
    caption: string;
  } | null>(null);

  // Recover a saved preview after a browser reconnect. The server document
  // remains authoritative, including edits made by another client.
  useAsyncEffect(
    useCallback(
      async (signal) => {
        if (!token) return;
        const id = readStringOrNull(DOCUMENT_KEY);
        if (!id) return;
        try {
          const { document } = await instaWorkflowApi.getDocument(id);
          if (signal.aborted || document.kind !== 'insta-preview') return;
          const data = document.data as {
            result: InspireResult;
            edits: { lyrics: string; caption: string };
          };
          setPreviewDocument({
            id,
            revision: document.revision,
            lyrics: data.edits.lyrics,
            caption: data.edits.caption,
          });
          setInspireResult(data.result);
          setEditedLyrics(data.edits.lyrics);
          setEditedCaption(data.edits.caption);
          setPhase('preview');
        } catch {
          if (!signal.aborted) removeKey(DOCUMENT_KEY);
        }
      },
      [token],
    ),
  );

  // Preview only resolves metadata and creates a revisioned document. The
  // render is a separate approval against that document's exact revision.
  const handleInspire = useCallback(async () => {
    if (!canSubmit || !token) return;
    setError('');
    setPhase('inspiring');
    setInspireProgress('Starting...');
    try {
      const { job } = await instaWorkflowApi.preview(captureInput());
      setActivePreviewJob(job.id);
      await followJob(job.id, {
        onEvent: (event) => {
          if (event.type === 'stage')
            setInspireProgress((event.data as { stage?: string } | null)?.stage || 'Working...');
        },
      });
      const { job: finished } = await instaWorkflowApi.get(job.id);
      if (finished.status !== 'succeeded')
        throw new Error(finished.error || `Preview ${finished.status}`);
      const output = finished.result as {
        documentId: string;
        revision: number;
        result: InspireResult;
      };
      writeString(DOCUMENT_KEY, output.documentId);
      setPreviewDocument({
        id: output.documentId,
        revision: output.revision,
        lyrics: output.result.lyrics,
        caption: output.result.caption,
      });
      setInspireResult(output.result);
      setEditedLyrics(output.result.lyrics);
      setEditedCaption(output.result.caption);
      setPhase('preview');
    } catch (err) {
      setError(errorMessage(err) || 'Preview failed');
      setPhase('input');
    } finally {
      setActivePreviewJob(null);
    }
  }, [canSubmit, captureInput, setError, token]);

  const handleGenerateFromPreview = useCallback(async () => {
    if (!inspireResult || !previewDocument || !token) return;
    setError('');
    setPhase('generating');
    try {
      let revision = previewDocument.revision;
      if (editedLyrics !== previewDocument.lyrics || editedCaption !== previewDocument.caption) {
        const current = await instaWorkflowApi.getDocument(previewDocument.id);
        if (current.document.revision !== revision)
          throw new Error('Preview changed elsewhere; reopen it before generating');
        // Silent: this handler owns the failure display (the panel's error line),
        // so a transport toast would be a second copy of the same error.
        const { document } = await instaWorkflowApi.updateDocument(
          previewDocument.id,
          revision,
          {
            ...current.document.data,
            edits: { lyrics: editedLyrics, caption: editedCaption },
          },
          { silent: true },
        );
        revision = document.revision;
      }
      const { job } = await instaWorkflowApi.approve(previewDocument.id, revision);
      const queueId = addManualQueueItem({
        title: inspireResult.title || editedCaption || 'Auto-Gen',
        caption: editedCaption,
      });
      void trackRender(job.id, queueId, token);
      removeKey(DOCUMENT_KEY);
      setPhase('input');
      setInspireResult(null);
      setPreviewDocument(null);
    } catch (err) {
      setError(errorMessage(err) || 'Approval failed');
      setPhase('preview');
    }
  }, [editedCaption, editedLyrics, inspireResult, previewDocument, setError, token, trackRender]);

  // ── Refine in Custom-Gen — write preview data to CreatePanel's persisted state ──
  const handleRefineInCustomGen = useCallback(() => {
    if (!inspireResult) return;
    const writes: [string, unknown][] = [
      ['hs-caption', editedCaption],
      ['hs-lyrics', editedLyrics],
      ['hs-instrumental', lyricMode === 'instrumental'],
    ];
    if (inspireResult.bpm) writes.push(['hs-bpm', inspireResult.bpm]);
    // Not in MM3 mode: the Create panel hides its duration control there, so
    // writing one would leave a number in a box nobody can see or clear.
    if (inspireResult.duration && !isAutoDurationRender())
      writes.push(['hs-duration', inspireResult.duration]);
    if (inspireResult.keyScale) writes.push(['hs-keyScale', inspireResult.keyScale]);
    if (inspireResult.timeSignature)
      writes.push(['hs-timeSignature', inspireResult.timeSignature]);
    if (vocalLanguage) writes.push(['hs-vocalLanguage', vocalLanguage]);
    if (inspireResult.title) writes.push(['hs-title', inspireResult.title]);

    for (const [key, value] of writes) {
      try {
        writeJson(key, value);
      } catch {
        /* ignore storage errors */
      }
    }

    removeKey(DOCUMENT_KEY);
    setPhase('input');
    setInspireResult(null);
    onNavigate?.('create');
  }, [
    editedCaption,
    editedLyrics,
    inspireResult,
    isAutoDurationRender,
    lyricMode,
    onNavigate,
    vocalLanguage,
  ]);

  // ── Back to input from preview ──
  const handleBack = useCallback(() => {
    removeKey(DOCUMENT_KEY);
    setPhase('input');
  }, []);

  return {
    phase,
    setPhase,
    inspireResult,
    editedLyrics,
    setEditedLyrics,
    editedCaption,
    setEditedCaption,
    inspireProgress,
    activePreviewJob,
    handleInspire,
    handleGenerateFromPreview,
    handleRefineInCustomGen,
    handleBack,
  };
}
