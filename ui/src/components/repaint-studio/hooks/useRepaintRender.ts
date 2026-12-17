// useRepaintRender.ts — the repaint generation job: submit, follow, cancel, and
// pick up a render that was already running when the page closed.
//
// Split out of `RepaintStudio.tsx`, where it was two hundred lines between the
// source state and the layout. Everything it needs about *what* is being
// repainted comes in as arguments; what it owns is the job: its id, the
// submission key that stops a double submit, the queue row and the stage line.

import { useCallback, useEffect, useRef, useState } from 'react';

import { useAuth } from '@/context/AuthContext';
import { followStudioRender, submitStudioRender } from '@/services/repaintLayerWorkflowApi';
import { studioWorkflowApi as workflowApi } from '@/queries/studios/workflows';
import { useBackendStore } from '@/stores/backendStore';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import {
  addManualQueueItem,
  completeManualQueueItem,
  failManualQueueItem,
} from '@/stores/audioGenQueueStore';
import { notify } from '@/components/shared/feedback/Toast';
import { readStringOrNull, removeKey, writeString } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';
import { newId } from '@/utils/id';
import type { Song } from '@/types';

/** Where the running job id is remembered across a reload. */
const JOB_KEY = 'hs-repaint-workflowJob';

export interface RepaintRenderInput {
  sourceSong: Song | null;
  sourceAssetId: string;
  sourceAudioUrl: string;
  sourceName: string;
  regionStart: number;
  /** 0 means "to the end of the track". */
  regionEnd: number;
  duration: number;
  lyrics: string;
  styleCaption: string;
  repaintMode: string;
  crossfadeFrames: number;
}

export function useRepaintRender(input: RepaintRenderInput) {
  const { token } = useAuth();
  const showToast = notify;

  // A render left a resume marker in storage. Seeding the job state from it
  // lets the effect below only *follow* the job: it no longer needs a
  // synchronous setState when the page loads.
  const [resumedJobId] = useState<string | null>(() => (token ? readStringOrNull(JOB_KEY) : null));
  const [isGenerating, setIsGenerating] = useState(resumedJobId !== null);
  const [genStage, setGenStage] = useState('');
  const [activeJobId, setActiveJobId] = useState<string | null>(resumedJobId);
  const [queueItemId, setQueueItemId] = useState<string | null>(null);
  const submissionKeyRef = useRef<string | null>(null);

  useEffect(() => {
    const id = resumedJobId;
    if (!id || !token) return;
    let mounted = true;
    const observation = new AbortController();
    void followStudioRender(
      id,
      (stage) => {
        if (mounted) setGenStage(stage);
      },
      { signal: observation.signal },
    )
      .then(async (result) => {
        if (!mounted) return;
        const { job } = await workflowApi.get(id);
        if (!mounted) return;
        const captured = job.input as { sourceName?: string; styleCaption?: string };
        const qId = addManualQueueItem({
          title: captured.sourceName ? `${captured.sourceName} (Repaint)` : 'Repaint',
          artistName: '',
          caption: captured.styleCaption || '',
        });
        const audio = result.audio || {};
        completeManualQueueItem(qId, {
          audioUrl: audio.audioUrls?.[0] || '',
          songId: audio.songIds?.[0],
          masteredAudioUrl: audio.masteredAudioUrl,
          noAdapterAudioUrl: audio.noAdapterAudioUrl,
          audioDuration: audio.duration,
        });
        showToast('Repaint complete!');
      })
      .catch((err) => {
        if (mounted) showToast(`Repaint ${errorMessage(err)}`);
      })
      .finally(() => {
        if (mounted && readStringOrNull(JOB_KEY) === id) removeKey(JOB_KEY);
        if (mounted) {
          setIsGenerating(false);
          setActiveJobId(null);
        }
      });
    return () => {
      mounted = false;
      observation.abort();
    };
  }, [resumedJobId, showToast, token]);

  const {
    sourceSong,
    sourceAssetId,
    sourceAudioUrl,
    sourceName,
    regionStart,
    regionEnd,
    duration,
    lyrics,
    styleCaption,
    repaintMode,
    crossfadeFrames,
  } = input;

  const handleGenerate = useCallback(async () => {
    if (submissionKeyRef.current || readStringOrNull(JOB_KEY)) return;
    if (!token || !sourceAudioUrl) {
      showToast('Load source audio first');
      return;
    }
    const source = sourceSong?.id
      ? { kind: 'song' as const, id: String(sourceSong.id), expectedUrl: sourceAudioUrl }
      : sourceAssetId
        ? { kind: 'asset' as const, id: sourceAssetId, expectedUrl: sourceAudioUrl }
        : null;
    if (!source) {
      showToast('Select the source again to verify ownership');
      return;
    }
    const effEnd = regionEnd > 0 ? regionEnd : duration;
    if (effEnd <= regionStart) {
      showToast('Invalid region — end must be after start');
      return;
    }
    const key = newId();
    submissionKeyRef.current = key;
    setIsGenerating(true);
    let submittedJobId: string | null = null;
    try {
      const engineParams = useGlobalParamsStore.getState().getGlobalParams();
      const { job } = await submitStudioRender(
        'repaint-render',
        {
          source,
          expectedBackend: useBackendStore.getState().activeBackendId,
          engineParams,
          regionStart,
          regionEnd: effEnd,
          lyrics,
          styleCaption,
          sourceName,
          repaintMode: repaintMode as 'conservative' | 'balanced' | 'aggressive',
          crossfadeFrames,
        },
        key,
      );
      if (submissionKeyRef.current !== key) {
        await workflowApi.cancel(job.id);
        return;
      }
      setActiveJobId(job.id);
      submittedJobId = job.id;
      writeString(JOB_KEY, job.id);
      showToast('Repaint generation started!');
      const qId = addManualQueueItem({
        title: sourceName ? `${sourceName} (Repaint)` : 'Repaint',
        artistName: sourceSong?.artistName || '',
        caption: styleCaption || String(engineParams.style || ''),
      });
      setQueueItemId(qId);
      await followStudioRender(job.id, (stage) => setGenStage(stage))
        .then((result) => {
          setGenStage('Complete!');
          const audio = result.audio || {};
          completeManualQueueItem(qId, {
            audioUrl: audio.audioUrls?.[0] || '',
            songId: audio.songIds?.[0],
            masteredAudioUrl: audio.masteredAudioUrl,
            noAdapterAudioUrl: audio.noAdapterAudioUrl,
            audioDuration: audio.duration,
          });
          showToast('Repaint complete!');
        })
        .catch((err) => {
          failManualQueueItem(qId, errorMessage(err));
          showToast(`Failed: ${errorMessage(err)}`);
        });
    } catch (err) {
      showToast(`Generation failed: ${errorMessage(err)}`);
    } finally {
      if (submissionKeyRef.current === key) {
        submissionKeyRef.current = null;
        if (readStringOrNull(JOB_KEY) === submittedJobId) removeKey(JOB_KEY);
        setIsGenerating(false);
        setActiveJobId(null);
        setQueueItemId(null);
      }
    }
  }, [
    token,
    sourceAudioUrl,
    sourceSong,
    sourceAssetId,
    regionStart,
    regionEnd,
    duration,
    lyrics,
    styleCaption,
    sourceName,
    repaintMode,
    crossfadeFrames,
    showToast,
  ]);

  const handleCancel = async () => {
    submissionKeyRef.current = null;
    if (activeJobId && token) {
      try {
        await workflowApi.cancel(activeJobId);
      } catch {
        /* best-effort cleanup; nothing to report */
      }
    }
    removeKey(JOB_KEY);
    if (queueItemId) failManualQueueItem(queueItemId, 'Cancelled by user');
    setIsGenerating(false);
    setActiveJobId(null);
    setQueueItemId(null);
    setGenStage('');
  };

  // A region of zero length means "to the end", which only works once the
  // waveform has told us how long the track is.
  const canGenerate =
    !!sourceAudioUrl &&
    !isGenerating &&
    (regionEnd > regionStart || (regionEnd === 0 && duration > 0));

  return { isGenerating, genStage, canGenerate, handleGenerate, handleCancel };
}
