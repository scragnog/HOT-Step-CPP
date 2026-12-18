// useLayerRender.ts — one lego render: submit the layer, follow it, and add the
// result to the stack — or pick up a render that was already running when the
// page closed.
//
// Split out of `StemBuilder.tsx`, which carried this beside its source state and
// its three columns. What it needs to know about the build comes in as
// arguments; what it owns is the job: its id, the submission key that stops a
// double submit, the active id for cancel, and the stage line.

import { useCallback, useEffect, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';

import {
  followStudioRender,
  submitStudioRender,
  type SourceRef,
} from '@/services/repaintLayerWorkflowApi';
import { studioWorkflowApi as workflowApi } from '@/queries/studios/workflows';
import { songsOptions } from '@/queries/studios/shared';
import { queryManager } from '@/queries/invalidation';
import { useBackendStore } from '@/stores/backendStore';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { notify } from '@/components/shared/feedback/Toast';
import { useLatest } from '@/hooks/useLatest';
import { readStringOrNull, removeKey, writeString } from '@/utils/storage/storageJson';
import { errorMessage } from '@/utils/format/errorMessage';
import { newId } from '@/utils/id';
import type { TrackName } from '../trackNames';
import type { LayerInfo } from '../LayerStack';

/** Where the running job id is remembered across a reload. */
const JOB_KEY = 'hs-sb-workflowJob';

export interface LayerRenderInput {
  token: string | null;
  sourceAudioUrl: string;
  sourceRef: SourceRef | null;
  selectedTrack: TrackName | null;
  buildModel: string;
  caption: string;
  /** Called with the finished layer, unless the source changed under the job. */
  onLayerComplete: (layer: LayerInfo) => void;
}

export function useLayerRender(input: LayerRenderInput) {
  const { token, sourceAudioUrl, sourceRef, selectedTrack, buildModel, caption, onLayerComplete } =
    input;
  const showToast = notify;
  const client = useQueryClient();
  const sourceUrlRef = useLatest(sourceAudioUrl);

  // A render left a resume marker in storage. Seeding the job state from it
  // lets the effect below only *follow* the job: it no longer needs a
  // synchronous setState when the page loads.
  const [resumedJobId] = useState<string | null>(() =>
    token ? readStringOrNull(JOB_KEY) : null,
  );
  const [isGenerating, setIsGenerating] = useState(resumedJobId !== null);
  const [genStage, setGenStage] = useState('');
  const [activeJobId, setActiveJobId] = useState<string | null>(resumedJobId);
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
        const captured = job.input as { source?: SourceRef; trackName?: string; caption?: string };
        const audioUrl = result.audio?.audioUrls?.[0];
        void queryManager.invalidate(client, songsOptions().queryKey);
        if (audioUrl && captured.source?.expectedUrl === sourceUrlRef.current) {
          onLayerComplete({
            trackName: captured.trackName || 'stem',
            caption: captured.caption || '',
            audioUrl,
            songId: result.audio?.songIds?.[0],
            timestamp: Date.now(),
          });
        }
        showToast('Layer complete!');
      })
      .catch((err) => {
        if (mounted) showToast(`Layer ${errorMessage(err)}`);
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
  }, [client, onLayerComplete, resumedJobId, showToast, sourceUrlRef, token]);

  const handleGenerate = useCallback(async () => {
    if (submissionKeyRef.current || readStringOrNull(JOB_KEY)) return;
    if (
      !token ||
      !sourceAudioUrl ||
      !sourceRef ||
      sourceRef.expectedUrl !== sourceAudioUrl ||
      !selectedTrack ||
      !buildModel
    ) {
      showToast('Select a source, track, and model');
      return;
    }
    // Captured now: a completion is only added to the stack if the source the
    // layer was built on is still the source on screen.
    const startedUrl = sourceAudioUrl;
    const key = newId();
    submissionKeyRef.current = key;
    setIsGenerating(true);
    setGenStage('Submitting...');
    let submittedJobId: string | null = null;
    try {
      const { job } = await submitStudioRender(
        'layer-render',
        {
          source: sourceRef,
          expectedBackend: useBackendStore.getState().activeBackendId,
          engineParams: useGlobalParamsStore.getState().getGlobalParams(),
          trackName: selectedTrack,
          buildModel,
          caption,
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
      showToast(`Building ${selectedTrack} layer...`);
      const result = await followStudioRender(job.id, (stage) => setGenStage(stage));
      const audio = result.audio || {};
      setGenStage('Complete!');
      void queryManager.invalidate(client, songsOptions().queryKey);
      const audioUrl = audio.audioUrls?.[0] || '';
      if (audioUrl && sourceUrlRef.current === startedUrl) {
        onLayerComplete({
          trackName: selectedTrack,
          caption,
          audioUrl,
          songId: audio.songIds?.[0],
          timestamp: Date.now(),
        });
      }
      showToast(`${selectedTrack} layer complete!`);
      setTimeout(() => setGenStage(''), 3000);
    } catch (err) {
      showToast(`Generation failed: ${errorMessage(err)}`);
      setGenStage('');
    } finally {
      if (submissionKeyRef.current === key) {
        submissionKeyRef.current = null;
        if (readStringOrNull(JOB_KEY) === submittedJobId) removeKey(JOB_KEY);
        setIsGenerating(false);
        setActiveJobId(null);
      }
    }
  }, [
    buildModel,
    caption,
    client,
    onLayerComplete,
    selectedTrack,
    showToast,
    sourceAudioUrl,
    sourceRef,
    sourceUrlRef,
    token,
  ]);

  const handleCancel = async () => {
    submissionKeyRef.current = null;
    if (activeJobId && token) {
      try {
        await workflowApi.cancel(activeJobId);
      } catch {
        /* ignore */
      }
    }
    removeKey(JOB_KEY);
    setIsGenerating(false);
    setActiveJobId(null);
    setGenStage('');
  };

  return { isGenerating, genStage, handleGenerate, handleCancel };
}
