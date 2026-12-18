// useCoverCaptionLlm.ts — Cover Studio's caption seam: the caption the render
// is steered by, where it comes from, and the provider and model it runs with.
//
// Two sources feed the same field. When the source has a workflow document the
// node runs the waterfall (generations → profiles → LLM) behind one job; when it
// does not, the studio walks the same steps itself. Both report through the same
// two refs, so a source change cancels either by bumping the request counter.

import { useRef, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { lireekApi, type LyricsSet } from '@/services/lireekApi';
import { loadSelections, saveSelections } from '@/components/lyric-studio/write/providerSelectorModel';
import {
  coverWorkflowApi,
  waitForCoverJob,
  type CoverDraftResult,
} from '@/services/coverWorkflowApi';
import { ApiError } from '@/services/httpClient';
import { errorMessage } from '@/utils/format/errorMessage';
import { logWarn } from '@/utils/log';

interface CoverCaptionDeps {
  token: string | null;
  /** The workflow's cover document, when the source opened one. */
  coverDraftId: string;
  coverDraftRevision: number;
  setCoverDraftRevision: (revision: number) => void;
  /** The source the caption belongs to; a job for an older one is ignored. */
  sourceKey: string;
  sourceKeyRef: React.MutableRefObject<string>;
  sourceAssetId: string;
  /** Advanced mode captions the stem mix on the node, except backends that use the original recording. */
  advancedMode: boolean;
  useOriginalRecording: boolean;
  selectedArtistId: number | null;
  setArtistCaption: (caption: string) => void;
  toast: (message: string) => void;
}

export function useCoverCaptionLlm({
  token,
  coverDraftId,
  coverDraftRevision,
  setCoverDraftRevision,
  sourceKey,
  sourceKeyRef,
  sourceAssetId,
  advancedMode,
  useOriginalRecording,
  selectedArtistId,
  setArtistCaption,
  toast,
}: CoverCaptionDeps) {
  const [coverCaptionProvider, setCoverCaptionProvider] = useState(
    () => loadSelections().coverCaption.provider,
  );
  const [coverCaptionModel, setCoverCaptionModel] = useState(
    () => loadSelections().coverCaption.model,
  );
  // The background preset waterfall's caption leg; the manual regenerate is a
  // mutation — the button spins on either (see isGeneratingCaption below).
  const [bgCaptionPending, setBgCaptionPending] = useState(false);
  const captionRequestRef = useRef(0);
  const captionJobRef = useRef('');

  /** The node's caption job: it walks the waterfall and returns the text. */
  const resolveCaptionOnNode = async (artistId: number, force: boolean): Promise<string | null> => {
    if (!token || !coverDraftId || !coverDraftRevision) return null;
    const request = ++captionRequestRef.current;
    const key = sourceKey;
    const { provider, model } = loadSelections().coverCaption;
    const { job } = await coverWorkflowApi.caption(
      coverDraftId,
      coverDraftRevision,
      artistId,
      provider,
      model || '',
      force,
    );
    captionJobRef.current = job.id;
    try {
      const done = await waitForCoverJob(
        job.id,
        () => captionRequestRef.current !== request || sourceKeyRef.current !== key,
      );
      if (captionRequestRef.current !== request || sourceKeyRef.current !== key) return null;
      const result = done.result as CoverDraftResult;
      setCoverDraftRevision(result.revision);
      return result.caption || '';
    } finally {
      if (captionJobRef.current === job.id) captionJobRef.current = '';
    }
  };

  /** The caption waterfall for one artist: the node's job when there is a
   *  document to run it on, otherwise generations → profiles → LLM. */
  const fillCaption = async (
    artistId: number,
    lyricsSets: LyricsSet[],
    isCurrent: () => boolean,
  ) => {
    if (
      token &&
      sourceAssetId &&
      coverDraftId &&
      coverDraftRevision &&
      (!advancedMode || useOriginalRecording)
    ) {
      setBgCaptionPending(true);
      const pending = resolveCaptionOnNode(artistId, false);
      const request = captionRequestRef.current;
      void pending
        .then((caption) => {
          if (caption !== null) setArtistCaption(caption);
        })
        .catch((err) => logWarn('CoverStudio', 'Caption generation failed:', err))
        .finally(() => {
          if (captionRequestRef.current === request) setBgCaptionPending(false);
        });
      return;
    }
    await (async () => {
      let caption = '';
      // Step 1: Try generation captions
      for (const ls of lyricsSets) {
        try {
          const { generations } = await lireekApi.listGenerations(undefined, ls.id);
          const wc = generations.find((g) => g.caption?.trim());
          if (wc?.caption) {
            caption = wc.caption;
            break;
          }
        } catch {
          /* best-effort cleanup; nothing to report */
        }
      }
      // Step 2: Try profile style_caption
      if (!caption) {
        for (const ls of lyricsSets) {
          try {
            const profiles = await lireekApi.listProfiles(ls.id);
            for (const p of profiles.profiles) {
              const full = await lireekApi.getProfile(p.id);
              if (full.profile_data?.style_caption) {
                caption = full.profile_data.style_caption;
                break;
              }
            }
            if (caption) break;
          } catch {
            /* best-effort cleanup; nothing to report */
          }
        }
      }
      if (!isCurrent()) return;
      setArtistCaption(caption);
      // Step 3: On-demand LLM generation (async, non-blocking)
      if (!caption) {
        const sel = loadSelections();
        const { provider, model } = sel.coverCaption;
        if (provider) {
          setBgCaptionPending(true);
          lireekApi
            .generateCaption(artistId, { provider, model: model || undefined })
            .then((res) => {
              if (isCurrent() && res.caption) setArtistCaption(res.caption);
            })
            .catch((err) => logWarn('CoverStudio', 'Caption generation failed:', err))
            .finally(() => setBgCaptionPending(false));
        }
      }
    })();
  };

  const handleCoverProviderChange = (provider: string) => {
    setCoverCaptionProvider(provider);
    const sel = loadSelections();
    sel.coverCaption = { ...sel.coverCaption, provider };
    saveSelections(sel);
  };

  const handleCoverModelChange = (model: string) => {
    setCoverCaptionModel(model);
    const sel = loadSelections();
    sel.coverCaption = { ...sel.coverCaption, model };
    saveSelections(sel);
  };

  const captionMut = useMutation({
    mutationFn: async ({
      artistId,
      provider,
      model,
    }: {
      artistId: number;
      provider: string;
      model: string;
    }) => {
      if (
        token &&
        sourceAssetId &&
        coverDraftId &&
        coverDraftRevision &&
        (!advancedMode || useOriginalRecording)
      ) {
        return (await resolveCaptionOnNode(artistId, true)) || '';
      }
      const res = await lireekApi.generateCaption(artistId, {
        provider,
        model: model || undefined,
        force: true,
      });
      return res.caption;
    },
    onSuccess: (caption) => {
      if (caption) setArtistCaption(caption);
    },
    onError: (err) => {
      // Transport failures already toast via the global handler; surface only
      // domain errors (a failed caption job throws a plain Error).
      if (!(err instanceof ApiError)) toast(`Caption generation failed: ${errorMessage(err)}`);
    },
  });
  const isGeneratingCaption = bgCaptionPending || captionMut.isPending;

  const handleRegenerateCaption = () => {
    if (!selectedArtistId) return;
    const sel = loadSelections();
    const { provider, model } = sel.coverCaption;
    if (!provider) {
      toast('Select a Caption LLM provider first');
      return;
    }
    captionMut.mutate({ artistId: selectedArtistId, provider, model });
  };

  return {
    coverCaptionProvider,
    coverCaptionModel,
    captionRequestRef,
    captionJobRef,
    fillCaption,
    handleCoverProviderChange,
    handleCoverModelChange,
    isGeneratingCaption,
    handleRegenerateCaption,
  };
}
