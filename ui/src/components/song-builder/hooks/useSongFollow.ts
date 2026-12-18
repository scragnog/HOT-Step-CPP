// useSongFollow.ts — follow the section job the studio is waiting on
//
// Each variant event reloads the project, so the candidates appear as they
// land. The reload is guarded by the cache's `projectIdRef`, so a user who
// moved to another project never sees this job's results.
//
// One follow at a time: starting a second aborts the first, and the unmount
// cleanup aborts whatever is left so a closed studio leaves no poll behind.
//
// Extracted from SongBuilder.tsx.

import { useCallback, useEffect, useRef, useState } from 'react';
import { errorMessage } from '@/utils/format/errorMessage';
import { followSection as followSectionJob } from '../followSection';
import type { ProjectView, SongCache } from './useSongCache';

export interface SongFollowOptions {
  token: string | null;
  loadView(projectId: string): Promise<ProjectView>;
  cache: SongCache;
  showToast(message: string): void;
}

export function useSongFollow({ token, loadView, cache, showToast }: SongFollowOptions) {
  const { setProject, setSections, projectIdRef } = cache;
  // Generation tracking for the section job being followed (its renders run on
  // the server either way).
  const [isGenerating, setIsGenerating] = useState(false);
  const [genProgress, setGenProgress] = useState(0);
  const [genStage, setGenStage] = useState('');
  const followRef = useRef<AbortController | null>(null);

  const followSection = useCallback(
    (projectId: string, jobId: string) => {
      if (!token) return;
      followRef.current?.abort();
      const ctl = new AbortController();
      followRef.current = ctl;
      setIsGenerating(true);
      void followSectionJob(
        projectId,
        jobId,
        {
          load: loadView,
          isCurrent: (id) => projectIdRef.current === id,
          onView: (v) => {
            setProject(v.project);
            setSections(v.sections);
          },
          onProgress: ({ finished, landed, total }) => {
            setGenProgress(Math.round((finished / total) * 100));
            setGenStage(`Generated ${landed} of ${total}…`);
          },
          onEnd: (status, landed) => {
            followRef.current = null;
            setIsGenerating(false);
            setGenProgress(0);
            setGenStage(landed ? 'Pick a variant' : '');
            if (status === 'succeeded' && !landed) showToast('All variants failed');
            else if (status === 'interrupted')
              showToast(
                'The server restarted during this section; keep what landed or generate again',
              );
          },
          onError: (e) => {
            followRef.current = null;
            setIsGenerating(false);
            showToast(`Lost the section job: ${errorMessage(e)}`);
          },
        },
        ctl.signal,
      );
    },
    [loadView, projectIdRef, setProject, setSections, showToast, token],
  );

  const stopFollowing = useCallback(() => {
    followRef.current?.abort();
    followRef.current = null;
    setIsGenerating(false);
    setGenProgress(0);
    setGenStage('');
  }, []);

  useEffect(() => () => followRef.current?.abort(), []);

  return {
    followSection,
    stopFollowing,
    isGenerating,
    genProgress,
    genStage,
    setIsGenerating,
    setGenProgress,
    setGenStage,
  };
}
