// useSongCache.ts — the only writer of the builder's Query snapshots
//
// The studio keeps project snapshots in Query, never in component state, so
// every mutation, poll and section op writes them back through these writers.
// Each one stamps the session epoch first: a response that arrives after a
// sign-out must not resurrect a snapshot from the signed-out session.
//
// Functional edits read the live cache rather than the render's `project`,
// because two quick edits (or a save landing between them) must compose, and a
// stale render must not resurrect an older snapshot. That is also why the open
// project's id lives in a ref here: async callbacks read the ref, never a
// render's `project`, which is stale (or null, right after opening from the
// list) by the time they run.
//
// Extracted from SongBuilder.tsx.

import { useCallback, useRef, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { getSessionEpoch } from '@/queries/keys';
import { projectOptions, projectsOptions } from '@/queries/studios/resources';
import type { BuilderProject, BuilderSection } from '@/services/api';

/** What the project query holds: the project row plus its section rows. */
export interface ProjectView {
  project: BuilderProject;
  sections: BuilderSection[];
}

export type SongCache = ReturnType<typeof useSongCache>;

export function useSongCache(sessionEpoch: number) {
  const client = useQueryClient();
  // Drives the project query; null means the list is showing.
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const projectIdRef = useRef<string | null>(null);

  const setProjects = (update: (previous: BuilderProject[]) => BuilderProject[]) => {
    if (getSessionEpoch() !== sessionEpoch) return;
    client.setQueryData(
      projectsOptions().queryKey,
      (previous: { projects: BuilderProject[] } | undefined) => ({
        projects: update(previous?.projects ?? []),
      }),
    );
  };

  const setProject = useCallback(
    (
      value: BuilderProject | null | ((previous: BuilderProject | null) => BuilderProject | null),
    ) => {
      if (getSessionEpoch() !== sessionEpoch) return;
      if (typeof value === 'function') {
        const id = projectIdRef.current;
        if (!id) return;
        setActiveProjectId(id);
        client.setQueryData(projectOptions(id).queryKey, (previous: ProjectView | undefined) => {
          if (!previous) return previous;
          const next = value(previous.project);
          return next ? { ...previous, project: next } : previous;
        });
        return;
      }
      setActiveProjectId(value?.id ?? null);
      if (value)
        client.setQueryData(
          projectOptions(value.id).queryKey,
          (previous: ProjectView | undefined) => ({
            project: value,
            sections: previous?.sections ?? [],
          }),
        );
    },
    [client, sessionEpoch],
  );

  const setSections = useCallback(
    (next: BuilderSection[]) => {
      if (getSessionEpoch() !== sessionEpoch) return;
      const id = projectIdRef.current;
      if (id)
        client.setQueryData(
          projectOptions(id).queryKey,
          (previous: ProjectView | undefined) => previous && { ...previous, sections: next },
        );
    },
    [client, sessionEpoch],
  );

  /** Write a server view into the cache, unless the user moved on meanwhile. */
  const applyView = useCallback(
    (v: ProjectView) => {
      if (projectIdRef.current !== v.project.id) return; // the user moved on
      setProject(v.project);
      setSections(v.sections);
    },
    [setProject, setSections],
  );

  return {
    client,
    activeProjectId,
    projectIdRef,
    setProjects,
    setProject,
    setSections,
    applyView,
  };
}
