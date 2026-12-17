// useSongProject.ts — the Song Builder's project list and open project
//
// Owns the two reads (the project list and the open project), and the three
// writes that change which project is open: create, delete, and back to the
// list. Opening a project also resumes a section that was still rendering when
// it was closed, so `followSection` is handed in rather than imported.
//
// `refresh` reloads the open project through the query client, bypassing the
// cache, and is the 409 path: a section changed in another tab (or a candidate
// that is gone) is reloaded instead of overwritten.
//
// Extracted from SongBuilder.tsx.

import { useCallback, useMemo } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { getSessionEpoch } from '@/queries/keys';
import { projectsOptions, projectOptions } from '@/queries/studios/resources';
import { queryManager } from '@/queries/invalidation';
import { builderApi } from '@/services/api';
import { errorMessage } from '@/utils/format/errorMessage';
import type { BuilderProject } from '@/services/api';
import type { ProjectView, SongCache } from './useSongCache';

export interface NewProjectForm {
  title: string;
  style: string;
  bpm: number;
  keyScale: string;
  timeSignature: string;
}

export interface SongProjectOptions {
  token: string | null;
  sessionEpoch: number;
  cache: SongCache;
  loadView(projectId: string): Promise<ProjectView>;
  followSection(projectId: string, jobId: string): void;
  stopFollowing(): void;
  showToast(message: string): void;
}

export function useSongProject({
  token,
  sessionEpoch,
  cache,
  loadView,
  followSection,
  stopFollowing,
  showToast,
}: SongProjectOptions) {
  const { client, activeProjectId, projectIdRef, setProjects, setProject, setSections } = cache;

  const projectsQuery = useQuery({ ...projectsOptions(), enabled: !!token });
  const projects = projectsQuery.data?.projects ?? [];
  const projectQuery = useQuery({
    ...projectOptions(activeProjectId || ''),
    enabled: !!token && !!activeProjectId,
  });
  const project = projectQuery.data?.project ?? null;
  const sections = useMemo(() => projectQuery.data?.sections ?? [], [projectQuery.data]);

  // ── Project open / create / delete ──
  const openProject = useCallback(
    async (id: string) => {
      if (!token) return;
      projectIdRef.current = id;
      try {
        const { project: p, sections: secs } = await loadView(id);
        if (projectIdRef.current !== id) return;
        stopFollowing();
        projectIdRef.current = p.id;
        setProject(p);
        setSections(secs);
        // Reopened while a section was rendering: pick its job back up.
        const running = secs.find((s) => s.status === 'generating' && s.job_id);
        if (running?.job_id) followSection(p.id, running.job_id);
      } catch (e) {
        showToast(`Failed to open: ${errorMessage(e)}`);
      }
    },
    [followSection, loadView, projectIdRef, setProject, setSections, showToast, stopFollowing, token],
  );

  /** The new-project form, as the draft hook holds it. */
  const createMut = useMutation({
    mutationFn: (form: NewProjectForm) =>
      builderApi.createProject({
        title: form.title || 'Untitled Song',
        style: form.style,
        bpm: form.bpm || 0,
        keyScale: form.keyScale,
        timeSignature: form.timeSignature,
        variantCount: 4,
        sectionLength: 30,
      }),
    onSuccess: ({ project: p }) => {
      projectIdRef.current = p.id;
      setProject(p);
      setSections([]);
      setProjects((prev) => [p, ...prev]);
      void queryManager.invalidate(client, projectsOptions().queryKey);
    },
  });
  const createProject = (form: NewProjectForm) => {
    if (token) createMut.mutate(form);
  };

  // Persist a project field change (optimistic local update + background PATCH).
  // The snapshot comes from the cache, and both legs patch only the fields this
  // mutation attempted, so overlapping saves cannot undo each other's edits.
  const saveFieldsMut = useMutation({
    mutationFn: ({ id, patch }: { id: string; patch: Record<string, unknown> }) =>
      builderApi.updateProject(id, patch),
    onMutate: async ({ id, patch }) => {
      const key = projectOptions(id).queryKey;
      await client.cancelQueries({ queryKey: key });
      const cached = client.getQueryData<ProjectView>(key);
      const previous = cached?.project ?? null;
      const local: Partial<BuilderProject> = {};
      if ('style' in patch) local.style = patch.style as string;
      if ('bpm' in patch) local.bpm = patch.bpm as number;
      if ('keyScale' in patch) local.key_scale = patch.keyScale as string;
      if ('timeSignature' in patch) local.time_signature = patch.timeSignature as string;
      setProject((prev) => (prev ? { ...prev, ...local } : prev));
      return { id, previous, local };
    },
    onSuccess: ({ project: saved }, _vars, ctx) => {
      if (getSessionEpoch() !== sessionEpoch || !ctx) return;
      const key = projectOptions(ctx.id).queryKey;
      client.setQueryData<ProjectView>(key, (previous) => {
        if (!previous) return previous;
        // A newer snapshot (another successful save, or a section edit) wins.
        if (previous.project.revision > saved.revision) return previous;
        const next = { ...previous.project };
        for (const field of Object.keys(ctx.local) as (keyof BuilderProject)[]) {
          // Only accept the server's value while the UI still shows the value
          // this save optimistically wrote; a later edit stays put.
          if (next[field] === ctx.local[field]) {
            (next as Record<string, unknown>)[field] = saved[field];
          }
        }
        next.revision = Math.max(next.revision, saved.revision);
        return { ...previous, project: next };
      });
      void queryManager.invalidate(client, projectsOptions().queryKey);
    },
    onError: (_e, _vars, ctx) => {
      // The server refused the value — revert only the fields this attempt
      // wrote, and only if the user has not changed them since. The global
      // handler already toasted the failure.
      if (getSessionEpoch() !== sessionEpoch || !ctx?.previous) return;
      if (projectIdRef.current !== ctx.id) return; // switched projects: leave the cache alone
      const key = projectOptions(ctx.id).queryKey;
      client.setQueryData<ProjectView>(key, (current) => {
        if (!current) return current;
        const next = { ...current.project };
        for (const field of Object.keys(ctx.local) as (keyof BuilderProject)[]) {
          if (next[field] === ctx.local[field]) {
            (next as Record<string, unknown>)[field] = ctx.previous![field];
          }
        }
        return { ...current, project: next };
      });
    },
  });
  const saveFields = (patch: Record<string, unknown>) => {
    if (!project || !token) return;
    saveFieldsMut.mutate({ id: project.id, patch });
  };

  const deleteProjectMut = useMutation({
    mutationFn: (id: string) => builderApi.deleteProject(id),
    // Invalidate on both legs: a failed delete must not leave the list stale.
    onSuccess: () => {
      void queryManager.invalidate(client, projectsOptions().queryKey);
    },
    onError: () => {
      void queryManager.invalidate(client, projectsOptions().queryKey);
    },
  });
  const deleteProject = (id: string) => {
    if (token) deleteProjectMut.mutate(id);
  };

  const backToList = useCallback(() => {
    stopFollowing();
    projectIdRef.current = null;
    setProject(null);
    setSections([]);
    if (token) void queryManager.invalidate(client, projectsOptions().queryKey);
  }, [client, projectIdRef, setProject, setSections, stopFollowing, token]);

  const refresh = useCallback(async () => {
    const id = projectIdRef.current;
    if (!id || !token) return;
    const { project: p, sections: secs } = await loadView(id);
    if (projectIdRef.current === id) {
      setProject(p);
      setSections(secs);
    }
  }, [loadView, projectIdRef, setProject, setSections, token]);

  return {
    projects,
    projectsError: projectsQuery.error,
    projectError: projectQuery.error,
    project,
    sections,
    creating: createMut.isPending,
    saving: saveFieldsMut.isPending,
    saveFields,
    deleting: deleteProjectMut.isPending,
    deletingId: deleteProjectMut.isPending ? (deleteProjectMut.variables ?? null) : null,
    openProject,
    createProject,
    deleteProject,
    backToList,
    refresh,
  };
}
