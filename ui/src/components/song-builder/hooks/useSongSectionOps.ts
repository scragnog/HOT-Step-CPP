// useSongSectionOps.ts — the Song Builder's four section operations and the
// per-section lyric editor
//
// Choose / delete / stop / edit all go through one mutation so the 409 rule is
// written once: a section changed in another tab (or a candidate that is no
// longer there) reloads the project rather than overwriting it. The calls are
// silent — this mutation owns the failure display, so a transport toast would
// be a second copy of the same error.
//
// Extracted from SongBuilder.tsx.

import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { builderApi } from '@/services/api';
import type { BuilderProject, BuilderSection } from '@/services/api';
import type { Song } from '@/types';
import { ApiError, HttpStatus } from '@/services/apiError';
import { errorMessage } from '@/utils/format/errorMessage';
import type { ProjectView } from './useSongCache';

export interface SectionOpsOptions {
  token: string | null;
  project: BuilderProject | null;
  /** The section being generated/auditioned, if any. */
  activeSectionId: string | null;
  applyView(view: ProjectView): void;
  refresh(): Promise<void>;
  showToast(message: string): void;
  stopFollowing(): void;
  /** A variant was picked: the composer defaults to appending the next section. */
  onChosen(): void;
}

export function useSongSectionOps({
  token,
  project,
  activeSectionId,
  applyView,
  refresh,
  showToast,
  stopFollowing,
  onChosen,
}: SectionOpsOptions) {
  // Per-section lyric editing (correct the sheet fed forward when the DiT
  // alters lines).
  const [editingSectionId, setEditingSectionId] = useState<string | null>(null);
  const [editLyrics, setEditLyrics] = useState('');
  const [editLabel, setEditLabel] = useState('');

  /** Shared by the ops below. A 409 (changed in another tab, or a candidate
   *  that is no longer there) reloads the project rather than overwriting it.
   *  Each call site supplies its own onSuccess (applyView + side effect). */
  const sectionOpMut = useMutation({
    mutationFn: ({
      op,
    }: {
      op: () => Promise<ProjectView>;
      what: string;
    }) => op(),
    onError: async (e: unknown, { what }) => {
      if (e instanceof ApiError && e.status === HttpStatus.conflict) {
        showToast(`${errorMessage(e)} Reloaded.`);
        await refresh().catch(() => {});
      } else showToast(`${what}: ${errorMessage(e)}`);
    },
  });

  // The server stops the section's remaining variants and fills the project's
  // auto BPM/key from the pick, so later sections inherit a real tempo.
  const chooseVariant = (sectionId: string, song: Song) => {
    if (!token || !project) return;
    if (sectionId === activeSectionId) stopFollowing();
    sectionOpMut.mutate(
      {
        op: () => builderApi.chooseCandidate(sectionId, song.id, project.revision, { silent: true }),
        what: 'Could not select',
      },
      {
        onSuccess: (v) => {
          applyView(v);
          onChosen();
        },
      },
    );
  };

  const deleteSection = (sectionId: string) => {
    if (!token || !project) return;
    // Deleting the section mid-generation stops its renders too (server side).
    if (sectionId === activeSectionId) stopFollowing();
    sectionOpMut.mutate(
      {
        op: () => builderApi.deleteSection(sectionId, project.revision, { silent: true }),
        what: 'Delete failed',
      },
      { onSuccess: (v) => applyView(v) },
    );
  };

  // Stop the remaining variants but keep the options that already finished,
  // finalizing the section so the user can pick from what arrived.
  const stopGenerating = (sectionId: string) => {
    if (!token || !project) return;
    stopFollowing();
    sectionOpMut.mutate(
      {
        op: () => builderApi.stopSection(sectionId, project.revision, { silent: true }),
        what: 'Stop failed',
      },
      { onSuccess: (v) => applyView(v) },
    );
  };

  const openLyricEditor = (s: BuilderSection) => {
    setEditingSectionId(s.id);
    setEditLabel(s.label || '');
    setEditLyrics(s.lyrics || '');
  };

  const closeLyricEditor = () => setEditingSectionId(null);

  const saveLyricEdit = () => {
    if (!token || !project || !editingSectionId) return;
    sectionOpMut.mutate(
      {
        op: () =>
          builderApi.editSection(
            editingSectionId,
            { label: editLabel, lyrics: editLyrics },
            project.revision,
            { silent: true },
          ),
        what: 'Save failed',
      },
      {
        onSuccess: (v) => {
          applyView(v);
          setEditingSectionId(null);
        },
      },
    );
  };

  return {
    chooseVariant,
    deleteSection,
    stopGenerating,
    editingSectionId,
    editLabel,
    setEditLabel,
    editLyrics,
    setEditLyrics,
    openLyricEditor,
    closeLyricEditor,
    saveLyricEdit,
  };
}
