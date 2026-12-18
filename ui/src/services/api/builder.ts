// builder.ts — Song Builder projects and section operations.
import type { Song } from '@/types';
import { apiClient, type ClientOptions, type ReadOptions } from '../httpClient';
import { del, get, patch, post } from './client';
import { normalizeSong, type SongWire } from './songs';

// ── Song Builder (Udio-style section-by-section generation) ──
export interface BuilderProject {
  id: string;
  user_id: string;
  title: string;
  style: string;
  bpm: number;
  key_scale: string;
  time_signature: string;
  vocal_language: string;
  section_length: number;
  variant_count: number;
  gen_params: string;
  created_at: string;
  updated_at: string;
  section_count?: number;
  /** Bumped by every edit; section edits send the one they were based on. */
  revision: number;
}

export type BuilderDirection = 'first' | 'append' | 'prepend';
type BuilderSectionStatus = 'pending' | 'generating' | 'ready' | 'chosen' | 'failed';

export interface BuilderSection {
  id: string;
  project_id: string;
  position: number;
  label: string;
  lyrics: string;
  direction: BuilderDirection;
  section_length: number;
  candidate_song_ids: string[];
  candidates: Song[];
  chosen: Song | null;
  chosen_song_id: string | null;
  job_id: string | null;
  status: BuilderSectionStatus;
  created_at: string;
  updated_at: string;
}

/** A section row before normalization: songs arrive as wire rows. */
type BuilderSectionWire = Omit<BuilderSection, 'candidates' | 'chosen'> & {
  candidates?: SongWire[];
  chosen?: SongWire | null;
};

type BuilderViewWire = { project: BuilderProject; sections: BuilderSectionWire[] };
type BuilderOpResult<T extends BuilderViewWire> = Omit<T, 'sections'> & {
  sections: BuilderSection[];
};

function normalizeSection(s: BuilderSectionWire): BuilderSection {
  return {
    ...s,
    candidate_song_ids: s.candidate_song_ids || [],
    candidates: (s.candidates || []).map(normalizeSong),
    chosen: s.chosen ? normalizeSong(s.chosen) : null,
  };
}

/** The composer's captured state for the next section; Node works out the
 *  geometry and the request (server/src/services/songBuilder/sectionOps.ts). */
export interface GenerateSectionInput {
  idempotencyKey: string;
  expectedRevision: number;
  /** The engine active when the user pressed Generate. */
  expectedBackend: string;
  direction: BuilderDirection;
  label: string;
  lyrics: string;
  length: { bars: number } | { seconds: number };
  overlap: number;
  clipPoint: number | null;
  seedSectionId: string | null;
  seedStrength: number;
  previewMastering: boolean;
  coResident: boolean;
  headDuration?: number;
  engineParams: Record<string, unknown>;
}

/** Section operations throw ApiError, so a stale revision (409 with
 *  currentRevision) can be told apart and the project reloaded. */
async function builderOp<T extends BuilderViewWire>(
  path: string,
  method: 'POST' | 'PATCH' | 'DELETE',
  body?: unknown,
  opts?: ClientOptions,
): Promise<BuilderOpResult<T>> {
  const data = await apiClient.request<T>(method, `/builder${path}`, body, opts);
  return { ...data, sections: data.sections.map(normalizeSection) } as BuilderOpResult<T>;
}

export const builderApi = {
  listProjects: (opts?: ReadOptions) =>
    get<{ projects: BuilderProject[] }>('/builder/projects', opts),
  getProject: async (id: string, opts?: ReadOptions) => {
    const data = await get<BuilderViewWire>(`/builder/projects/${id}`, opts);
    return { project: data.project, sections: data.sections.map(normalizeSection) };
  },
  createProject: (
    body: Partial<BuilderProject> & {
      keyScale?: string;
      timeSignature?: string;
      vocalLanguage?: string;
      sectionLength?: number;
      variantCount?: number;
      genParams?: unknown;
    },
  ) => post<{ project: BuilderProject; sections: BuilderSection[] }>('/builder/projects', body),
  updateProject: async (id: string, body: Record<string, unknown>) => {
    const data = await patch<BuilderViewWire>(`/builder/projects/${id}`, body);
    return { project: data.project, sections: data.sections.map(normalizeSection) };
  },
  deleteProject: (id: string) => del<{ ok: boolean }>(`/builder/projects/${id}`),

  /** Start the next section; follow `jobId` with followJob. The section ops
   *  take ClientOptions because SongBuilder displays their failures itself
   *  (409 → reload, everything else a prefixed line) and passes { silent: true }. */
  generateSection: (projectId: string, body: GenerateSectionInput, opts?: ClientOptions) =>
    builderOp<BuilderViewWire & { jobId: string; sectionId: string }>(
      `/projects/${projectId}/sections/generate`,
      'POST',
      body,
      opts,
    ),
  chooseCandidate: (
    sectionId: string,
    songId: string,
    expectedRevision: number,
    opts?: ClientOptions,
  ) =>
    builderOp<BuilderViewWire>(
      `/sections/${sectionId}/choose`,
      'POST',
      { songId, expectedRevision },
      opts,
    ),
  stopSection: (sectionId: string, expectedRevision: number, opts?: ClientOptions) =>
    builderOp<BuilderViewWire>(`/sections/${sectionId}/stop`, 'POST', { expectedRevision }, opts),
  editSection: (
    sectionId: string,
    edit: { label?: string; lyrics?: string },
    expectedRevision: number,
    opts?: ClientOptions,
  ) =>
    builderOp<BuilderViewWire>(
      `/sections/${sectionId}`,
      'PATCH',
      { ...edit, expectedRevision },
      opts,
    ),
  deleteSection: (sectionId: string, expectedRevision: number, opts?: ClientOptions) =>
    builderOp<BuilderViewWire>(
      `/sections/${sectionId}?expectedRevision=${expectedRevision}`,
      'DELETE',
      undefined,
      opts,
    ),
};
