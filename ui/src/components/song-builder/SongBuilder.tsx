import { projectOptions } from '@/queries/studios/resources';
// SongBuilder.tsx — Udio-style section-by-section song assembly
//
// Build a song one section at a time. Each section generates N candidate
// variants via the normal generate pipeline (text2music for the first section,
// outpaint-repaint extending the previously chosen variant for every section
// after). The user auditions the variants, picks one, and that pick becomes the
// source for the next section. Sections can also be prepended (e.g. add an intro
// in front of an already-built verse).
//
// The engine already does all the heavy lifting via task_type:'repaint' with an
// out-of-bounds region (negative start = prepend, end > duration = append). This
// studio is the orchestration layer + bookkeeping (builder_projects/sections).
//
// The studio is now rendering plus wiring: the draft lives in
// `useSongBuilderDraft`, the cache writers in `hooks/useSongCache`, the section
// job poll in `hooks/useSongFollow`, the list and open project in
// `hooks/useSongProject`, the four section operations in
// `hooks/useSongSectionOps`, and the generate request in
// `hooks/useSectionGenerate`.

import React, { useCallback, useMemo } from 'react';
import { notify } from '@/components/shared/feedback/Toast';
import { ChevronLeft, Layers } from 'lucide-react';
import { useAuth } from '@/context/AuthContext';
import type { BuilderSection } from '@/services/api';
import { useSongBuilderDraft } from './useSongBuilderDraft';
import { secondsToBars } from './model/sectionLength';
import { useSongCache } from './hooks/useSongCache';
import { useSongFollow } from './hooks/useSongFollow';
import { useSongProject } from './hooks/useSongProject';
import { useSongSectionOps } from './hooks/useSongSectionOps';
import { useSectionGenerate } from './hooks/useSectionGenerate';
import { useSongView } from './hooks/useSongView';
import { AuditionPanel } from './parts/AuditionPanel';
import { ComposerPanel } from './parts/ComposerPanel';
import { LyricSheetEditor } from './parts/LyricSheetEditor';
import { ProjectList } from './parts/ProjectList';
import { SongSettings } from './parts/SongSettings';
import { TimelineStrip } from './parts/TimelineStrip';
import {
  play,
  playFromList,
  togglePlay,
  usePlaybackSelector,
  songToTrack,
} from '@/stores/playbackStore';
import type { Song } from '@/types';
import { plural } from '@/utils/format/plural';
import { isPresent } from '@/utils/guards';

export const SongBuilder: React.FC = () => {
  const { token, sessionEpoch } = useAuth();
  void sessionEpoch;
  const showToast = notify;

  // Which project is open, and every write to its Query snapshot.
  const cache = useSongCache(sessionEpoch);
  const { client, setProject } = cache;

  // Previews route through the global play bar (full scrub/transport for free).
  const playingTrackId = usePlaybackSelector((s) => s.currentTrack?.id ?? null);
  const isPlaying = usePlaybackSelector((s) => s.isPlaying);
  const playheadTime = usePlaybackSelector((s) => s.currentTime);
  const playbarDuration = usePlaybackSelector((s) => s.duration);

  // Play a song in the global bar within a navigable list; clicking the already-
  // playing track toggles pause. Returns nothing — state lives in the play store.
  const playSong = useCallback(
    (song: Song | null, list: (Song | null)[]) => {
      if (!song) return;
      if (playingTrackId === song.id) {
        togglePlay();
        return;
      }
      const tracks = list.filter(isPresent).map((s) => songToTrack(s as Song));
      playFromList(songToTrack(song), tracks, 'direct');
    },
    [playingTrackId],
  );

  // The project query's fetch, bypassing the cache (the 409 reload path).
  const loadView = useCallback(
    async (projectId: string) => {
      const options = projectOptions(projectId);
      await client.cancelQueries({ queryKey: options.queryKey });
      return client.query(options);
    },
    [client],
  );

  const follow = useSongFollow({ token, loadView, cache, showToast });
  const {
    projects,
    projectsError,
    projectError,
    project,
    sections,
    creating,
    saving: savingFields,
    saveFields,
    deleting,
    deletingId,
    openProject,
    createProject,
    deleteProject,
    backToList,
    refresh,
  } = useSongProject({
    token,
    sessionEpoch,
    cache,
    loadView,
    followSection: follow.followSection,
    stopFollowing: follow.stopFollowing,
    showToast,
  });
  const { isGenerating, genProgress, genStage } = follow;

  // ── Derived: head (current full canvas) + the section being auditioned ──
  const { head, headSong, effHeadDuration, activeSection, timeline } = useSongView({
    sections,
    playingTrackId,
    playbarDuration,
  });

  // ── Section length: bars ↔ seconds ──
  const beatsPerBar = useMemo(
    () => parseInt((project?.time_signature || '').split('/')[0], 10) || 4,
    [project?.time_signature],
  );
  const bpm = project?.bpm || 0;

  // The composer draft: the new-project form and the section being built, plus
  // the values derived from them (lyric sheet, bars/seconds estimate). The hook
  // owns the draft, and it re-seeds the form and fixes the direction during
  // render when the open project or the head changes. The composer part reads
  // the whole object; the studio destructures what its own markup and handlers
  // need.
  const draft = useSongBuilderDraft({
    bpm,
    beatsPerBar,
    headId: head?.id ?? null,
    hasHeadSong: !!headSong,
    timeline,
    projectId: project?.id ?? null,
    projectStyle: project?.style ?? '',
  });
  const {
    newTitle,
    setNewTitle,
    newStyle,
    setNewStyle,
    newBpm,
    setNewBpm,
    newKey,
    setNewKey,
    newTimeSig,
    setNewTimeSig,
    lengthMode,
    nextBars,
    direction,
    nextLabel,
    nextLyrics,
    transitionOverlap,
    clipPoint,
    seedSectionId,
    seedStrength,
    previewMastering,
    nextLength,
    setDirection,
    setNextLabel,
    setNextLyrics,
  } = draft;

  const ops = useSongSectionOps({
    token,
    project,
    activeSectionId: activeSection?.id ?? null,
    applyView: cache.applyView,
    refresh,
    showToast,
    stopFollowing: follow.stopFollowing,
    onChosen: () => {
      // Advance composer: default to appending the next section.
      setDirection('append');
      setNextLabel('Verse');
      setNextLyrics('');
    },
  });

  const { generate } = useSectionGenerate({
    token,
    project,
    headSong,
    headDuration: effHeadDuration,
    bpm,
    composer: {
      direction,
      label: nextLabel,
      lyrics: nextLyrics,
      lengthMode,
      bars: nextBars,
      seconds: nextLength,
      overlap: transitionOverlap,
      clipPoint,
      seedSectionId,
      seedStrength,
      previewMastering,
    },
    applyView: cache.applyView,
    followSection: follow.followSection,
    refresh,
    showToast,
    setGenerating: follow.setIsGenerating,
    setProgress: follow.setGenProgress,
    setStage: follow.setGenStage,
  });

  // The composer's Cancel: the same as Stop on the section being generated.
  const cancelGen = () => {
    if (activeSection?.status === 'generating') ops.stopGenerating(activeSection.id);
    else follow.stopFollowing();
  };

  // Persist a project field change (optimistic local update + background PATCH).
  const saveProjectFields = (patch: Record<string, unknown>) => {
    if (!project || !token) return;
    saveFields(patch);
  };

  // Per-section length label: bars (recovered from the stored section_length +
  // current BPM) so the user can match a previous section's bar count, plus the
  // seconds. Falls back to seconds when there's no BPM to convert against.
  const sectionLenLabel = useCallback(
    (s: BuilderSection) => {
      const secs = s.section_length || 0;
      if (bpm > 0 && secs > 0) {
        const bars = secondsToBars(secs, beatsPerBar, bpm);
        return `${bars} ${plural(bars, 'bar')} · ${Math.round(secs)}s`;
      }
      return secs > 0 ? `${Math.round(secs)}s` : `${Math.round(Number(s.chosen?.duration) || 0)}s`;
    },
    [bpm, beatsPerBar],
  );

  // ── Render: project list (no project open) ──
  if (!project) {
    return (
      <ProjectList
        form={{
          title: newTitle,
          style: newStyle,
          bpm: newBpm,
          keyScale: newKey,
          timeSignature: newTimeSig,
        }}
        onChangeForm={{
          title: setNewTitle,
          style: setNewStyle,
          bpm: setNewBpm,
          keyScale: setNewKey,
          timeSignature: setNewTimeSig,
        }}
        creating={creating}
        onCreate={() =>
          createProject({
            title: newTitle,
            style: newStyle,
            bpm: newBpm,
            keyScale: newKey,
            timeSignature: newTimeSig,
          })
        }
        projects={projects}
        error={projectsError}
        onOpen={openProject}
        deleting={deleting}
        deletingId={deletingId}
        onDelete={deleteProject}
      />
    );
  }

  // ── Render: open project ──
  return (
    <div className="flex flex-col w-full h-full bg-zinc-50 dark:bg-suno overflow-hidden">
      {(projectsError || projectError) && (
        <div role="alert" className="text-sm text-red-500">
          {(projectsError || projectError)?.message}
        </div>
      )}

      {/* Header */}
      <div className="flex-shrink-0 flex items-center gap-3 px-5 py-3 border-b border-white/5">
        <button onClick={backToList} className="text-zinc-500 hover:text-white">
          <ChevronLeft size={18} />
        </button>
        <Layers size={18} className="text-pink-400" />
        <div className="flex-1 min-w-0">
          <div className="text-sm font-semibold text-white truncate">{project.title}</div>
          <div className="text-[11px] text-zinc-500 truncate">
            {project.style || 'No style set'}
          </div>
        </div>
        {headSong && (
          <div className="text-[11px] text-zinc-400">
            Song so far:{' '}
            <span className="text-pink-300 font-medium">{Math.round(effHeadDuration)}s</span> ·{' '}
            {timeline.length} {plural(timeline.length, 'section')}
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-5 space-y-6">
        {/* ── Song settings (shared across sections) ── */}
        <SongSettings
          project={project}
          saving={savingFields}
          onChange={(patch) => setProject((prev) => (prev ? { ...prev, ...patch } : prev))}
          onSave={saveProjectFields}
        />

        {/* ── Timeline of committed sections ── */}
        <TimelineStrip
          timeline={timeline}
          headId={head?.id ?? null}
          playingTrackId={playingTrackId}
          isPlaying={isPlaying}
          sectionLenLabel={sectionLenLabel}
          onPlay={playSong}
          onEditLyrics={ops.openLyricEditor}
          onDelete={ops.deleteSection}
        />

        {/* ── Audition: variants stream in; pick the moment your favourite lands ── */}
        <AuditionPanel
          section={activeSection}
          variantCount={project.variant_count || 4}
          stage={genStage}
          playingTrackId={playingTrackId}
          isPlaying={isPlaying}
          onPlay={playSong}
          onChoose={ops.chooseVariant}
          onDelete={ops.deleteSection}
          onStop={ops.stopGenerating}
        />

        {/* ── Composer: generate the next section ── */}
        {!activeSection && (
          <ComposerPanel
            draft={draft}
            project={project}
            timeline={timeline}
            headSong={headSong}
            headDuration={effHeadDuration}
            playingTrackId={playingTrackId}
            playheadTime={playheadTime}
            isGenerating={isGenerating}
            progress={genProgress}
            stage={genStage}
            sectionLenLabel={sectionLenLabel}
            onGenerate={generate}
            onCancel={cancelGen}
            onPlayHead={() => {
              if (headSong) play(songToTrack(headSong));
            }}
          />
        )}
      </div>

      {/* Lyric editor — correct the sheet fed forward when the DiT alters lines */}
      {ops.editingSectionId && (
        <LyricSheetEditor
          label={ops.editLabel}
          lyrics={ops.editLyrics}
          onChangeLabel={ops.setEditLabel}
          onChangeLyrics={ops.setEditLyrics}
          onClose={ops.closeLyricEditor}
          onSave={ops.saveLyricEdit}
        />
      )}
    </div>
  );
};

