/**
 * QueuePanel.tsx — Bulk operations panel for Lyric Studio V2.
 *
 * Modes:
 *   - Build Profiles: Queue profile builds for unprofiled albums
 *   - Generate Lyrics: Queue lyric generation for profiled albums
 *   - Generate Audio: Queue written songs for audio generation, per album
 *   - Assign Presets: Bulk-assign adapter + reference track presets to albums
 *   - Fetch Lyrics: Batch-fetch lyrics from Genius for new artists/albums
 *
 * Adapted for C++ engine: removed adapter type detection (not needed).
 *
 * NOTE on the two "generate" modes: 'generate' queues LYRIC writing (through the
 * streaming queue), 'audio' queues AUDIO rendering of lyrics already written
 * (through audioGenQueueStore). They are different queues with different targets —
 * 'generate' keys selection by profile_id, 'audio' keys it by lyrics_set_id.
 *
 * This file is the shell: it owns the mode, the selection and
 * the one submit path; each mode's state is a `use*Queue` hook, each mode's
 * markup is a `parts/*Section`, and the selection guardrails are pure functions
 * in `queueSelectionModel.ts`.
 */

import React, { useState } from 'react';
import {
  useStreamingStore,
  addBulkToQueue,
  removeFromQueue,
  clearQueue,
} from '@/stores/lyricStreamStore';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useAuth } from '@/context/AuthContext';
import type { Artist, LyricsSet, Profile } from '@/services/lireekApi';
import {
  buildBulkDrafts,
  presetIdsByStatus,
  selectableIds,
  type QueueMode,
} from './queueSelectionModel';
import { useGenerateBulkQueue } from './useGenerateBulkQueue';
import { useLyricConcurrency } from './useLyricConcurrency';
import { useQueueModes } from './useQueueModes';
import { ModeTabs } from './parts/ModeTabs';
import { QueueHeader } from './parts/QueueHeader';
import { ProfileSection } from './parts/ProfileSection';
import { GenerateSection } from './parts/GenerateSection';
import { AudioSection } from './parts/AudioSection';
import { PresetsSection } from './parts/PresetsSection';
import { FetchSection } from './parts/FetchSection';
import { ActionBar } from './parts/ActionBar';
import { QueueStatus } from './parts/QueueStatus';

interface QueuePanelProps {
  open: boolean;
  onClose: () => void;
  artists: Artist[];
  lyricsSets: LyricsSet[];
  profiles: Profile[];
  profilingModel: { provider: string; model?: string };
  generationModel: { provider: string; model?: string };
  refinementModel: { provider: string; model?: string };
  showToast?: (msg: string) => void;
  onFetchComplete?: () => void;
}

export const QueuePanel: React.FC<QueuePanelProps> = ({
  open,
  onClose,
  artists,
  lyricsSets,
  profiles,
  profilingModel,
  generationModel,
  refinementModel: _refinementModel,
  showToast,
  onFetchComplete,
}) => {
  const streamQueue = useStreamingStore((s) => s.queue);
  const { token } = useAuth();
  const lmAdapterFolder = useGlobalParamsStore((s) => s.lmAdapterFolder);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [mode, setMode] = useState<QueueMode>('profile');
  const { lyricConcurrency, setLyricConcurrency } = useLyricConcurrency();
  const gen = useGenerateBulkQueue();
  const {
    genCounts,
    genCountsLoading,
    audioLoading,
    audio,
    presetMap,
    presetsLoading,
    lmAdapterList,
    fetchLyrics,
    presets,
    loadPresets,
    loadAudioGenerations,
    loadGenerationCounts,
  } = useQueueModes({
    open,
    mode,
    lmAdapterFolder,
    artists,
    lyricsSets,
    profiles,
    selected,
    setSelected,
    token,
    showToast,
    onFetchComplete,
  });

  if (!open) return null;

  const toggleItem = (id: number) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  /** Switch mode: the selection is mode-keyed, so it never carries over. */
  const selectMode = (next: QueueMode) => {
    setMode(next);
    setSelected(new Set());
    if (next === 'generate') loadGenerationCounts();
    if (next === 'presets') loadPresets();
  };

  const selectAll = () =>
    setSelected(
      new Set(
        selectableIds({
          mode,
          lyricsSets,
          profiles,
          audioVisible: audio.audioVisible,
          genCounts,
          threshold: gen.thresholdValue,
        }),
      ),
    );

  const selectMissing = () =>
    setSelected(new Set(presetIdsByStatus(lyricsSets, presetMap, ['missing'])));

  const selectIncomplete = () =>
    setSelected(new Set(presetIdsByStatus(lyricsSets, presetMap, ['missing', 'partial'])));

  const handleQueue = () => {
    if (selected.size === 0) return;
    const drafts = buildBulkDrafts({
      mode: mode === 'profile' ? 'profile' : 'generate',
      selected,
      lyricsSets,
      profiles,
      genCounts,
      count: gen.count,
      fillMode: gen.fillMode,
      fillTarget: gen.fillTarget,
      noThink: gen.noThink,
    });
    // Fill mode can leave every selected profile already at its target.
    if (mode === 'generate' && drafts.length === 0) {
      showToast?.('All selected profiles already at or above target');
      return;
    }
    if (!token) {
      showToast?.('Not authenticated');
      return;
    }
    const model = mode === 'profile' ? profilingModel : generationModel;
    addBulkToQueue(
      drafts.map((draft) => ({ ...draft, provider: model.provider, model: model.model })),
      token,
      lyricConcurrency,
    );
    setSelected(new Set());
  };

  const concurrency = { value: lyricConcurrency, onChange: setLyricConcurrency };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 dark:bg-black/60 backdrop-blur-sm p-4">
      <div className="bg-white dark:bg-zinc-900 rounded-2xl border border-zinc-300 dark:border-white/10 shadow-2xl w-full max-w-[680px] max-h-[85vh] flex flex-col">
        <QueueHeader onClose={onClose} />
        <ModeTabs mode={mode} onMode={selectMode} />

        {mode === 'profile' && (
          <ProfileSection
            lyricsSets={lyricsSets}
            profiles={profiles}
            selected={selected}
            onToggle={toggleItem}
            concurrency={concurrency}
          />
        )}
        {mode === 'generate' && (
          <GenerateSection
            profiles={profiles}
            lyricsSets={lyricsSets}
            selected={selected}
            onToggle={toggleItem}
            genCounts={genCounts}
            countsLoading={genCountsLoading}
            settings={gen}
            concurrency={concurrency}
          />
        )}
        {mode === 'audio' && (
          <AudioSection
            audio={audio}
            loading={audioLoading}
            selected={selected}
            onToggle={toggleItem}
            onSkipChanged={() => setSelected(new Set())}
          />
        )}
        {mode === 'presets' && (
          <PresetsSection
            presets={presets}
            presetMap={presetMap}
            loading={presetsLoading}
            lyricsSets={lyricsSets}
            lmAdapterList={lmAdapterList}
            selected={selected}
            onToggle={toggleItem}
          />
        )}
        {mode === 'fetch-lyrics' && <FetchSection fetch={fetchLyrics} />}

        <ActionBar
          mode={mode}
          selectedCount={selected.size}
          onSelectAll={selectAll}
          onSelectMissing={selectMissing}
          onSelectIncomplete={selectIncomplete}
          onClearSelection={() => setSelected(new Set())}
          onQueue={handleQueue}
          fetch={{
            hasItems: fetchLyrics.fetchQueue.length > 0,
            running: fetchLyrics.fetchRunning,
            parsedCount: fetchLyrics.parsedCount,
            done: fetchLyrics.fetchQueueDone,
            errors: fetchLyrics.fetchQueueErrors,
            skipped: fetchLyrics.fetchQueueSkipped,
            pending: fetchLyrics.fetchQueuePending,
            onStart: fetchLyrics.startFetchQueue,
            onStop: fetchLyrics.stopFetchQueue,
            onClear: fetchLyrics.clearFetchQueue,
          }}
          presets={{
            loading: presetsLoading,
            applying: presets.applying,
            canApply: !!presets.adapterPath.trim() || !!presets.matcheringPath.trim(),
            onRefresh: loadPresets,
            onApply: presets.handleApplyPresets,
          }}
          audio={{
            loading: audioLoading,
            enqueuing: audio.audioEnqueuing,
            progress: audio.audioProgress,
            selectedTotal: audio.audioSelectedTotal,
            onRefresh: loadAudioGenerations,
            onQueue: audio.handleQueueAudio,
          }}
        />

        <QueueStatus
          items={streamQueue}
          onClearFinished={clearQueue}
          onRemove={removeFromQueue}
        />
      </div>
    </div>
  );
};
