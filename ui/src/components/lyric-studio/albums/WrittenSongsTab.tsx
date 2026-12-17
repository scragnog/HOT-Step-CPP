// WrittenSongsTab.tsx — the album's written songs: generate more, and edit what
// is already there.
//
// This file owns the tab's state and mutations (generation, refine, delete,
// metadata saves, the MM3 caption choice) and composes the row. The row, the
// three caption formats and the YuE2 source loader each live in
// `writtenSongs/` — one file per concern, so the tab reads as wiring.

import React, { useCallback, useRef, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { Loader2, Music2, Shuffle, Wand2, Zap } from 'lucide-react';
import { lireekApi, skipThinking } from '@/services/lireekApi';
import { runLyricOperation } from '@/services/lyricWorkflowApi';
import { useAuth } from '@/context/AuthContext';
import type { Generation, Profile } from '@/services/lireekApi';
import { StreamingPanel } from '@/components/lyric-studio/queue/StreamingPanel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { EmptyState } from '@/components/shared/layout/EmptyState';
import { getCachedProviders } from '@/components/lyric-studio/write/providerSelectorModel';
import { useStreamingStore, startStreamGenerate } from '@/stores/lyricStreamStore';
import { useBackendStore } from '@/stores/backendStore';
import { MM3_BACKEND_ID } from '@/utils/lyrics/captionForBackend';
import {
  readMm3CaptionSelection,
  writeMm3CaptionSelection,
  type Mm3CaptionSelection,
  type Mm3SourceTrack,
} from '@/utils/lyrics/mm3CaptionSource';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { plural } from '@/utils/format/plural';
import { errorMessage } from '@/utils/format/errorMessage';
import { copyText } from '@/utils/storage/clipboard';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity } from '@/utils/confirmations';

import { resolveGenerationProvider } from './generationProvider';
import { WrittenSongRow } from './writtenSongs/WrittenSongRow';
import { useYue2CaptionSource } from './writtenSongs/useYue2CaptionSource';

interface WrittenSongsTabProps {
  instrumentalOnly?: boolean;
  generations: Generation[];
  profiles: Profile[];
  /** The album these songs belong to. Its preset owns the YuE2 adapter, and
   *  therefore which dataset's captions this tab may offer. */
  lyricsSetId: number;
  /** Album source tracks that carry an MM3 caption, in album order. */
  mm3SourceTracks?: Mm3SourceTrack[];
  onRefresh: () => void;
  onGenerateAudio: (gen: Generation) => void;
  onSendToCreate?: (gen: Generation) => void;
  /** Open the "Render as another album" picker for this song. */
  onRenderAs?: (gen: Generation) => void;
  /** Open the "Render a song from another album" picker for this album. */
  onRenderFrom?: () => void;
  onViewRecordings?: (genId: number) => void;
  showToast: (msg: string) => void;
  generationModel: { provider: string; model?: string };
  refinementModel: { provider: string; model?: string };
}

export const WrittenSongsTab: React.FC<WrittenSongsTabProps> = ({
  generations,
  profiles,
  lyricsSetId,
  mm3SourceTracks = [],
  onRefresh,
  onGenerateAudio,
  instrumentalOnly = false,
  onSendToCreate,
  onRenderAs,
  onRenderFrom,
  onViewRecordings,
  showToast,
  generationModel,
  refinementModel,
}) => {
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const { t } = useTranslation();
  const { token } = useAuth();
  const [generating, setGenerating] = useState(false);
  const [refiningId, setRefiningId] = useState<number | null>(null);
  const [genCount, setGenCount] = useState(1);
  const [userSubject, setUserSubject] = useState('');

  // ── MM3 caption source ──
  // The choice has no column to live in, so it is per-generation localStorage.
  // This map is only a render mirror of that: absent means "not touched this
  // session", and the stored value (default Automatic) is read on demand.
  const mm3Mode = useBackendStore(
    (s) =>
      s.activeBackendId === MM3_BACKEND_ID &&
      (s.capabilities[s.activeBackendId]?.core.captionSource ?? 'mm3-tracks') === 'mm3-tracks',
  );
  const [captionSelections, setCaptionSelections] = useState<Record<number, Mm3CaptionSelection>>(
    {},
  );

  // ── YuE2 caption source ──
  // One lookup serves every card; the per-song CHOICE is stored per
  // (dataset, song) inside Yue2CaptionField.
  const yue2Mode = useBackendStore(
    (s) =>
      s.activeBackendId === YUE2_BACKEND_ID &&
      (s.capabilities[s.activeBackendId]?.core.captionSource ?? 'yue2-dataset') === 'yue2-dataset',
  );
  const yue2Source = useYue2CaptionSource(yue2Mode, lyricsSetId);

  const captionSelectionFor = useCallback(
    (genId: number): Mm3CaptionSelection =>
      captionSelections[genId] ?? readMm3CaptionSelection(genId),
    [captionSelections],
  );
  const setCaptionSelectionFor = useCallback((genId: number, sel: Mm3CaptionSelection) => {
    writeMm3CaptionSelection(genId, sel);
    setCaptionSelections((prev) => ({ ...prev, [genId]: sel }));
  }, []);

  // Persistent streaming state — survives tab navigation. Selected field by
  // field: the stream text changes on every chunk, the rest rarely does.
  const streamingVisible = useStreamingStore((s) => s.visible);
  const streamingText = useStreamingStore((s) => s.text);
  const streamingPhase = useStreamingStore((s) => s.phase);
  const streamingDone = useStreamingStore((s) => s.done);

  // Local streaming state for refine (one-off, doesn't need persistence)
  const [refineStreamVisible, setRefineStreamVisible] = useState(false);
  const [refineStreamText, setRefineStreamText] = useState('');
  const [refineStreamPhase, setRefineStreamPhase] = useState('');
  const [refineStreamDone, setRefineStreamDone] = useState(false);

  const handleQuickGenerate = useCallback(
    async (noThink = false) => {
      if (!token) {
        showToast('Not authenticated');
        return;
      }
      if (profiles.length === 0) {
        showToast('Build a profile first');
        return;
      }
      setGenerating(true);

      const profile = profiles[0];
      try {
        // generationModel comes from the lifted selection in LyricStudioV2,
        // which the picker only fills in once its own provider fetch resolves.
        // On first load the button is clickable before that happens, so fall
        // back to the same cache the picker uses rather than send an empty
        // provider the server will reject.
        const resolved = generationModel.provider
          ? generationModel
          : resolveGenerationProvider(generationModel, await getCachedProviders());
        if (!resolved.provider) {
          showToast('No LLM provider available');
          return;
        }
        await startStreamGenerate(
          profile.id,
          {
            profile_id: profile.id,
            provider: resolved.provider,
            model: resolved.model,
            user_subject: userSubject.trim() || undefined,
            no_think: noThink || undefined,
            count: genCount,
          },
          () => onRefresh(),
        );
        showToast(`Generated ${genCount} new ${plural(genCount, 'song')}`);
      } catch (err) {
        showToast(`Failed: ${errorMessage(err)}`);
      } finally {
        setGenerating(false);
      }
    },
    [profiles, genCount, generationModel, onRefresh, showToast, userSubject, token],
  );

  const handleRefine = async (gen: Generation) => {
    if (!token) {
      showToast('Not authenticated');
      return;
    }
    const { provider, model } = refinementModel;
    if (!provider) {
      showToast('Select a refinement model first');
      return;
    }
    setRefiningId(gen.id);
    setRefineStreamVisible(true);
    setRefineStreamText('');
    setRefineStreamPhase('');
    setRefineStreamDone(false);
    try {
      await runLyricOperation(
        { type: 'refine', targetId: gen.id, provider, model },
        {
          onChunk: (text) =>
            setRefineStreamText((prev) => {
              const next = prev + text;
              // Cap at 200KB to prevent OOM — matches streaming store limit
              return next.length > 200_000
                ? '\u2026(earlier output trimmed)\u2026\n' + next.slice(-200_000)
                : next;
            }),
          onPhase: (phase) => setRefineStreamPhase(phase),
          onResult: () => {
            showToast(`Refined: ${gen.title || 'Untitled'}`);
            onRefresh();
          },
        },
      );
      setRefineStreamDone(true);
    } catch (err) {
      showToast(`Refinement failed: ${errorMessage(err)}`);
      setRefineStreamDone(true);
    } finally {
      setRefiningId(null);
    }
  };

  const deleteMut = useMutation({
    mutationFn: (gen: Generation) => lireekApi.deleteGeneration(gen.id),
    onSuccess: () => {
      showToast('Deleted');
      onRefresh();
    },
  });

  const metadataMut = useMutation({
    mutationFn: ({
      genId,
      field,
      value,
    }: {
      genId: number;
      field: string;
      value: string | number;
    }) =>
      lireekApi.updateMetadata(genId, { [field]: value } as Parameters<
        typeof lireekApi.updateMetadata
      >[1]),
    onSuccess: () => onRefresh(),
  });

  const handleDelete = (gen: Generation) => {
    const request = confirmDeleteEntity({ entity: 'song', name: gen.title || 'Untitled' });
    void confirmAction(request).then((ok) => {
      if (ok) deleteMut.mutate(gen);
    });
  };

  // Lyrics a section edit just saved. Clicking Copy blurs the panel being
  // edited, which saves before the click lands but before `gen` refetches.
  const savedLyrics = useRef<Record<number, string>>({});
  const handleSaveField = (genId: number, field: string, value: string | number) => {
    if (field === 'lyrics') savedLyrics.current[genId] = String(value);
    metadataMut.mutate({ genId, field, value });
  };

  const handleCopyLyrics = async (gen: Generation) => {
    const ok = await copyText(savedLyrics.current[gen.id] ?? gen.lyrics ?? '');
    showToast(
      ok
        ? t('lyric.copyLyricsDone', 'Lyrics copied')
        : t('lyric.copyLyricsFailed', 'Could not copy: the browser blocked the clipboard')
    );
  };

  // Show streaming panel if either generation or refinement is active
  const showGenerationStream = streamingVisible || generating;

  return (
    <div className="p-4 space-y-4">
      {/* Generate controls */}
      <div className="flex items-center gap-3 flex-wrap">
        <button
          onClick={() => handleQuickGenerate(false)}
          disabled={generating || profiles.length === 0}
          className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:bg-zinc-200 dark:bg-zinc-700 disabled:text-zinc-500 text-white text-sm font-semibold transition-all"
        >
          {generating ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              {t('lyric.generating')}
            </>
          ) : (
            <>
              <Wand2 className="w-4 h-4" />
              {instrumentalOnly
                ? t('lyric.generateInstrumental', 'Generate instrumental')
                : t('lyric.generateLyrics')}
            </>
          )}
        </button>
        <button
          onClick={() => handleQuickGenerate(true)}
          disabled={generating || profiles.length === 0}
          data-tooltip={t('lyric.generateNoThinkHint')}
          className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-500 disabled:bg-zinc-200 dark:bg-zinc-700 disabled:text-zinc-500 text-white text-sm font-semibold transition-all"
        >
          <Zap className="w-4 h-4" />
          {t('lyric.generateNoThink')}
        </button>
        <div className="flex items-center gap-2">
          <ParamLabel
            label={t('lyric.count')}
            info={t(
              'lyric.countInfo',
              'How many new songs Generate Lyrics writes in a row from the same profile. Each one still uses past generations for this artist to avoid repeating subjects, keys, titles, BPMs and durations, so a higher count gives more takes to pick between rather than more repetition.',
            )}
            className="text-xs text-zinc-500"
          />
          <StyledSelect
            accent="pink"
            value={genCount}
            onChange={setGenCount}
            options={[1, 2, 3, 4, 5, 8, 10].map((n) => ({ value: n, label: String(n) }))}
            className="w-16"
          />
        </div>
        {profiles.length === 0 && (
          <span className="text-xs text-amber-400/60">{t('lyric.buildProfileFirst')}</span>
        )}
        {onRenderFrom && (
          <button
            onClick={onRenderFrom}
            data-tooltip={t(
              'lyric.renderFromHint',
              "Render a song written for another album with this album's preset and caption source",
            )}
            className="ml-auto flex items-center gap-2 px-3 py-2 rounded-xl bg-pink-500/15 text-pink-300 hover:bg-pink-500/25 text-sm font-medium transition-colors border border-pink-500/20"
          >
            <Shuffle className="w-4 h-4" />
            {t('lyric.renderFromButton', 'Render from…')}
          </button>
        )}
      </div>
      {/* Optional subject input */}
      <div className="flex items-center gap-2">
        <input
          type="text"
          value={userSubject}
          onChange={(e) => setUserSubject(e.target.value)}
          placeholder={t('lyric.subjectPlaceholder')}
          className="flex-1 px-3 py-2 rounded-lg bg-white/5 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-500 focus:outline-none focus:border-amber-500/50 transition-colors"
        />
        {userSubject && (
          <button
            onClick={() => setUserSubject('')}
            className="text-xs text-zinc-500 hover:text-zinc-300 transition-colors px-1.5"
            data-tooltip={t('lyric.clearSubject')}
          >
            ✕
          </button>
        )}
      </div>

      {/* Generation streaming panel — persists across tab navigation */}
      {showGenerationStream && (
        <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 overflow-hidden">
          <StreamingPanel
            visible={true}
            streamText={streamingText}
            phase={streamingPhase}
            done={streamingDone}
            onSkipThinking={() => skipThinking()}
          />
        </div>
      )}

      {/* Refine streaming panel — local, only shown during active refinement */}
      {refineStreamVisible && (
        <div className="rounded-xl border border-purple-500/20 bg-purple-500/5 overflow-hidden">
          <StreamingPanel
            visible={refineStreamVisible}
            streamText={refineStreamText}
            phase={refineStreamPhase}
            done={refineStreamDone}
            onSkipThinking={() => skipThinking()}
          />
        </div>
      )}

      {/* Generations list */}
      {generations.length === 0 ? (
        <EmptyState
          icon={Music2}
          title={t('lyric.noGeneratedLyricsYet')}
          hint={t('lyric.generateFromProfile')}
        />
      ) : (
        <div className="space-y-1">
          {generations.map((gen, idx) => (
            <WrittenSongRow
              key={gen.id}
              gen={gen}
              index={idx}
              expanded={expandedId === gen.id}
              onToggleExpanded={() => setExpandedId(expandedId === gen.id ? null : gen.id)}
              onGenerateAudio={onGenerateAudio}
              onViewRecordings={onViewRecordings}
              onRenderAs={onRenderAs}
              onSendToCreate={onSendToCreate}
              onCopyLyrics={handleCopyLyrics}
              onRefine={handleRefine}
              refining={refiningId === gen.id}
              onDelete={handleDelete}
              onSaveField={handleSaveField}
              refinement={refinementModel}
              showToast={showToast}
              captions={{
                yue2Mode,
                datasetId: yue2Source.datasetId,
                datasetName: yue2Source.datasetName,
                hasAdapter: yue2Source.hasAdapter,
                yue2Tracks: yue2Source.tracks,
                mm3Mode,
                mm3Tracks: mm3SourceTracks,
                mm3Selection: captionSelectionFor(gen.id),
                onMm3SelectionChange: (sel) => setCaptionSelectionFor(gen.id, sel),
              }}
            />
          ))}
        </div>
      )}
    </div>
  );
};
