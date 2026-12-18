// CreatePanel.tsx — The composition panel (Content + Metadata only)
//
// Global engine parameters (Models, Adapters, Generation Settings, LM, Mastering)
// have been moved to the GlobalParamBar. This panel now only handles
// per-song content and metadata.

import React, { useState, useCallback, useEffect } from 'react';
import { Sparkles } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { useAuth } from '@/context/AuthContext';
import { Yue2Continuation } from './Yue2Continuation';
import type { Yue2Continuation as ContinuationSection } from '../../../../server/src/contracts/yue2Continuation';
import { ContentSection } from './ContentSection';
import { MetadataSection } from './MetadataSection';
import { LatentImport } from '@/components/shared/songs/LatentImport';
import { CoverArtSubjectSection } from '@/components/shared/songs/CoverArtSubjectSection';
import { Mm3ComposeButton } from './Mm3ComposeButton';
import { assembleCreateParams } from './assembleParams';
import { useBackendStore } from '@/stores/backendStore';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import type { GenerationParams, Song } from '@/types';
import type { CreateIntent } from '../../../../server/src/contracts/resolution';
import { useMm3CaptionSource } from './hooks/useMm3CaptionSource';
import { useYue2Dataset } from './hooks/useYue2Dataset';
import { useYue2Caption } from './hooks/useYue2Caption';
import { useCreateReuse } from './hooks/useCreateReuse';
import { useCreateDraft } from './hooks/useCreateDraft';
import { useScorePreview } from './hooks/useScorePreview';
import { Yue2DatasetFold } from './parts/Yue2DatasetFold';
import { Mm3CaptionSection } from './parts/Mm3CaptionSection';
import { CreateFooter } from './parts/CreateFooter';
import { CreateModals } from './parts/CreateModals';
import type { AiGenerateResult } from './AiGenerateModal';

interface CreatePanelProps {
  onGenerate: (params: Partial<GenerationParams>, intent?: CreateIntent) => void;
  activeJobCount: number;
  reuseData?: { song: Song; timestamp: number; scoreOnly?: boolean } | null;
  /** Filled with a function returning the content params Generate would send, for the Build by section tab. */
  paramsRef?: React.MutableRefObject<(() => Partial<GenerationParams>) | null>;
}

export const CreatePanel: React.FC<CreatePanelProps> = ({
  onGenerate,
  activeJobCount,
  reuseData,
  paramsRef,
}) => {
  const { t } = useTranslation();
  const mm3Mode = useBackendStore(
    (s) =>
      s.activeBackendId === 'minimax-m3' &&
      (s.capabilities[s.activeBackendId]?.core.captionSource ?? 'mm3-tracks') === 'mm3-tracks',
  );

  // ── AI Generate modal ──
  const [aiModalOpen, setAiModalOpen] = useState(false);

  // ── Content (per-song) ──
  const [caption, setCaption] = usePersistedState('hs-caption', '');
  const [mm3Composition, setMm3Composition] = usePersistedState<{
    brief: string;
    caption: string;
  } | null>('hs-mm3Composition', null);
  const [lyrics, setLyrics] = usePersistedState('hs-lyrics', '');
  const [negativePrompt, setNegativePrompt] = usePersistedState('hs-negative-prompt', '');
  const [instrumental, setInstrumental] = usePersistedState('hs-instrumental', false);
  const [continuation, setContinuation] = useState<ContinuationSection>();

  // ── Compose-time caption helpers (MDMAchine) ──
  const [loraTrigger, setLoraTrigger] = usePersistedState('hs-lora-trigger', '');
  const [beatIntro, setBeatIntro] = usePersistedState('hs-beat-intro', false);
  const [introBars, setIntroBars] = usePersistedState('hs-intro-bars', 2);
  const [autoExpand, setAutoExpand] = usePersistedState('hs-main-auto-expand', false);

  // ── Song Info (optional, auto-populated from Lyric Studio Send to Create) ──
  const [title, setTitle] = usePersistedState('hs-title', '');
  const [artist, setArtist] = usePersistedState('hs-artist', '');
  const [subject, setSubject] = usePersistedState('hs-subject', '');

  // ── Metadata (per-song) ──
  const [bpm, setBpm] = usePersistedState('hs-bpm', 0);
  const [keyScale, setKeyScale] = usePersistedState('hs-keyScale', '');
  const [timeSignature, setTimeSignature] = usePersistedState('hs-timeSignature', '');
  const [duration, setDuration] = usePersistedState('hs-duration', -1);
  const [vocalLanguage, setVocalLanguage] = usePersistedState('hs-vocalLanguage', 'en');
  // '' = Any. Reaches MiniMax-Music3 only through the composed caption's Vocal
  // Details section — there is no wire field for it on either backend.
  const [vocalGender, setVocalGender] = usePersistedState('hs-vocalGender', '');
  const [sourceLatentUrl, setSourceLatentUrl] = usePersistedState('hs-sourceLatentUrl', '');

  // ── Caption sources (MM3 and YuE2) ──
  const mm3 = useMm3CaptionSource({ mm3Mode, caption, setCaption, bpm });
  const yue2Mode = useBackendStore(
    (s) =>
      s.activeBackendId === YUE2_BACKEND_ID &&
      (s.capabilities[s.activeBackendId]?.core.captionSource ?? 'yue2-dataset') === 'yue2-dataset',
  );
  const dataset = useYue2Dataset({ yue2Mode, caption });
  const yue2 = useYue2Caption({
    yue2Mode,
    ds: dataset.ds,
    selection: dataset.selection,
    setSelection: dataset.setSelection,
    datasetOptions: dataset.datasetOptions,
    caption,
    setCaption,
    bpm,
  });

  const matchingMm3Composition =
    mm3Composition?.brief === caption && typeof mm3Composition.caption === 'string'
      ? mm3Composition
      : null;
  const composedCaption =
    mm3Mode && !mm3.locked ? matchingMm3Composition?.caption : undefined;
  const effectiveCaption = composedCaption?.trim() ? composedCaption : caption;

  // The two seed values are the only global params this panel subscribes to;
  // every other action is read through `getState()` where it is written.
  const gpRandomSeed = useGlobalParamsStore((s) => s.randomSeed);
  const gpSeed = useGlobalParamsStore((s) => s.seed);

  const { token } = useAuth();
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const yue2PreviewScore = useGlobalParamsStore((s) => !!s.backendParams?.yue2PreviewScore);
  const yue2AbcSupplied = useGlobalParamsStore(
    (s) => typeof s.backendParams?.yue2Abc === 'string' && !!s.backendParams.yue2Abc.trim(),
  );

  // The form and its caption choices, mirrored into this browser's server draft.
  const { draft, refuseDraft, applyDraft } = useCreateDraft({
    token,
    fields: {
      'hs-caption': caption,
      'hs-mm3Composition': matchingMm3Composition,
      'hs-lyrics': lyrics,
      'hs-negative-prompt': negativePrompt,
      'hs-instrumental': instrumental,
      'hs-lora-trigger': loraTrigger,
      'hs-beat-intro': beatIntro,
      'hs-intro-bars': introBars,
      'hs-title': title,
      'hs-artist': artist,
      'hs-subject': subject,
      'hs-bpm': bpm,
      'hs-keyScale': keyScale,
      'hs-timeSignature': timeSignature,
      'hs-duration': duration,
      'hs-vocalLanguage': vocalLanguage,
      'hs-vocalGender': vocalGender,
      'hs-sourceLatentUrl': sourceLatentUrl,
      'hs-mm3CaptionSources': mm3.sources,
      'hs-yue2CaptionDataset': dataset.datasetChoice,
      ...(dataset.ds.datasetId
        ? { [`hs-yue2CaptionSource:ds:${dataset.ds.datasetId}`]: dataset.selection }
        : {}),
    },
    activeBackendId,
    yue2DatasetId: dataset.ds.datasetId,
    setMm3Composition,
    setYue2Selection: dataset.setSelection,
  });

  const score = useScorePreview({ token, gpRandomSeed, gpSeed });

  // ── Reuse data (Edit) — restores ALL generation params for full reproducibility ──
  useCreateReuse({
    reuseData,
    setCaption,
    setLyrics,
    setInstrumental,
    setTitle,
    setArtist,
    setSubject,
    setBpm,
    setKeyScale,
    setTimeSignature,
    setDuration,
    setVocalLanguage,
    setContinuation,
    t,
  });

  // ── AI generation result handler ──
  const handleAiResult = useCallback(
    (result: AiGenerateResult) => {
      if (result.caption) setCaption(result.caption);
      if (result.lyrics) setLyrics(result.lyrics);
      if (result.title) setTitle(result.title);
      if (result.subject) setSubject(result.subject);
      if (result.bpm) setBpm(result.bpm);
      if (result.keyScale) setKeyScale(result.keyScale);
      if (result.timeSignature) setTimeSignature(result.timeSignature);
      if (result.duration) setDuration(result.duration);
      if (result.vocalLanguage) setVocalLanguage(result.vocalLanguage);
      // Disable instrumental mode since AI generated lyrics
      setInstrumental(false);
    },
    [
      setCaption,
      setLyrics,
      setTitle,
      setSubject,
      setBpm,
      setKeyScale,
      setTimeSignature,
      setDuration,
      setVocalLanguage,
      setInstrumental,
    ],
  );

  // YuE2 hides auto-expand, the LoRA trigger and Beat I/O (its adapters
  // carry their trigger), so stored values must not ride along unseen.
  const yue2Ui = activeBackendId === YUE2_BACKEND_ID;
  const coreCaps = useBackendStore((s) => s.capabilities[s.activeBackendId]?.core);
  const vocalsAvailable = coreCaps?.vocals !== false;
  const compose =
    yue2Ui || activeBackendId === 'heartmula'
      ? { autoExpand: false, loraTrigger: '', beatIntro: false, introBars }
      : {
          autoExpand,
          loraTrigger: coreCaps?.loraTrigger === false ? '' : loraTrigger,
          beatIntro,
          introBars,
        };

  const assembleParams = () =>
    assembleCreateParams({
      compose,
      effectiveCaption,
      lyrics,
      negativePrompt,
      instrumental,
      title,
      artist,
      subject,
      bpm,
      keyScale,
      timeSignature,
      duration,
      vocalLanguage,
      sourceLatentUrl,
      continuation,
      mm3Mode,
      activeBackendId,
      gpRandomSeed,
      gpSeed,
    });
  useEffect(() => {
    if (paramsRef) paramsRef.current = assembleParams;
  });

  const createIntent = (
    legacyParams: Partial<GenerationParams>,
    intentLyrics = lyrics,
  ): CreateIntent => ({
    kind: 'create',
    params: { ...legacyParams, caption: effectiveCaption, lyrics: intentLyrics },
    compose,
    ...(mm3.sourcesActive
      ? {
          captionSource: {
            engine: 'minimax-m3' as const,
            customCaption: mm3.sources!.customCaption,
            selection: { mode: mm3.sources!.mode, selectedTitle: mm3.sources!.selectedTitle },
            tracks: mm3.sources!.tracks,
          },
        }
      : yue2.sourcesActive
        ? {
            captionSource: {
              engine: 'yue2' as const,
              datasetId: dataset.ds.datasetId,
              adapterInForce: !!dataset.adapterPath,
              selection: { mode: dataset.selection.mode, selectedName: dataset.selection.selectedName },
            },
          }
        : {}),
  });

  const handleGenerate = () => {
    const params = assembleParams();
    // A pasted lead sheet (#181) is the score; previewing would plan a new one
    // and throw it away.
    if (yue2Mode && !continuation && yue2PreviewScore && !yue2AbcSupplied) {
      void score.planScore(params, false);
      return;
    }
    onGenerate(params, createIntent(params));
  };

  const generateDisabled = yue2Ui
    ? !!continuation &&
      (!continuation.sourceAudioUrl ||
        !Number.isFinite(continuation.start) ||
        !Number.isFinite(continuation.end) ||
        continuation.start < 0 ||
        continuation.end <= continuation.start ||
        continuation.end - continuation.start > 30 ||
        Math.floor(continuation.end * 25) <= Math.floor(continuation.start * 25))
    : !caption.trim() && (!vocalsAvailable || (!lyrics.trim() && !instrumental));

  return (
    <div className="h-full min-w-0 flex flex-col bg-zinc-50 dark:bg-suno">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-zinc-200 dark:border-white/5">
        <h2 className="text-lg font-bold text-zinc-900 dark:text-white">
          {t('createPanel.title')}
        </h2>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setAiModalOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-violet-400 hover:text-violet-300 bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/20 hover:border-violet-500/30 transition-all duration-200"
            data-tooltip="Generate all fields using an external AI model"
          >
            <Sparkles size={13} />
            Generate with AI
          </button>
        </div>
      </div>

      {/* Scrollable body — now much slimmer */}
      {/* overflow-x-hidden alone still lets focus/shift-wheel set scrollLeft, which slides the
          form's left edge out of view (looks like it is under the sidebar rail). Pin it to 0. */}
      <div
        className="flex-1 min-h-0 min-w-0 overflow-y-auto overflow-x-hidden hide-scrollbar px-4 py-3 space-y-1"
        onScroll={(e) => {
          if (e.currentTarget.scrollLeft !== 0) e.currentTarget.scrollLeft = 0;
        }}
      >
        <ContentSection
          caption={caption}
          onCaptionChange={(value) => {
            setCaption(value);
            setMm3Composition(null);
          }}
          lyrics={lyrics}
          onLyricsChange={setLyrics}
          instrumental={instrumental}
          onInstrumentalChange={setInstrumental}
          title={title}
          onTitleChange={setTitle}
          artist={artist}
          onArtistChange={setArtist}
          subject={subject}
          onSubjectChange={setSubject}
          negativePrompt={negativePrompt}
          onNegativePromptChange={setNegativePrompt}
          loraTrigger={loraTrigger}
          onLoraTriggerChange={setLoraTrigger}
          beatIntro={beatIntro}
          onBeatIntroChange={setBeatIntro}
          introBars={introBars}
          onIntroBarsChange={setIntroBars}
          autoExpand={autoExpand}
          onAutoExpandChange={setAutoExpand}
          wildcardSeed={gpRandomSeed ? undefined : Number(gpSeed)}
          captionReadOnly={mm3.locked || yue2.locked}
          yue2Mode={yue2Ui}
          afterStyle={<Yue2DatasetFold dataset={dataset} caption={yue2} bpm={bpm} />}
        />

        <Mm3CaptionSection source={mm3} bpm={bpm} />

        {/* A locked dataset caption takes precedence over the composer. */}
        {mm3Mode && !mm3.locked && (
          <div className="pt-2">
            <Mm3ComposeButton
              key={caption}
              brief={caption}
              controls={{ bpm, keyScale, timeSignature, duration, vocalLanguage, vocalGender }}
              composedCaption={composedCaption}
              onComposed={(value) =>
                setMm3Composition(value === null ? null : { brief: caption, caption: value })
              }
            />
          </div>
        )}

        <MetadataSection
          bpm={bpm}
          onBpmChange={setBpm}
          keyScale={keyScale}
          onKeyScaleChange={setKeyScale}
          timeSignature={timeSignature}
          onTimeSignatureChange={setTimeSignature}
          duration={duration}
          onDurationChange={setDuration}
          vocalLanguage={vocalLanguage}
          onVocalLanguageChange={setVocalLanguage}
          vocalGender={vocalGender}
          onVocalGenderChange={setVocalGender}
          vocalGenderAvailable={mm3Mode && !mm3.locked}
        />

        {/* Latent import — only ACE-Step reads a source latent */}
        {activeBackendId === 'ace' && (
          <LatentImport
            latentUrl={sourceLatentUrl}
            onLatentLoaded={(url, meta) => {
              setSourceLatentUrl(url);
              if (meta.bpm && meta.bpm > 0) setBpm(meta.bpm);
              if (meta.key) setKeyScale(meta.key);
              if (meta.lyrics) setLyrics(meta.lyrics);
              if (meta.caption) setCaption(meta.caption);
            }}
            onClear={() => setSourceLatentUrl('')}
          />
        )}

        {/* Cover Art prompt override (only when enabled) */}
        <CoverArtSubjectSection />
      </div>

      {/* Generate button */}
      {yue2Ui && (
        <div className="px-4 pb-3">
          <Yue2Continuation value={continuation} onChange={setContinuation} />
        </div>
      )}
      <CreateFooter
        scorePreview={score.scorePreview}
        scoreMin={score.scoreMin}
        setScoreMin={score.setScoreMin}
        yue2Ui={yue2Ui}
        activeJobCount={activeJobCount}
        handleGenerate={handleGenerate}
        disabled={generateDisabled}
        draft={draft}
        applyDraft={applyDraft}
        refuseDraft={refuseDraft}
      />
      <CreateModals
        aiModalOpen={aiModalOpen}
        setAiModalOpen={setAiModalOpen}
        handleAiResult={handleAiResult}
        score={score}
        setLyrics={setLyrics}
        onGenerate={onGenerate}
        createIntent={createIntent}
      />
    </div>
  );
};
