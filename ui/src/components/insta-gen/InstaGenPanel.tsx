import { readAppSettings } from '@/app/appSettings';
import { useQuery } from '@tanstack/react-query';
import { inspireProvidersOptions } from '@/queries/studios/resources';
// InstaGenPanel.tsx — Main Insta-Gen studio container
//
// Genre-first music generation with three lyric modes:
//   Instrumental:  no lyrics at all
//   Lyrics:        built-in ACE-Step LM generates lyrics (random topic)
//   Lyrics + AI:   external LLM generates subject-aware lyrics
//
// State machine: Input → (optional) Preview → Generate
//
// The two-step preview path lives in `hooks/useInstaPreview.ts`, the system
// prompt in `hooks/usePromptEditor.ts`; the three controls that only this panel
// draws are in `parts/`. What is left here is the input form, what it submits
// and the queue row that follows a render.

import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { Eye, EyeOff, PenLine } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { useAuth } from '@/context/AuthContext';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { errorMessage } from '@/utils/format/errorMessage';
import { GenreSelector } from './GenreSelector';
import { InspirePreview } from './InspirePreview';
import { instaWorkflowApi, type InstaWorkflowInput } from '@/services/inspireApi';
import { addManualQueueItem } from '@/stores/audioGenQueueStore';
import { VOCAL_LANGUAGES } from '@/constants/languages';
import { useBackendStore } from '@/stores/backendStore';
import { MM3_BACKEND_ID } from '@/utils/lyrics/captionForBackend';
import { YUE2_BACKEND_ID } from '@/utils/lyrics/yue2CaptionSource';
import { CoverArtSubjectSection } from '@/components/shared/songs/CoverArtSubjectSection';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { resolveInstaDuration } from './instaDuration';
import { useInstaPreview, type LyricMode } from './hooks/useInstaPreview';
import { useInstaTrackRender, type CreatedSong } from './hooks/useInstaTrackRender';
import { GenerateActions } from './parts/GenerateActions';
import { usePromptEditor } from './hooks/usePromptEditor';
import { LyricModeSelector } from './parts/LyricModeSelector';
import { LyricsAiFields } from './parts/LyricsAiFields';
import { SystemPromptEditor } from './parts/SystemPromptEditor';

/** True when the render about to be submitted will run on MiniMax-Music3.
 *
 *  MM3 has no length input: a duration becomes a frame cap and nothing else, so
 *  the LLM's estimate can only cut the planner's own ending off. Every MM3
 *  render is auto, enforced server-side in backends/minimax/generate.ts — this
 *  just keeps the estimate out of the request in the first place.
 *
 *  Read the live selection at submission, as audioGenQueueStore does. The
 *  server freezes its active backend at POST time for the accepted job. */
const isMm3Render = (): boolean => useBackendStore.getState().activeBackendId === MM3_BACKEND_ID;
/** YuE2 hides the duration control too and trims to any duration it is sent. */
const isAutoDurationRender = (): boolean =>
  isMm3Render() || useBackendStore.getState().activeBackendId === YUE2_BACKEND_ID;

interface InstaGenPanelProps {
  onSongCreated?: (song: CreatedSong) => void;
  activeJobCount: number;
  onNavigate?: (view: string) => void;
}

export const InstaGenPanel: React.FC<InstaGenPanelProps> = ({
  onSongCreated,
  activeJobCount: _activeJobCount,
  onNavigate,
}) => {
  const { t } = useTranslation();
  const { token, sessionEpoch } = useAuth();
  void sessionEpoch;

  // ── Persisted state ──
  const [previewEnabled, setPreviewEnabled] = usePersistedState('hs-instagen-preview', true);
  const [selectedGenres, setSelectedGenres] = usePersistedState<string[]>('hs-instagen-genres', []);
  const [vocalLanguage, setVocalLanguage] = usePersistedState('hs-instagen-language', 'en');
  const [lyricMode, setLyricMode] = usePersistedState<LyricMode>('hs-instagen-lyricmode', 'lyrics');
  const [subject, setSubject] = usePersistedState('hs-instagen-subject', '');
  const [selectedProvider, setSelectedProvider] = usePersistedState('hs-instagen-llm-provider', '');
  const [selectedModel, setSelectedModel] = usePersistedState('hs-instagen-llm-model', '');
  const [thinking, setThinking] = usePersistedState('hs-instagen-thinking', true);

  // ── Ephemeral state ──
  const [additionalCaption, setAdditionalCaption] = useState('');
  const [error, setError] = useState('');
  const providersQuery = useQuery(inspireProvidersOptions());
  const providers = useMemo(
    () => (providersQuery.data ?? []).filter((provider) => provider.available),
    [providersQuery.data],
  );
  const [randomSubject, setRandomSubject] = useState(false);

  // ── Prompt editor ──
  const promptEditor = usePromptEditor();

  // ── Load LLM providers on mount ──
  useEffect(() => {
    if (!selectedProvider) {
      const first = providersQuery.data?.find((provider) => provider.available);
      if (first) {
        setSelectedProvider(first.id);
        setSelectedModel(first.default_model);
      }
    }
  }, [providersQuery.data, selectedProvider, setSelectedProvider, setSelectedModel]);

  // ── Current provider info ──
  const currentProvider = useMemo(
    () => providers.find((p) => p.id === selectedProvider),
    [providers, selectedProvider],
  );

  // ── Computed caption ──
  const computedCaption = useMemo(() => {
    const parts: string[] = [];
    if (selectedGenres.length > 0) {
      parts.push(selectedGenres.join(', '));
    }
    if (additionalCaption.trim()) {
      parts.push(additionalCaption.trim());
    }
    return parts.join(', ');
  }, [selectedGenres, additionalCaption]);

  // ── Validation ──
  const canSubmit = useMemo(() => {
    if (selectedGenres.length === 0 && !additionalCaption.trim()) return false;
    if (lyricMode === 'lyrics-ai' && !randomSubject && !subject.trim()) return false;
    if (lyricMode === 'lyrics-ai' && !selectedProvider) return false;
    return true;
  }, [selectedGenres, additionalCaption, lyricMode, subject, selectedProvider, randomSubject]);

  // ── Random subject toggle ──
  const handleRandomSubject = useCallback(() => {
    setRandomSubject(true);
    setSubject('');
  }, [setSubject]);

  const captureInput = useCallback((): InstaWorkflowInput => {
    const settings = readAppSettings();
    return {
      caption: computedCaption,
      genres: [...selectedGenres],
      lyricMode,
      subject: subject.trim(),
      randomSubject,
      provider: selectedProvider,
      model: selectedModel,
      vocalLanguage,
      thinking,
      engineParams: {
        ...useGlobalParamsStore.getState().getGlobalParams(),
        duration: resolveInstaDuration(isAutoDurationRender()),
      },
      expectedBackend: useBackendStore.getState().activeBackendId,
      coResident: settings.coResident,
      cacheLmCodes: settings.cacheLmCodes,
    };
  }, [
    computedCaption,
    selectedGenres,
    lyricMode,
    subject,
    randomSubject,
    selectedProvider,
    selectedModel,
    vocalLanguage,
    thinking,
  ]);

  const trackRender = useInstaTrackRender(onSongCreated);

  // ── Preview / approve ──
  const preview = useInstaPreview({
    token,
    canSubmit,
    captureInput,
    trackRender,
    lyricMode,
    vocalLanguage,
    isAutoDurationRender,
    setError,
    onNavigate,
  });
  const { phase, inspireResult, editedLyrics, editedCaption, inspireProgress } = preview;

  const handleDirectGenerate = useCallback(async () => {
    if (!canSubmit || !token) return;
    const input = captureInput();
    setError('');
    try {
      const { job } = await instaWorkflowApi.direct(input);
      const queueId = addManualQueueItem({
        title: input.caption || 'Auto-Gen',
        caption: input.caption,
      });
      void trackRender(job.id, queueId, token);
    } catch (err) {
      setError(errorMessage(err) || 'Generation failed');
    }
  }, [canSubmit, token, captureInput, trackRender]);

  // ── Render ──
  if (phase === 'preview' && inspireResult) {
    return (
      <div className="h-full flex flex-col bg-white dark:bg-suno overflow-hidden">
        <InspirePreview
          result={inspireResult}
          editedLyrics={editedLyrics}
          editedCaption={editedCaption}
          onLyricsChange={preview.setEditedLyrics}
          onCaptionChange={preview.setEditedCaption}
          onGenerate={preview.handleGenerateFromPreview}
          onBack={preview.handleBack}
          onRefine={preview.handleRefineInCustomGen}
          isGenerating={false}
        />
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-white dark:bg-suno overflow-y-auto">
      {providersQuery.error && (
        <div role="alert" className="text-sm text-red-500">
          {providersQuery.error?.message}
        </div>
      )}

      {/* Header — matches CreatePanel */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-200 dark:border-white/5 flex-shrink-0">
        <h2 className="text-lg font-bold text-zinc-900 dark:text-white">{t('instaGen.title')}</h2>
        <span className="text-xs text-zinc-500 font-medium">{t('instaGen.panelSubtitle')}</span>
      </div>

      {/* Content */}
      <div className="flex-1 px-4 pt-4 space-y-4 pb-4">
        {/* Genre Selector */}
        <GenreSelector selected={selectedGenres} onChange={setSelectedGenres} />

        {/* ── Lyric Mode Selector (3-way segmented control) ── */}
        <LyricModeSelector value={lyricMode} onChange={setLyricMode} />

        {/* ── System Prompt Editor (Lyrics + AI only) ── */}
        {lyricMode === 'lyrics-ai' && <SystemPromptEditor editor={promptEditor} />}

        {/* ── Subject, provider and model (Lyrics + AI only) ── */}
        {lyricMode === 'lyrics-ai' && (
          <LyricsAiFields
            subject={subject}
            randomSubject={randomSubject}
            onSubjectChange={(value) => {
              setSubject(value);
              setRandomSubject(false);
            }}
            onRandomSubject={handleRandomSubject}
            providers={providers}
            currentProvider={currentProvider}
            selectedProvider={selectedProvider}
            onProviderChange={(value) => {
              setSelectedProvider(value);
              const provider = providers.find((p) => p.id === value);
              if (provider) setSelectedModel(provider.default_model);
            }}
            selectedModel={selectedModel}
            onModelChange={setSelectedModel}
          />
        )}

        {/* Additional caption */}
        <div>
          <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
            <ParamLabel
              label={t('instaGen.captionAdditional')}
              info={t('instaGen.captionAdditionalInfo')}
            />
          </label>
          <input
            type="text"
            value={additionalCaption}
            onChange={(e) => setAdditionalCaption(e.target.value)}
            placeholder="e.g. female vocals, melancholic, reverb-heavy guitar"
            className="w-full rounded-xl border border-zinc-300 dark:border-white/10 bg-zinc-50 dark:bg-white/5 px-3 py-2.5 text-sm text-zinc-900 dark:text-white placeholder:text-zinc-400 dark:placeholder:text-zinc-500 outline-none focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 transition-all"
          />
        </div>

        {/* Language selector (hidden for instrumental) */}
        {lyricMode !== 'instrumental' && (
          <div>
            <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
              <ParamLabel
                label={t('instaGen.languageLabel')}
                info={t('instaGen.languageLabelInfo')}
                onReset={vocalLanguage !== 'en' ? () => setVocalLanguage('en') : undefined}
              />
            </label>
            <StyledSelect
              accent="pink"
              value={vocalLanguage}
              onChange={setVocalLanguage}
              options={VOCAL_LANGUAGES.map((lang) => ({ value: lang.value, label: lang.label }))}
              className="w-full"
            />
          </div>
        )}

        {/* Caption preview */}
        {computedCaption && (
          <div>
            <label className="block text-xs font-medium text-zinc-500 dark:text-zinc-400 mb-1.5">
              <ParamLabel label={t('instaGen.captionLabel')} info={t('instaGen.captionLabelInfo')} />
            </label>
            <div className="w-full rounded-xl border border-zinc-300 dark:border-white/10 bg-zinc-100 dark:bg-white/[0.03] px-3 py-2.5 text-sm text-zinc-700 dark:text-zinc-300 italic">
              {computedCaption}
            </div>
          </div>
        )}

        {/* Cover Art prompt override (only when enabled) */}
        <CoverArtSubjectSection />

        {/* Caption Rewrite toggle */}
        <div className="flex items-center gap-2 py-2">
          <PenLine size={14} className={thinking ? 'text-amber-400' : 'text-zinc-400'} />
          <Toggle
            accent="pink"
            checked={thinking}
            onChange={setThinking}
            label={t('instaGen.captionRewriteLabel')}
            info={t('instaGen.captionRewriteInfo')}
            defaultValue={true}
          />
        </div>

        {/* Preview toggle (hidden for instrumental) */}
        {lyricMode !== 'instrumental' && (
          <div className="flex items-center gap-2 py-2">
            {previewEnabled ? (
              <Eye size={14} className="text-pink-400" />
            ) : (
              <EyeOff size={14} className="text-zinc-400" />
            )}
            <Toggle
              accent="pink"
              checked={previewEnabled}
              onChange={setPreviewEnabled}
              label={t('instaGen.previewToggle')}
              info={t('instaGen.previewToggleInfo')}
            />
          </div>
        )}

        {/* Error display */}
        {error && (
          <div className="rounded-xl bg-red-500/10 border border-red-500/20 px-3 py-2 text-sm text-red-400">
            {error}
          </div>
        )}

        {/* Action button */}
        <GenerateActions
          phase={phase}
          lyricMode={lyricMode}
          previewEnabled={previewEnabled}
          canSubmit={canSubmit}
          inspireProgress={inspireProgress}
          activePreviewJob={preview.activePreviewJob}
          onInspire={preview.handleInspire}
          onDirectGenerate={handleDirectGenerate}
          onCancelPreview={() => {
            if (token && preview.activePreviewJob)
              void instaWorkflowApi.cancel(preview.activePreviewJob);
          }}
        />
      </div>
    </div>
  );
};
