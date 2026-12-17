// AiGenerateModal.tsx — Modal for generating song content via external LLM
//
// Lets the user pick an LLM provider/model, enter a subject and genre/style,
// and generates lyrics + caption + metadata in one shot. Results populate
// the CreatePanel form fields.
//
// Uses the same /api/inspire/llm endpoint that InstaGen uses, so zero
// backend changes required.

import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { X, Sparkles, Dice5, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { runLlmInspire, generateRandomSubject, type InspireProvider } from '@/services/inspireApi';
import { VOCAL_LANGUAGES } from '@/constants/languages';
// The studios area's provider list: Insta-Gen reads the same cache entry.
import { inspireProvidersOptions } from '@/queries/studios/resources';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { QueryError } from '@/components/shared/feedback/QueryError';
import { readJsonString, writeJson } from '@/utils/storage/storageJson';
import { useEscapeKey } from '@/hooks/useEscapeKey';

// ── Result type for the parent callback ──────────────────────────────────
export interface AiGenerateResult {
  caption: string;
  lyrics: string;
  title: string;
  subject: string;
  bpm: number;
  keyScale: string;
  timeSignature: string;
  duration: number;
  vocalLanguage: string;
}

// ── Props ────────────────────────────────────────────────────────────────
interface AiGenerateModalProps {
  isOpen: boolean;
  onClose: () => void;
  onResult: (result: AiGenerateResult) => void;
}

// ── localStorage keys for persisting provider/model selection ─────────
const STORAGE_KEY_PROVIDER = 'hs-customgen-ai-provider';
const STORAGE_KEY_MODEL = 'hs-customgen-ai-model';

function loadPersisted(key: string): string {
  return readJsonString(key);
}
function savePersisted(key: string, value: string) {
  writeJson(key, value);
}

// ── Component ────────────────────────────────────────────────────────────
export const AiGenerateModal: React.FC<AiGenerateModalProps> = ({ isOpen, onClose, onResult }) => {
  useTranslation();

  // ── Provider state ──
  const providersQuery = useQuery({ ...inspireProvidersOptions(), enabled: isOpen });
  const providers = useMemo<InspireProvider[]>(
    () => (providersQuery.data ?? []).filter((p) => p.available),
    [providersQuery.data],
  );
  const providersLoading = providersQuery.isPending;
  const [selectedProvider, setSelectedProvider] = useState(() =>
    loadPersisted(STORAGE_KEY_PROVIDER),
  );
  const [selectedModel, setSelectedModel] = useState(() => loadPersisted(STORAGE_KEY_MODEL));

  // ── Form state ──
  const [subject, setSubject] = useState('');
  const [genreText, setGenreText] = useState('');
  const [language, setLanguage] = useState('en');

  // ── Submission state ──
  const [loadingStage, setLoadingStage] = useState('');

  // ── Auto-select the first provider if none persisted or it is unavailable ──
  // The pick is derived during render, so the panel never paints a provider it
  // cannot use; persisting it is a write, so it stays in an effect.
  const autoProvider =
    isOpen && providers.length > 0 && !providers.some((p) => p.id === selectedProvider)
      ? providers[0]
      : null;
  if (autoProvider && autoProvider.id !== selectedProvider) {
    setSelectedProvider(autoProvider.id);
    setSelectedModel(autoProvider.default_model);
  }
  useEffect(() => {
    if (!autoProvider) return;
    savePersisted(STORAGE_KEY_PROVIDER, autoProvider.id);
    savePersisted(STORAGE_KEY_MODEL, autoProvider.default_model);
  }, [autoProvider]);

  // ── Current provider's models ──
  const currentProvider = useMemo(
    () => providers.find((p) => p.id === selectedProvider),
    [providers, selectedProvider],
  );
  const models = currentProvider?.models || [];

  // ── Provider change handler ──
  const handleProviderChange = useCallback(
    (id: string) => {
      setSelectedProvider(id);
      savePersisted(STORAGE_KEY_PROVIDER, id);
      const prov = providers.find((p) => p.id === id);
      if (prov) {
        setSelectedModel(prov.default_model);
        savePersisted(STORAGE_KEY_MODEL, prov.default_model);
      }
    },
    [providers],
  );

  const handleModelChange = useCallback((model: string) => {
    setSelectedModel(model);
    savePersisted(STORAGE_KEY_MODEL, model);
  }, []);

  // ── Parse genre text into array ──
  const parseGenres = useCallback((text: string): string[] => {
    return text
      .split(/[,;]+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
  }, []);

  // ── Validation ──
  const canSubmit = useMemo(() => {
    if (!selectedProvider) return false;
    if (!subject.trim() && !genreText.trim()) return false;
    return true;
  }, [selectedProvider, subject, genreText]);

  // ── Random subject ──
  const randomSubjectMut = useMutation({
    mutationFn: () => {
      const genres = parseGenres(genreText);
      return generateRandomSubject(
        {
          provider: selectedProvider!,
          model: selectedModel || undefined,
          genres: genres.length > 0 ? genres : undefined,
        },
        { silent: true },
      );
    },
    onSuccess: (result) => setSubject(result),
  });
  const randomLoading = randomSubjectMut.isPending;

  // ── Submit ──
  const generateMut = useMutation({
    mutationFn: () => {
      const genres = parseGenres(genreText);
      const effectiveGenres = genres.length > 0 ? genres : ['any genre'];
      const effectiveSubject = subject.trim() || 'a creative and interesting topic of your choice';
      return runLlmInspire(
        {
          provider: selectedProvider!,
          model: selectedModel || undefined,
          genres: effectiveGenres,
          subject: effectiveSubject,
          language,
        },
        { silent: true },
      ).then((result) => ({ result, effectiveGenres, effectiveSubject }));
    },
    onSuccess: ({ result, effectiveGenres, effectiveSubject }) => {
      const aiResult: AiGenerateResult = {
        caption: result.caption || effectiveGenres.join(', '),
        lyrics: result.lyrics || '',
        title: result.title || '',
        subject: effectiveSubject,
        bpm: result.bpm || 0,
        keyScale: result.key || '',
        timeSignature: result.timeSignature || '',
        duration: result.duration || 0,
        vocalLanguage: language,
      };
      onResult(aiResult);
      onClose();
      // Reset form for next use (keep provider/model persisted)
      setSubject('');
      setGenreText('');
    },
  });
  const loading = generateMut.isPending;
  const error = randomSubjectMut.error?.message || generateMut.error?.message || '';

  const handleSubmit = useCallback(() => {
    if (!canSubmit || loading) return;
    setLoadingStage('Generating song with AI…');
    generateMut.mutate(undefined, {
      onSettled: () => setLoadingStage(''),
    });
  }, [canSubmit, loading, generateMut]);

  // ── Keyboard shortcuts ──
  useEscapeKey(onClose, isOpen && !loading);

  if (!isOpen) return null;

  // ── Shared input classes ──
  const inputClass =
    'w-full px-3 py-2.5 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-sm text-zinc-800 dark:text-zinc-200 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 focus:border-pink-500/50 focus:ring-1 focus:ring-pink-500/20 outline-none transition-colors';
  const labelClass =
    'block text-xs font-medium text-zinc-500 dark:text-zinc-400 uppercase tracking-wider mb-1.5';

  return (
    <>
      {/* Backdrop */}
      <div
        className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm"
        onClick={loading ? undefined : onClose}
      />

      {/* Modal */}
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
        <div
          className="w-full max-w-lg bg-zinc-50 dark:bg-zinc-900/95 rounded-2xl border border-zinc-200 dark:border-white/10 shadow-2xl pointer-events-auto overflow-hidden"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="flex items-center justify-between px-5 py-4 border-b border-zinc-200 dark:border-white/5">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-violet-500 to-pink-500 flex items-center justify-center">
                <Sparkles size={16} className="text-white" />
              </div>
              <div>
                <h3 className="text-base font-bold text-zinc-900 dark:text-white">
                  Generate with AI
                </h3>
                <p className="text-[11px] text-zinc-500">
                  Describe your song, let AI fill in the rest
                </p>
              </div>
            </div>
            <button
              onClick={onClose}
              disabled={loading}
              className="p-1.5 rounded-lg text-zinc-400 hover:text-zinc-600 dark:hover:text-zinc-200 hover:bg-zinc-200 dark:hover:bg-white/10 transition-colors disabled:opacity-50"
            >
              <X size={18} />
            </button>
          </div>

          {/* Body */}
          <div className="px-5 py-4 space-y-4 max-h-[60vh] overflow-y-auto">
            {/* Provider / Model */}
            <div>
              <ParamLabel
                label="LLM Provider"
                className={labelClass}
                info="Which configured LLM writes the caption, lyrics, title and metadata. Model picks which of that provider's models does the writing. Switching either changes the writing style and quality of what comes back, not what it is asked to write about."
              />
              {providersQuery.isError && providers.length === 0 ? (
                <QueryError
                  error={providersQuery.error}
                  onRetry={() => void providersQuery.refetch()}
                  compact
                />
              ) : providersLoading ? (
                <div className="flex items-center gap-2 text-xs text-zinc-500 py-2">
                  <Loader2 size={14} className="animate-spin" />
                  Loading providers…
                </div>
              ) : providers.length === 0 ? (
                <div className="text-xs text-amber-400 py-2">
                  ⚠ No LLM providers configured. Set up LM Studio, Ollama, or another
                  OpenAI-compatible API in Settings.
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-2">
                  <StyledSelect
                    accent="pink"
                    value={selectedProvider}
                    onChange={handleProviderChange}
                    options={providers.map((p) => ({ value: p.id, label: p.name }))}
                    disabled={loading}
                    title="LLM Provider"
                    className="w-full"
                  />
                  <StyledSelect
                    accent="pink"
                    value={selectedModel}
                    onChange={handleModelChange}
                    options={models.map((m) => ({ value: m, label: m }))}
                    placeholder="No models"
                    disabled={loading}
                    title="Model"
                    className="w-full"
                  />
                </div>
              )}
            </div>

            {/* Genre / Style */}
            <div>
              <ParamLabel
                label="Genre / Style"
                className={labelClass}
                info="Comma-separated genres and style descriptors, passed to the LLM to shape the caption it writes. More specific genres steer the caption more; leave it blank and the LLM picks its own."
              />
              <input
                type="text"
                className={inputClass}
                placeholder="e.g. indie folk, acoustic, dreamy female vocals"
                value={genreText}
                onChange={(e) => setGenreText(e.target.value)}
                disabled={loading}
              />
            </div>

            {/* Subject */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <ParamLabel
                  label="Song Subject"
                  className="text-xs font-medium text-zinc-500 dark:text-zinc-400 uppercase tracking-wider"
                  info="What the song should be about, given to the LLM as the writing prompt for the lyrics and caption. Leave it empty and the AI picks its own topic; Random asks the LLM to invent one that fits the genres above."
                />
                <button
                  onClick={() => randomSubjectMut.mutate()}
                  disabled={loading || randomLoading || !selectedProvider}
                  className="flex items-center gap-1 px-2 py-0.5 rounded-lg text-[10px] font-medium text-violet-400 hover:text-violet-300 hover:bg-violet-400/10 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                  data-tooltip="Generate a random subject"
                >
                  {randomLoading ? (
                    <Loader2 size={10} className="animate-spin" />
                  ) : (
                    <Dice5 size={10} />
                  )}
                  Random
                </button>
              </div>
              <textarea
                className={`${inputClass} resize-none`}
                placeholder="e.g. A night drive through empty streets, thinking about someone who left"
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                disabled={loading}
                rows={2}
              />
            </div>

            {/* Language */}
            <div>
              <ParamLabel
                label="Vocal Language"
                className={labelClass}
                info="The language the LLM writes the lyrics in. Changing it changes only the lyrics' language, not the genre, caption or subject."
              />
              <StyledSelect
                accent="pink"
                value={language}
                onChange={setLanguage}
                options={VOCAL_LANGUAGES.map((l) => ({ value: l.value, label: l.label }))}
                disabled={loading}
                className="w-full"
              />
            </div>

            {/* Error */}
            {error && (
              <div className="px-3 py-2 rounded-xl bg-red-500/10 border border-red-500/20 text-xs text-red-400">
                {error}
              </div>
            )}
          </div>

          {/* Footer */}
          <div className="px-5 py-4 border-t border-zinc-200 dark:border-white/5">
            <button
              onClick={handleSubmit}
              disabled={!canSubmit || loading || providers.length === 0}
              className="w-full flex items-center justify-center gap-2 py-3 rounded-xl bg-gradient-to-r from-violet-600 to-pink-600 hover:from-violet-500 hover:to-pink-500 text-white font-semibold text-sm transition-all duration-200 hover:shadow-lg hover:shadow-violet-500/20 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <Loader2 size={16} className="animate-spin" />
                  {loadingStage}
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  Generate Song
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </>
  );
};
