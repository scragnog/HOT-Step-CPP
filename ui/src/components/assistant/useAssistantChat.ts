// useAssistantChat.ts — the assistant's transport, chat state and provider choice.
//
// Split out of `AssistantPanel`: the panel rendered a chat while also
// owning the SSE request, the abort, the provider/model selection and the
// action application. The transport and the state it feeds now live here, so
// the panel is rendering only — and a second assistant surface would reuse this
// hook rather than copy the stream handling again.
//
// Content fields are read through the shared storage helper (`readJson`), not a
// local `JSON.parse` wrapper: they are the same keys the Create panel writes.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { logDebug } from '@/utils/log';
import { readJson } from '@/utils/storage/storageJson';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { usePersistedState } from '@/hooks/usePersistedState';
import { useAssistantActions } from '@/hooks/useAssistantActions';
import { assistantProvidersOptions } from '@/queries/studios/resources';
import {
  chatStream,
  parseActions,
  stripActionBlocks,
  stripThinkingBlocks,
  type AssistantAction,
  type ChatMessage,
} from '@/services/assistantApi';

export interface DisplayMessage {
  id: number;
  role: 'user' | 'assistant' | 'error';
  content: string;
  /** Original LLM output (with thinking tags) for re-parsing. */
  rawContent?: string;
  actions?: AssistantAction[];
  /** Tracks which action keys have been applied. */
  appliedKeys?: Set<string>;
}

let messageIdCounter = 0;

/** The settings snapshot the model is asked to reason about. */
function readCurrentSettings(activeView: string | undefined) {
  return {
    ...useGlobalParamsStore.getState().getGlobalParams(),
    _activeView: activeView || 'create',
    caption: readJson('hs-caption', ''),
    lyrics: readJson('hs-lyrics', ''),
    instrumental: readJson('hs-instrumental', false),
    bpm: readJson('hs-bpm', 0),
    duration: readJson('hs-duration', -1),
    keyScale: readJson('hs-keyScale', ''),
    timeSignature: readJson('hs-timeSignature', ''),
    vocalLanguage: readJson('hs-vocalLanguage', 'en'),
  };
}

export function useAssistantChat(activeView?: string) {
  const providersQuery = useQuery(assistantProvidersOptions());
  const providers = useMemo(() => providersQuery.data ?? [], [providersQuery.data]);
  const [selectedProvider, setSelectedProvider] = usePersistedState('hs-assistant-provider', '');
  const [selectedModel, setSelectedModel] = usePersistedState('hs-assistant-model', '');

  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState('');

  const abortRef = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const { applyActions, previewActions } = useAssistantActions();

  // Seed the provider/model once the catalogue arrives, and keep them when the
  // user has already chosen.
  useEffect(() => {
    if (!selectedProvider) {
      const first = providersQuery.data?.find((provider) => provider.available);
      if (first) {
        setSelectedProvider(first.id);
        setSelectedModel(first.default_model);
      }
    }
  }, [providersQuery.data, selectedProvider, setSelectedProvider, setSelectedModel]);

  const currentProvider = providers.find((p) => p.id === selectedProvider);
  const availableModels = currentProvider?.models || [];

  // When provider changes, auto-select its default model
  const handleProviderChange = useCallback(
    (providerId: string) => {
      setSelectedProvider(providerId);
      const p = providers.find((pr) => pr.id === providerId);
      if (p) setSelectedModel(p.default_model);
    },
    [providers, setSelectedProvider, setSelectedModel],
  );

  const buildHistory = useCallback((): ChatMessage[] => {
    return messages
      .filter((m) => m.role === 'user' || m.role === 'assistant')
      .map((m) => ({
        role: m.role as 'user' | 'assistant',
        content: m.content,
      }));
  }, [messages]);

  const handleSend = useCallback(() => {
    const text = input.trim();
    if (!text || isStreaming || !selectedProvider) return;

    const userMsg: DisplayMessage = {
      id: ++messageIdCounter,
      role: 'user',
      content: text,
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput('');
    setIsStreaming(true);
    setStreamingText('');

    const abort = chatStream(
      {
        message: text,
        history: buildHistory(),
        currentSettings: readCurrentSettings(activeView),
        provider: selectedProvider,
        model: selectedModel || undefined,
      },
      (chunk) => {
        setStreamingText((prev) => prev + chunk);
      },
      (fullText) => {
        // Parse actions from the clean (non-thinking) text
        const cleanText = stripThinkingBlocks(fullText);
        const actions = parseActions(cleanText);
        const displayContent = stripActionBlocks(cleanText);

        const assistantMsg: DisplayMessage = {
          id: ++messageIdCounter,
          role: 'assistant',
          content: displayContent,
          rawContent: fullText, // keep raw for thinking extraction
          actions: actions.length > 0 ? actions : undefined,
        };
        setMessages((prev) => [...prev, assistantMsg]);
        setStreamingText('');
        setIsStreaming(false);
      },
      (error) => {
        const errorMsg: DisplayMessage = {
          id: ++messageIdCounter,
          role: 'error',
          content: error,
        };
        setMessages((prev) => [...prev, errorMsg]);
        setStreamingText('');
        setIsStreaming(false);
      },
    );

    abortRef.current = abort;
  }, [activeView, buildHistory, input, isStreaming, selectedModel, selectedProvider]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend],
  );

  const handleApply = useCallback(
    (msgId: number, actions: AssistantAction[]) => {
      const count = applyActions(actions);
      logDebug('AssistantPanel', `Applied ${count} setting changes`);
      const newKeys = new Set(actions.map((a) => a.set));
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? { ...m, appliedKeys: new Set([...(m.appliedKeys || []), ...newKeys]) }
            : m,
        ),
      );
    },
    [applyActions],
  );

  const handleClear = useCallback(() => {
    if (isStreaming && abortRef.current) {
      abortRef.current.abort();
    }
    setMessages([]);
    setStreamingText('');
    setIsStreaming(false);
  }, [isStreaming]);

  const handleSuggestion = useCallback((text: string) => {
    setInput(text);
    // Focus the input after setting
    requestAnimationFrame(() => inputRef.current?.focus());
  }, []);

  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 120)}px`;
  }, []);

  return {
    providersQuery,
    providers,
    selectedProvider,
    selectedModel,
    setSelectedModel,
    availableModels,
    handleProviderChange,
    messages,
    input,
    isStreaming,
    streamingText,
    inputRef,
    handleSend,
    handleKeyDown,
    handleApply,
    handleClear,
    handleSuggestion,
    handleInputChange,
    previewActions,
  };
}
