// AssistantPanel.tsx — AI Assistant sidebar with streaming chat
//
// Follows the same sidebar pattern as TerminalPanel.tsx. The transport, chat
// state and provider choice live in `useAssistantChat`; this file
// renders them, owns the scroll position and nothing else. The card and the
// thinking block are their own files.

import React, { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { X, Send, Trash2, Sparkles } from 'lucide-react';
import { SimpleMarkdown } from './SimpleMarkdown';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { extractThinkingAndResponse } from '@/services/assistantApi';
import { useAssistantChat } from './useAssistantChat';
import { ActionCard } from './ActionCard';
import { ThinkingBlock } from './ThinkingBlock';
import './AssistantPanel.css';

interface AssistantPanelProps {
  onClose: () => void;
  activeView?: string;
}

export const AssistantPanel: React.FC<AssistantPanelProps> = ({ onClose, activeView }) => {
  const { t } = useTranslation();
  const {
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
  } = useAssistantChat(activeView);

  const scrollRef = useRef<HTMLDivElement>(null);

  // ── Auto-scroll ──
  useEffect(() => {
    requestAnimationFrame(() => {
      if (scrollRef.current) {
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      }
    });
  }, [messages, streamingText]);

  return (
    <div className="assistant-panel">
      {providersQuery.error && (
        <div role="alert" className="text-sm text-red-500">
          {providersQuery.error?.message}
        </div>
      )}
      {/* Header */}
      <div className="assistant-header">
        <div className="assistant-header-left">
          <Sparkles size={14} style={{ color: 'rgba(139, 92, 246, 0.7)' }} />
          <span className="assistant-title">Assistant</span>
        </div>
        <div className="assistant-header-actions">
          <button onClick={handleClear} className="assistant-header-btn" aria-label="Clear chat" data-tooltip="Clear chat">
            <Trash2 size={12} />
          </button>
          <button onClick={onClose} className="assistant-header-btn" aria-label="Close assistant" data-tooltip="Close assistant">
            <X size={12} />
          </button>
        </div>
      </div>

      {/* Provider & model selectors */}
      <div className="flex items-center gap-2 px-3 py-2 border-b border-zinc-200 dark:border-white/5 bg-zinc-50/80 dark:bg-zinc-900/50">
        <div className="flex-1 min-w-0">
          <ParamLabel
            label="Provider"
            className="block text-[10px] font-medium text-zinc-500 uppercase tracking-wider mb-1"
            info="Which configured LLM answers your messages. Only providers the app can currently reach are selectable; the rest show as unavailable. Set providers up under Settings > AI Services."
          />
          <StyledSelect
            accent="violet"
            value={selectedProvider}
            onChange={handleProviderChange}
            disabled={providers.length === 0}
            placeholder="Loading..."
            options={providers.map((p) => ({
              value: p.id,
              label: p.name + (!p.available ? ' (unavailable)' : ''),
              disabled: !p.available,
            }))}
            className="w-full"
          />
        </div>
        <div className="flex-1 min-w-0">
          <ParamLabel
            label="Model"
            className="block text-[10px] font-medium text-zinc-500 uppercase tracking-wider mb-1"
            info="Which model of the selected provider answers your messages. Defaults to the provider's default model when you switch providers."
          />
          <StyledSelect
            accent="violet"
            value={selectedModel}
            onChange={setSelectedModel}
            placeholder="Default"
            options={
              availableModels.length > 0
                ? availableModels.map((m) => ({ value: m, label: m }))
                : [{ value: '', label: 'Default' }]
            }
            className="w-full"
          />
        </div>
      </div>

      {/* Messages or welcome screen */}
      {messages.length === 0 && !isStreaming ? (
        <div className="assistant-welcome">
          <div className="assistant-welcome-icon">✨</div>
          <div className="assistant-welcome-title">{t('assistant.title', 'HOT-Step Assistant')}</div>
          <div className="assistant-welcome-subtitle">
            {t(
              'assistant.welcome',
              'I can help you configure settings, recommend presets, troubleshoot issues, and adjust parameters directly.',
            )}
          </div>
          <div className="assistant-welcome-suggestions">
            <button
              className="assistant-suggestion-btn"
              onClick={() => handleSuggestion('Set me up for lo-fi hip hop')}
            >
              🎵 Set me up for lo-fi hip hop
            </button>
            <button
              className="assistant-suggestion-btn"
              onClick={() => handleSuggestion('What solver should I use for clean vocals?')}
            >
              🎤 Best solver for clean vocals?
            </button>
            <button
              className="assistant-suggestion-btn"
              onClick={() =>
                handleSuggestion('Review my current settings and suggest improvements')
              }
            >
              🔧 Review my current settings
            </button>
            <button
              className="assistant-suggestion-btn"
              onClick={() => handleSuggestion('How do I reduce metallic artifacts?')}
            >
              🔇 Fix metallic artifacts
            </button>
          </div>
        </div>
      ) : (
        <div className="assistant-messages" ref={scrollRef}>
          {messages.map((msg) => {
            // Extract thinking for assistant messages
            const parsed =
              msg.role === 'assistant' && msg.rawContent
                ? extractThinkingAndResponse(msg.rawContent)
                : null;

            return (
              <React.Fragment key={msg.id}>
                {/* Thinking block (collapsible) */}
                {parsed?.thinking && (
                  <ThinkingBlock thinking={parsed.thinking} isStreaming={false} />
                )}

                {/* Message bubble */}
                <div className={`assistant-msg assistant-msg--${msg.role}`}>
                  {msg.role === 'assistant' ? (
                    <SimpleMarkdown content={msg.content} />
                  ) : (
                    msg.content
                  )}
                </div>

                {/* Action card */}
                {msg.role === 'assistant' && msg.actions && msg.actions.length > 0 && (
                  <ActionCard
                    actions={msg.actions}
                    appliedKeys={msg.appliedKeys || new Set()}
                    onApplySelected={(selectedActions) => handleApply(msg.id, selectedActions)}
                    previewActions={previewActions}
                  />
                )}
              </React.Fragment>
            );
          })}

          {/* Streaming message */}
          {isStreaming &&
            streamingText &&
            (() => {
              const parsed = extractThinkingAndResponse(streamingText);
              const isStillThinking = parsed.thinking && !parsed.response;
              return (
                <>
                  {parsed.thinking && (
                    <ThinkingBlock
                      thinking={parsed.thinking}
                      isStreaming={isStillThinking || false}
                    />
                  )}
                  {parsed.response && (
                    <div className="assistant-msg assistant-msg--assistant assistant-msg--streaming">
                      <SimpleMarkdown content={parsed.response} />
                      <span className="assistant-cursor" />
                    </div>
                  )}
                  {!parsed.response && !parsed.thinking && (
                    <div className="assistant-msg assistant-msg--assistant assistant-msg--streaming">
                      <span className="assistant-cursor" />
                    </div>
                  )}
                </>
              );
            })()}

          {/* Streaming but no text yet */}
          {isStreaming && !streamingText && (
            <div className="assistant-msg assistant-msg--assistant assistant-msg--streaming">
              <span className="assistant-cursor" />
            </div>
          )}
        </div>
      )}

      {/* Input bar */}
      <div className="assistant-input-bar">
        <textarea
          ref={inputRef}
          className="assistant-input"
          value={input}
          onChange={handleInputChange}
          onKeyDown={handleKeyDown}
          placeholder={
            isStreaming ? 'Waiting for response...' : 'Ask about settings, request a preset...'
          }
          disabled={isStreaming}
          rows={1}
        />
        <button
          className="assistant-send-btn"
          onClick={handleSend}
          disabled={isStreaming || !input.trim() || !selectedProvider}
          aria-label="Send message" data-tooltip="Send message"
        >
          <Send size={16} />
        </button>
      </div>
    </div>
  );
};
