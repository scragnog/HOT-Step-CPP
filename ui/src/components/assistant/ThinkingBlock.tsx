// ThinkingBlock.tsx — a model's reasoning, collapsed until streaming.
//
// Split out of AssistantPanel. It is presentation only: the panel
// decides whether the text is still being written, this file draws it.

import type React from 'react';

interface ThinkingBlockProps {
  thinking: string;
  isStreaming: boolean;
}

export const ThinkingBlock: React.FC<ThinkingBlockProps> = ({ thinking, isStreaming }) => (
  <details className="assistant-thinking" open={isStreaming}>
    <summary className="assistant-thinking-summary">
      <svg
        className="thinking-chevron"
        width="10"
        height="10"
        viewBox="0 0 10 10"
        fill="currentColor"
      >
        <path
          d="M3 1.5L7 5L3 8.5"
          stroke="currentColor"
          strokeWidth="1.5"
          fill="none"
          strokeLinecap="round"
        />
      </svg>
      <span className={isStreaming ? 'assistant-thinking-label' : ''}>
        💭 {isStreaming ? 'Thinking...' : 'Thought process'}
      </span>
    </summary>
    <div className="assistant-thinking-content">
      {thinking}
      {isStreaming && <span className="assistant-cursor" />}
    </div>
  </details>
);
