// ActionCard.tsx — the assistant's suggested setting changes, with a diff.
//
// Split out of AssistantPanel so the panel renders a chat and this
// file owns one card's presentation. Applying is delegated: the panel knows the
// message id, this file only reports the actions the user accepted.

import type React from 'react';
import { ArrowRight, Check, Sparkles } from 'lucide-react';
import type { ActionDiff } from '@/hooks/useAssistantActions';
import type { AssistantAction } from '@/services/assistantApi';

interface ActionCardProps {
  actions: AssistantAction[];
  appliedKeys: Set<string>;
  onApplySelected: (actions: AssistantAction[]) => void;
  previewActions: (actions: AssistantAction[]) => ActionDiff[];
}

/** Format a setting value for the diff row. */
function fmt(v: unknown): string {
  if (v === undefined || v === null) return '—';
  if (typeof v === 'boolean') return v ? 'ON' : 'OFF';
  return String(v);
}

export const ActionCard: React.FC<ActionCardProps> = ({
  actions,
  appliedKeys,
  onApplySelected,
  previewActions,
}) => {
  const diffs = previewActions(actions);
  const allApplied = actions.every((a) => appliedKeys.has(a.set));
  const unapplied = actions.filter((a) => !appliedKeys.has(a.set));

  return (
    <div className="assistant-action-card">
      <div className="assistant-action-card-title">
        <Sparkles size={11} />
        Suggested Changes
      </div>
      <div className="assistant-action-diff">
        {diffs.map((d) => {
          const isApplied = appliedKeys.has(d.key);
          const action = actions.find((a) => a.set === d.key);
          return (
            <div
              key={d.key}
              className={`assistant-action-row ${isApplied ? 'assistant-action-row--applied' : ''}`}
            >
              <span className="assistant-action-label">{d.label}</span>
              <span className="assistant-action-from">{fmt(d.from)}</span>
              <ArrowRight size={10} className="assistant-action-arrow" />
              <span className="assistant-action-to">{fmt(d.to)}</span>
              <span className="assistant-action-row-btn-area">
                {isApplied ? (
                  <span className="assistant-action-applied-badge">
                    <Check size={10} />
                  </span>
                ) : action ? (
                  <button
                    className="assistant-action-apply-one"
                    onClick={() => onApplySelected([action])}
                    data-tooltip={`Apply ${d.label}`}
                  >
                    Apply
                  </button>
                ) : null}
              </span>
            </div>
          );
        })}
      </div>
      <div className="assistant-action-buttons">
        {allApplied ? (
          <button className="assistant-apply-btn assistant-apply-btn--applied" disabled>
            <span
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '4px',
                justifyContent: 'center',
              }}
            >
              <Check size={12} /> All Applied
            </span>
          </button>
        ) : (
          <button className="assistant-apply-btn" onClick={() => onApplySelected(unapplied)}>
            Apply All ({unapplied.length})
          </button>
        )}
      </div>
    </div>
  );
};
