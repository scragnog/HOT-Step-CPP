// ChipEditor.tsx — the chip's text box, opened on a double-click or F2.
//
// Retyping a misheard word used to mean selecting it and then finding the word
// field in the toolbar above: two targets for one word. Editing on the chip is
// the same correction with the pointer already on the word. The row's field
// stays for a clean single-word edit and for keyboard-only use.
import React, { useEffect, useRef, useState } from 'react';

export interface ChipEditorProps {
  text: string;
  left: number;
  top: number;
  width: number;
  label: string;
  onCommit: (text: string) => void;
  onCancel: () => void;
}

export const ChipEditor: React.FC<ChipEditorProps> = ({
  text,
  left,
  top,
  width,
  label,
  onCommit,
  onCancel,
}) => {
  const [draft, setDraft] = useState(text);
  const cancelled = useRef(false);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    ref.current?.focus();
    ref.current?.select();
  }, []);

  const commit = () => {
    const next = draft.replace(/\s+/g, ' ').trim();
    if (next && next !== text) onCommit(next);
    else onCancel();
  };

  return (
    <input
      ref={ref}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        if (!cancelled.current) commit();
      }}
      onPointerDown={(e) => e.stopPropagation()}
      onKeyDown={(e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          e.currentTarget.blur();
        }
        if (e.key === 'Escape') {
          cancelled.current = true;
          e.preventDefault();
          onCancel();
        }
      }}
      aria-label={label}
      className="pointer-events-auto absolute z-40 h-[22px] rounded border border-pink-400 bg-white px-1 text-[10px] text-zinc-900 shadow outline-none dark:bg-zinc-900 dark:text-zinc-100"
      style={{ left, top, width }}
    />
  );
};

