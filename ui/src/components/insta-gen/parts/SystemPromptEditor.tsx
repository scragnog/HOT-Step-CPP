// SystemPromptEditor.tsx — the collapsible system prompt for Lyrics + AI, with
// its save and reset actions.
//
// Split out of `InstaGenPanel.tsx`. All state and both async actions come from
// `hooks/usePromptEditor.ts`; this only draws them.

import React from 'react';
import { ChevronDown, ChevronRight, Code2, RotateCcw, Save } from 'lucide-react';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import type { PromptEditor } from '../hooks/usePromptEditor';

export const SystemPromptEditor: React.FC<{ editor: PromptEditor }> = ({ editor }) => (
  <div className="rounded-xl border border-zinc-200 dark:border-white/5 overflow-hidden">
    <button
      onClick={editor.toggle}
      className="w-full flex items-center justify-between px-3 py-2 text-xs font-medium text-zinc-500 dark:text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-300 hover:bg-zinc-50 dark:hover:bg-white/[0.02] transition-colors"
    >
      <span className="flex items-center gap-1.5">
        <Code2 size={12} className="text-cyan-400" />
        <ParamLabel
          label="System Prompt"
          info="The system prompt sent to the external LLM when it writes lyrics in Lyrics + AI mode. Save stores your edited version as a custom prompt used from then on; Reset discards it and restores the built-in default."
          className="text-xs font-medium text-zinc-500 dark:text-zinc-400"
        />
        {editor.isCustom && (
          <span className="text-[9px] text-cyan-400 bg-cyan-400/10 px-1 rounded">custom</span>
        )}
        {editor.dirty && (
          <span className="text-[9px] text-amber-400 bg-amber-400/10 px-1 rounded">unsaved</span>
        )}
      </span>
      {editor.open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
    </button>
    {editor.open && (
      <div className="border-t border-zinc-200 dark:border-white/5">
        <textarea
          value={editor.content}
          onChange={(e) => editor.setContent(e.target.value)}
          className="w-full h-48 p-3 bg-black/10 dark:bg-black/30 text-xs text-zinc-700 dark:text-zinc-300 font-mono leading-relaxed resize-y focus:outline-none"
          spellCheck={false}
          placeholder="Loading prompt..."
        />
        <div className="flex items-center justify-between px-3 py-1.5 bg-zinc-50 dark:bg-white/[0.02]">
          <div className="flex items-center gap-1">
            {editor.isCustom && (
              <button
                onClick={editor.reset}
                className="flex items-center gap-1 px-2 py-1 rounded text-[10px] text-zinc-500 dark:text-zinc-400 hover:text-zinc-700 dark:hover:text-zinc-200 hover:bg-white/5 transition-colors"
              >
                <RotateCcw size={10} /> Reset
              </button>
            )}
          </div>
          <button
            disabled={!editor.dirty || editor.saving}
            onClick={editor.save}
            className="flex items-center gap-1 px-2.5 py-1 rounded text-[10px] font-medium bg-cyan-500 text-black hover:bg-cyan-400 disabled:opacity-30 transition-all"
          >
            <Save size={10} />
            {editor.saving ? 'Saving…' : 'Save'}
          </button>
        </div>
      </div>
    )}
  </div>
);
