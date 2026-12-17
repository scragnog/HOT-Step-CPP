// ProjectList.tsx — the Song Builder's first screen: start a song or reopen one.
//
// It renders the new-project form and the existing projects; the form values
// come from `useSongBuilderDraft` and every action is the studio's (it owns the
// mutations and the query cache), so this file holds markup only.
//

import React from 'react';
import { Layers, Loader2, Music, Plus, Trash2 } from 'lucide-react';
import type { BuilderProject } from '@/services/api';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { errorMessage } from '@/utils/format/errorMessage';
import { plural } from '@/utils/format/plural';
import { KEY_SIGNATURES, TIME_SIGNATURES } from '../constants';
import { keyLabel, keyOption } from '@/utils/abc/keyScale';

/** The new-song form's values, owned by `useSongBuilderDraft`. */
interface NewSongForm {
  title: string;
  style: string;
  /** 0 = Auto. */
  bpm: number;
  /** '' = Auto. */
  keyScale: string;
  /** '' = Auto. */
  timeSignature: string;
}

export interface ProjectListProps {
  form: NewSongForm;
  onChangeForm: {
    title: (value: string) => void;
    style: (value: string) => void;
    bpm: (value: number) => void;
    keyScale: (value: string) => void;
    timeSignature: (value: string) => void;
  };
  creating: boolean;
  onCreate: () => void;
  projects: BuilderProject[];
  error: unknown;
  onOpen: (id: string) => void;
  /** Whether any delete is in flight: a second one is refused while it runs. */
  deleting: boolean;
  /** The project whose delete is in flight, dimmed while it runs. */
  deletingId: string | null;
  onDelete: (id: string) => void;
}

export const ProjectList: React.FC<ProjectListProps> = ({
  form,
  onChangeForm,
  creating,
  onCreate,
  projects,
  error,
  onOpen,
  deleting,
  deletingId,
  onDelete,
}) => (
  <div className="flex flex-col w-full h-full bg-zinc-50 dark:bg-suno overflow-y-auto p-6">
    <div className="max-w-3xl mx-auto w-full">
      <div className="flex items-center gap-3 mb-6">
        <div className="w-10 h-10 rounded-xl bg-pink-500/15 flex items-center justify-center">
          <Layers size={20} className="text-pink-400" />
        </div>
        <div>
          <h1 className="text-xl font-bold text-white">Song Builder</h1>
          <p className="text-xs text-zinc-500">
            Build a song section by section — generate options, pick the best, extend.
          </p>
        </div>
      </div>

      {/* New project */}
      <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-4 mb-6">
        <h2 className="text-sm font-semibold text-white mb-3">New song</h2>
        <div className="space-y-2">
          <input
            value={form.title}
            onChange={(e) => onChangeForm.title(e.target.value)}
            placeholder="Song title"
            className="w-full px-3 py-2 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
          />
          <input
            value={form.style}
            onChange={(e) => onChangeForm.style(e.target.value)}
            placeholder="Style / caption (e.g. dreamy synthpop, female vocals)"
            className="w-full px-3 py-2 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
          />
          <div className="grid grid-cols-3 gap-2">
            <div>
              <ParamLabel
                label="BPM"
                className="block text-[10px] text-zinc-500 mb-1"
                meta="default Auto · range 0-300"
                info="Sets the song's tempo. Auto (0, the default) lets the model pick its own tempo. Once you choose the first section, an unset BPM backfills from that section's audio automatically, and later sections' bar-based lengths convert against whichever BPM ends up set."
              />
              <input
                type="number"
                min={0}
                max={300}
                value={form.bpm || ''}
                placeholder="Auto"
                onChange={(e) => onChangeForm.bpm(parseInt(e.target.value, 10) || 0)}
                className="w-full px-2 py-1.5 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
              />
            </div>
            <div>
              <ParamLabel
                label="Key"
                className="block text-[10px] text-zinc-500 mb-1"
                info="Sets the song's key/scale. Auto (the default) lets the model pick its own key. Once you choose the first section, an unset key backfills from that section's audio automatically."
              />
              <StyledSelect
                accent="pink"
                value={keyOption(form.keyScale)}
                onChange={onChangeForm.keyScale}
                options={KEY_SIGNATURES.map((k) => ({ value: k, label: keyLabel(k) || 'Auto' }))}
                className="w-full"
              />
            </div>
            <div>
              <ParamLabel
                label="Time sig"
                className="block text-[10px] text-zinc-500 mb-1"
                info="Sets the song's time signature, which controls how many beats count as one bar when a section's length is set in bars. Auto (the default) lets the model pick its own time signature."
              />
              <StyledSelect
                accent="pink"
                value={form.timeSignature}
                onChange={onChangeForm.timeSignature}
                options={TIME_SIGNATURES.map((t) => ({ value: t, label: t || 'Auto' }))}
                className="w-full"
              />
            </div>
          </div>
          <button
            onClick={onCreate}
            disabled={creating}
            className="w-full px-3 py-2 rounded-lg bg-pink-500 hover:bg-pink-400 text-white text-sm font-medium flex items-center justify-center gap-2 transition-colors disabled:opacity-50"
          >
            {creating ? <Loader2 size={16} className="animate-spin" /> : <Plus size={16} />} Start
            building
          </button>
        </div>
      </div>

      {/* Existing projects */}
      <h2 className="text-sm font-semibold text-zinc-400 mb-2">Your songs</h2>
      {error != null && (
        <div role="alert" className="text-sm text-red-500">
          {errorMessage(error)}
        </div>
      )}
      {projects.length === 0 ? (
        <p className="text-xs text-zinc-600 py-6 text-center">No songs yet — start one above.</p>
      ) : (
        <div className="space-y-2">
          {projects.map((p) => (
            <button
              key={p.id}
              onClick={() => onOpen(p.id)}
              className="w-full text-left px-4 py-3 rounded-xl bg-white/[0.03] border border-white/5 hover:border-pink-500/30 hover:bg-white/[0.05] transition-colors flex items-center gap-3"
            >
              <Music size={16} className="text-pink-400 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <div className="text-sm text-white truncate">{p.title}</div>
                <div className="text-[11px] text-zinc-500 truncate">
                  {p.style || 'No style set'}
                </div>
              </div>
              <span className="text-[11px] text-zinc-600">
                {p.section_count ?? 0} {plural(p.section_count ?? 0, 'section')}
              </span>
              <Trash2
                size={14}
                className={`text-zinc-600 hover:text-red-400${deletingId === p.id ? ' opacity-40' : ''}`}
                onClick={(e) => {
                  e.stopPropagation();
                  if (deleting) return;
                  onDelete(p.id);
                }}
              />
            </button>
          ))}
        </div>
      )}
    </div>
  </div>
);
