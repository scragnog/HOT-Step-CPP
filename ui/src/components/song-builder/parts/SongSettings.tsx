// SongSettings.tsx — the song-wide settings strip (style, BPM, key, time sig).
//
// The open project is the source of truth: the studio patches the query cache
// on change and persists on blur. This part only owns the markup, so the two
// legs of that save stay where the mutation lives.
//

import React from 'react';
import type { BuilderProject } from '@/services/api';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { KEY_SIGNATURES, TIME_SIGNATURES } from '../constants';
import { keyLabel, keyOption } from '@/utils/abc/keyScale';

export interface SongSettingsProps {
  project: BuilderProject;
  /** A save is in flight; the fields are disabled until it lands. */
  saving: boolean;
  /** Optimistic field edit, applied to the cached project. */
  onChange: (patch: Partial<BuilderProject>) => void;
  /** Persist the edited field(s) — called on blur and on select change. */
  onSave: (patch: Record<string, unknown>) => void;
}

export const SongSettings: React.FC<SongSettingsProps> = ({
  project,
  saving,
  onChange,
  onSave,
}) => {
  const bpm = project.bpm || 0;

  return (
    <div>
      <h3 className="text-xs font-semibold text-zinc-400 uppercase tracking-wide mb-2">
        Song settings
      </h3>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
        <div className="col-span-2 sm:col-span-1">
          <ParamLabel
            label="Style"
            className="block text-[10px] text-zinc-500 mb-1"
            info="The style/caption prompt shared by every section of this song. Set at project creation and editable here at any time; each new section's generation uses whatever is saved."
          />
          <input
            value={project.style || ''}
            disabled={saving}
            onChange={(e) => onChange({ style: e.target.value })}
            onBlur={(e) => onSave({ style: e.target.value })}
            placeholder="Style / caption"
            className="w-full px-2 py-1.5 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
          />
        </div>
        <div>
          <ParamLabel
            label="BPM"
            className="block text-[10px] text-zinc-500 mb-1"
            meta="default Auto · range 0-300"
            info="Sets the song's tempo. Auto (0, the default) lets the model pick its own tempo and sizes sections in seconds instead of bars. Once the first section is chosen, an unset BPM backfills from that section's audio automatically."
          />
          <input
            type="number"
            min={0}
            max={300}
            value={project.bpm || ''}
            placeholder="Auto"
            disabled={saving}
            onChange={(e) => onChange({ bpm: parseInt(e.target.value, 10) || 0 })}
            onBlur={(e) => onSave({ bpm: parseInt(e.target.value, 10) || 0 })}
            className="w-full px-2 py-1.5 rounded-lg bg-black/20 border border-white/10 text-sm text-white placeholder-zinc-600 focus:outline-none focus:border-pink-500"
          />
        </div>
        <div>
          <ParamLabel
            label="Key"
            className="block text-[10px] text-zinc-500 mb-1"
            info="Sets the song's key/scale. Auto (the default) lets the model pick its own key. Once the first section is chosen, an unset key backfills from that section's audio automatically."
          />
          <StyledSelect
            accent="pink"
            value={keyOption(project.key_scale || '')}
            disabled={saving}
            onChange={(v) => onSave({ keyScale: v })}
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
            value={project.time_signature || ''}
            disabled={saving}
            onChange={(v) => onSave({ timeSignature: v })}
            options={TIME_SIGNATURES.map((t) => ({ value: t, label: t || 'Auto' }))}
            className="w-full"
          />
        </div>
      </div>
      {bpm > 0 ? (
        <p className="text-[10px] text-zinc-600 mt-1.5">
          Established on the first section; later sections inherit tempo/key from the audio they
          extend.
        </p>
      ) : (
        <p className="text-[10px] text-amber-500/70 mt-1.5">
          Set a BPM to size sections by bars. With Auto, the model picks tempo and sections are
          sized in seconds.
        </p>
      )}
    </div>
  );
};
