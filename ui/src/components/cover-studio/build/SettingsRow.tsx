import { useState } from 'react';
import {
  ChevronDown,
  Lock,
} from 'lucide-react';

import { EditableSlider } from '@/components/shared/controls/EditableSlider';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { CoverArStrength } from './Yue2CoverPanel';
import { transposeKey } from '@/components/cover-studio/source/coverStudioUtils';
import { settingsSummary, type BuildSettings } from './yue2BuildModel';

/** The build's cover settings in one row.
 *
 * Before a build exists they are the Prepare page's and change at once.
 * A build has its own: edits wait for Apply, which rebuilds the build's
 * request before its first keep and starts a fresh build after it.
 */
export function SettingsRow({
  value,
  onApply,
  build,
  kept,
  disabled,
  keyLabel,
  sourceBpm,
  cover,
}: {
  value: BuildSettings;
  onApply: (settings: BuildSettings) => void;
  build: boolean;
  kept: boolean;
  disabled: boolean;
  keyLabel: string;
  sourceBpm: number;
  cover: boolean;
}) {
  const saved = JSON.stringify(value);
  const [draft, setDraft] = useState(value);
  // A new saved value (a fresh build, an Apply) replaces the draft during render.
  // `value` is what produced `saved`, so reseeding from it is the same state a
  // JSON round trip would build, without parsing during render.
  const [draftFrom, setDraftFrom] = useState(saved);
  if (saved !== draftFrom) {
    setDraftFrom(saved);
    setDraft(value);
  }
  const shown = build ? draft : value;
  const set = (patch: Partial<BuildSettings>) => {
    const next = { ...shown, ...patch };
    if (build) setDraft(next);
    else onApply(next);
  };
  const changed = build && JSON.stringify(draft) !== saved;
  const tempoMode = typeof shown.tempo === 'number' ? 'set' : shown.tempo;
  // Once a section is kept the settings are the build's for good: changing them
  // starts a fresh build. The row folds to a summary and opens only on request.
  const [open, setOpen] = useState(false);
  if (kept && !open)
    return (
      <div className="flex flex-wrap items-center gap-2 border-b border-zinc-200 dark:border-white/10 px-4 py-2 text-xs text-zinc-500">
        <Lock className="w-3 h-3" />
        <span className="min-w-0 flex-1">
          Settings locked: the kept sections were built with{' '}
          {settingsSummary(value, keyLabel, cover)}. Changing them starts a fresh build.
        </span>
        <button
          type="button"
          onClick={() => setOpen(true)}
          disabled={disabled}
          className="flex items-center gap-1 text-cyan-700 dark:text-cyan-300 disabled:opacity-40"
        >
          Change
          <ChevronDown className="w-3 h-3" />
        </button>
      </div>
    );
  return (
    <fieldset
      disabled={disabled}
      className="border-b border-zinc-200 dark:border-white/10 px-4 py-2 space-y-2"
    >
      <div
        className="flex flex-wrap items-start gap-x-5 gap-y-3 [&>*]:min-w-[150px] [&>*]:flex-1"
        aria-label="Build settings"
      >
        {cover && (
          <div className="space-y-2">
            <ParamLabel
              label="Voices"
              info="Vocal melody alone gives the new style room to choose its instruments. Both keeps the transcribed instrumental line too."
            />
            <StyledSelect
              accent="pink"
              value={shown.voices}
              disabled={disabled}
              onChange={(v) => set({ voices: v as BuildSettings['voices'] })}
              options={[
                { value: 'vocal', label: 'Vocal melody only' },
                { value: 'both', label: 'Vocal + instrumental line' },
              ]}
            />
          </div>
        )}
        {cover && (
          <div className="space-y-2">
            <ParamLabel
              label="Tempo"
              info="Free removes the score tempo; Source retains it; Set writes a target BPM using the score's beat unit."
            />
            <StyledSelect
              accent="pink"
              value={tempoMode}
              disabled={disabled}
              onChange={(v) =>
                set({
                  tempo:
                    v === 'set'
                      ? typeof shown.tempo === 'number'
                        ? shown.tempo
                        : Math.max(20, Math.min(300, sourceBpm))
                      : (v as 'free' | 'source'),
                })
              }
              options={[
                { value: 'free', label: 'Free (style decides)' },
                { value: 'source', label: 'Source tempo' },
                { value: 'set', label: 'Set BPM' },
              ]}
            />
          </div>
        )}
        {cover && typeof shown.tempo === 'number' && (
          <EditableSlider
            label="Target BPM"
            value={shown.tempo}
            min={20}
            max={300}
            step={1}
            disabled={disabled}
            onChange={(v) => set({ tempo: v })}
            helpText={`Source: ${sourceBpm} BPM`}
          />
        )}
        {cover && (
          <EditableSlider
            label="Pitch Shift"
            value={shown.keyShift}
            min={-12}
            max={12}
            step={1}
            defaultValue={0}
            disabled={disabled || !keyLabel}
            onChange={(v) => set({ keyShift: v })}
            formatDisplay={(v) =>
              v === 0 ? 'Source key' : `${v > 0 ? '+' : ''}${v} st → ${transposeKey(keyLabel, v)}`
            }
            helpText={keyLabel ? `Source: ${keyLabel}.` : 'No supported score key found.'}
            tooltip="Moves the score up or down by whole semitones, within twelve."
          />
        )}
        <EditableSlider
          label="Condition strength"
          value={shown.cfgScale}
          min={0.1}
          max={2}
          step={0.05}
          defaultValue={1}
          disabled={disabled}
          onChange={(v) => set({ cfgScale: v })}
          tooltip="Tightens style, lyrics and score together."
        />
        <CoverArStrength
          value={shown.arStrength}
          onChange={(v) => set({ arStrength: v })}
          disabled={disabled}
        />
      </div>
      {build && (changed || kept) && (
        <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
          <span className="flex-1">
            {kept
              ? 'The kept sections were built with the settings above. Changing them starts a fresh build; this one is set aside.'
              : 'Applying rebuilds this build with the new settings. Takes made before it can no longer be kept.'}
          </span>
          {kept && !changed && (
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded-lg px-3 py-1 text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
            >
              Close
            </button>
          )}
          {changed && (
            <>
              <button
                type="button"
                onClick={() => {
                  setDraft(value);
                  if (kept) setOpen(false);
                }}
                className="rounded-lg px-3 py-1 text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
              >
                Discard
              </button>
              <button
                type="button"
                onClick={() => onApply(draft)}
                className="rounded-lg bg-cyan-600 px-3 py-1 font-semibold text-white disabled:opacity-40"
              >
                {kept ? 'Start a fresh build with these' : 'Apply'}
              </button>
            </>
          )}
        </div>
      )}
    </fieldset>
  );
}
