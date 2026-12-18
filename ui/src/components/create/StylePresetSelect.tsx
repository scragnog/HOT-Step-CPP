// StylePresetSelect.tsx — one-click ensemble descriptions for the caption box.
//
// "Neural Band-in-a-Box" (#211): the arrangement is the thing a lead sheet can't
// say. A preset writes one sentence of instrumentation and mood straight into the
// Style Description, so a pasted or previewed ABC score gets played by a named
// band instead of whatever the model guesses. Same shape as BUILTIN_STYLE_PRESETS
// in storm/AiContinuePresetModal: {id, label, value} fired into a text field.
//
// The pick is derived from the caption rather than stored, so typing in the box
// after choosing a preset clears the selection instead of leaving a stale label
// on the trigger.

import React from 'react';
import { useTranslation } from 'react-i18next';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';

import { STYLE_PRESETS } from './stylePresetData';
import { StylePresetManager } from './stylePresetManager';
import { useStylePresets } from './stylePresetStore';

interface Props {
  caption: string;
  onCaptionChange: (value: string) => void;
}

export const StylePresetSelect: React.FC<Props> = ({ caption, onCaptionChange }) => {
  const { t } = useTranslation();
  const { entries } = useStylePresets();
  const selectedUser = entries.find((p) => p.body.value === caption);
  const selectedBuiltin = STYLE_PRESETS.find((p) => p.value === caption);
  const selected = selectedUser
    ? `user:${selectedUser.key}`
    : selectedBuiltin
      ? `builtin:${selectedBuiltin.id}`
      : '';

  // A small "Presets" button in the Style Description header; the list opens
  // as wide as it needs, right-aligned to the button.
  return (
    <>
      <StyledSelect
        accent="pink"
        size="sm"
        className="!py-0.5 !px-2 !text-[10px] !rounded-md"
        triggerLabel={t('contentSection.stylePresets', 'Presets')}
        panelWidth={320}
        title={t(
          'contentSection.stylePresetInfo',
          'A ready-made band and mood written into the Style Description. Picking one replaces whatever is in the box; edit the box afterwards and the selection clears. Useful with a lead sheet, where the melody and chords are already fixed and only the arrangement is left to say.',
        )}
        aria-label={t('contentSection.stylePresetAria', 'Style preset')}
        value={selected}
        onChange={(value) => {
          const preset = value.startsWith('user:')
            ? entries.find((p) => `user:${p.key}` === value)?.body.value
            : STYLE_PRESETS.find((p) => `builtin:${p.id}` === value)?.value;
          if (preset !== undefined) onCaptionChange(preset);
        }}
        options={[
          ...(entries.length
            ? [
                {
                  value: '__my-presets',
                  label: t('stylePresets.mine', 'My presets'),
                  disabled: true,
                },
                ...entries.map((p) => ({
                  value: `user:${p.key}`,
                  label: p.body.label,
                  hint: p.body.value,
                })),
              ]
            : []),
          {
            value: '__builtins',
            label: t('stylePresets.builtins', 'Built-in presets'),
            disabled: true,
          },
          ...STYLE_PRESETS.map((p) => ({
            value: `builtin:${p.id}`,
            label: p.label,
            hint: p.value,
          })),
        ]}
      />
      <StylePresetManager caption={caption} />
    </>
  );
};
