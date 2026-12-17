// Mm3CropFields.tsx — the MM3 card's crop POSITION: which part of a song a crop
// comes from, how the model is told where it is, and how much history sits in
// front of it.
//
// Split out of `Mm3TrainCard.tsx`. Under "zero" every crop was presented as if
// it were the opening of the song, while generation always starts at frame 0 —
// the mismatch that produced sound arriving instantly at 0:00 and tempo drifting
// mid-track. The history is a FROZEN real-audio prefix, not a trained
// parameter: that is the soft prompt above, a different engine mechanism.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { BTN_SM, INPUT } from '@/components/training-studio/lib/yue2CardUi';
import { estimateMm3PrefixMb } from '@/services/trainingApi';
import type { Mm3Status } from '@/services/training/mm3-types';

/** The crop-position fields this part reads; the rest of the form stays in the card. */
export type Mm3CropFields = {
  cropMode: 'random' | 'beginning' | 'structured';
  cropAnchor: 'song' | 'zero';
  prefixFrames: number;
  /** The length a "Match crop" jump uses. */
  maxFrames: number;
};

type Mm3CropFieldsProps = {
  form: Mm3CropFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3CropFields;
  set: (key: keyof Mm3CropFields, value: Mm3CropFields[keyof Mm3CropFields]) => void;
  reset: (key: keyof Mm3CropFields) => void;
  status: Mm3Status | null;
};

export const Mm3CropFields: React.FC<Mm3CropFieldsProps> = ({
  form,
  base,
  set,
  reset,
  status,
}) => {
  const { t } = useTranslation();

  const prefixInfo =
    form.cropAnchor === 'zero'
      ? t(
          'trainingStudio.mm3.prefixNeedsSong',
          'Needs crop position "song". History placed at positions the crop then ' +
            're-uses is not a history.',
        )
      : form.prefixFrames > 0
        ? t(
            'trainingStudio.mm3.prefixOn',
            '{{sec}} s of the track before each crop is run through the model first, ' +
              'with no gradient, so the crop attends back over real history instead of ' +
              'starting from nothing. Adds about {{gb}} GB and roughly 60% to step ' +
              'time. UNHEARD: no adapter trained this way has been auditioned.',
            {
              sec: (form.prefixFrames / 25).toFixed(1),
              // The drawer only renders once the status has loaded, so the model
              // is always there; the non-null is the same one the card used.
              gb: (
                estimateMm3PrefixMb(form.prefixFrames, form.maxFrames, status!.vramModel) / 1024
              ).toFixed(1),
            },
          )
        : t(
            'trainingStudio.mm3.prefixOff2',
            'Off. Each crop is presented at its true position in the track with an ' +
              'EMPTY context, so the middle third of the planner learns to produce ' +
              'late-song behaviour from a 30-second view. That is the band that renders ' +
              'better with the Middle Third dial at 0. History is LINEAR in VRAM where ' +
              'crop length is quadratic, so it buys context far more cheaply than a ' +
              'longer crop does.',
          );

  return (
    <>
      <label className="flex flex-col gap-1">
        <ParamLabel
          label={t('trainingStudio.mm3.cropMode', 'Crop mode')}
          info={
            form.cropMode === 'random'
              ? t(
                  'trainingStudio.mm3.cropModeRandom',
                  '`random` hands the model a prompt followed straight by mid-song audio with ' +
                    'no history in front of it, and supervises it — so it learns that a song may ' +
                    'begin at any position. It also leaves the ending to chance: EOS is only ' +
                    'supervised by a crop that reaches the track end, which on a 3-minute song ' +
                    'is under 3% of steps. Renders begin mid-flow and never resolve.',
                )
              : form.cropMode === 'beginning'
                ? t(
                    'trainingStudio.mm3.cropModeIntros',
                    '`beginning` takes every track from frame 0, so every supervised position ' +
                      'has the song’s real history in front of it. What it can never teach is an ' +
                      'ending: EOS is only supervised by a crop that reaches the track end, and ' +
                      'it never does unless the whole song fits in the window.',
                  )
                : t(
                    'trainingStudio.mm3.cropModeStructured',
                    '`structured` anchors most crops at frame 0, so every supervised position ' +
                      'carries the song’s real history exactly as it will at generation time, ' +
                      'and pins the rest flush to the track end — the only place EOS is ' +
                      'supervised. This is the default and the two others are each broken at ' +
                      'one end.',
                  )
          }
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={form.cropMode !== base.cropMode ? () => reset('cropMode') : undefined}
        />
        <StyledSelect
          accent="amber"
          value={form.cropMode}
          onChange={(v) => set('cropMode', v)}
          options={[
            { value: 'structured', label: 'structured' },
            { value: 'random', label: 'random' },
            { value: 'beginning', label: 'beginning' },
          ]}
          className="w-full"
        />
      </label>
      <label className="flex flex-col gap-1">
        <ParamLabel
          label={t('trainingStudio.mm3.cropAnchor', 'Crop position')}
          info={t(
            'trainingStudio.mm3.cropAnchorHint',
            'Under "zero" every crop was presented to the model as if it were the opening of ' +
              'the song, whatever part of the track it came from - while generation always ' +
              'starts at frame 0. That mismatch teaches the model that a song can begin ' +
              'anywhere, and shows up as sound arriving instantly at 0:00 and as tempo ' +
              'drifting mid-track. "song" labels each crop with where it actually is. Runs ' +
              'trained under the two are not comparable.',
          )}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={form.cropAnchor !== base.cropAnchor ? () => reset('cropAnchor') : undefined}
        />
        <StyledSelect
          accent="amber"
          value={form.cropAnchor}
          onChange={(v) => set('cropAnchor', v)}
          options={[
            { value: 'song', label: 'song (true position)' },
            { value: 'zero', label: 'zero (legacy)' },
          ]}
          className="w-full"
        />
      </label>
      <label className="flex flex-col gap-1">
        <ParamLabel
          label={t('trainingStudio.mm3.prefixFrames', 'History before crop (frames)')}
          info={prefixInfo}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={
            form.cropAnchor !== 'zero' && form.prefixFrames !== base.prefixFrames
              ? () => reset('prefixFrames')
              : undefined
          }
        />
        <div className="flex gap-2">
          <input
            type="number"
            className={INPUT}
            step={50}
            min={0}
            value={form.prefixFrames}
            disabled={form.cropAnchor === 'zero'}
            onChange={(e) => set('prefixFrames', Math.max(0, Number(e.target.value)))}
          />
          <button
            type="button"
            className={BTN_SM}
            disabled={form.cropAnchor === 'zero'}
            onClick={() => set('prefixFrames', form.prefixFrames > 0 ? 0 : form.maxFrames)}
          >
            {/* An ACTION, not a state. It read "Off" while the field still said
              4096, which is how at least one user reported having switched the
              prefix off and trained with it anyway (#142). */}
            {form.prefixFrames > 0
              ? t('trainingStudio.mm3.prefixTurnOff', 'Turn off')
              : t('trainingStudio.mm3.prefixMatch', 'Match crop')}
          </button>
        </div>
      </label>
    </>
  );
};
