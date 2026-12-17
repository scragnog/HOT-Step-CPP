// Mm3MainFields.tsx — the MM3 card's cadence, shape and crop-hygiene fields.
//
// Split out of `Mm3TrainCard.tsx`: checkpoints, rank, crop length, the three
// crop-position shares, the acoustic-loss pair and the three toggles that
// change what the run is allowed to train on (resume state, linked presets,
// over-long tracks).
//
// The card owns `set`/`reset`, so a field that never moved still tracks the
// server default: reset deletes the override rather than writing today's number
// down as if the user had chosen it.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { Toggle } from '@/components/shared/controls/Toggle';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';

/** The cadence/crop fields this part reads; the rest of the form stays in the card. */
export type Mm3MainFields = {
  saveEvery: number;
  rank: number;
  maxFrames: number;
  cropStartFrac: number;
  cropStartTiles: number;
  cropEndFrac: number;
  depthLossWeight: number;
  depthLossFrames: number;
  keepResumeState: boolean;
  updateLinkedPresets: boolean;
  longTracks: 'exclude' | 'crop';
};

type Mm3MainFieldsProps = {
  form: Mm3MainFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3MainFields;
  set: (key: keyof Mm3MainFields, value: Mm3MainFields[keyof Mm3MainFields]) => void;
  reset: (key: keyof Mm3MainFields) => void;
};

export const Mm3MainFields: React.FC<Mm3MainFieldsProps> = ({ form, base, set, reset }) => {
  const { t } = useTranslation();

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      <NumField
        label={t('trainingStudio.mm3.saveEvery', 'Checkpoint every')}
        value={form.saveEvery}
        onChange={(v) => set('saveEvery', v)}
        defaultValue={base.saveEvery}
        onReset={() => reset('saveEvery')}
        meta={t('trainingStudio.mm3.saveEveryMeta', 'default 100 steps')}
        info={t(
          'trainingStudio.mm3.saveEveryInfo',
          'How many training steps between saved checkpoints. Lower saves more often, at the ' +
            'cost of disk space and a little time; higher risks losing more progress if the run ' +
            'is stopped early or crashes.',
        )}
      />
      <NumField
        label={t('trainingStudio.mm3.rank', 'Rank')}
        value={form.rank}
        onChange={(v) => set('rank', v)}
        defaultValue={base.rank}
        onReset={() => reset('rank')}
        meta={t('trainingStudio.mm3.rankMeta', 'default 128, follows the VRAM recommendation')}
        info={t(
          'trainingStudio.mm3.rankInfo',
          "The LoRA's capacity — how many parameters the adapter learns. Higher captures more " +
            'detail but needs more VRAM and is more prone to overfitting on a small dataset; ' +
            'lower trains faster and fits smaller cards but may undercook the likeness.',
        )}
      />
      <NumField
        label={t('trainingStudio.mm3.maxFrames', 'Crop (frames)')}
        value={form.maxFrames}
        onChange={(v) => set('maxFrames', v)}
        step={50}
        min={64}
        max={9000}
        defaultValue={base.maxFrames}
        onReset={() => reset('maxFrames')}
        meta={t('trainingStudio.mm3.maxFramesMeta', 'default 9000 frames')}
        info={t(
          'trainingStudio.mm3.maxFramesInfo',
          'How many frames of audio each training crop covers. Longer crops give the model more ' +
            'context per step but cost VRAM quadratically and slow each step down; shorter crops ' +
            'are cheaper but see less of the song at once.',
        )}
      />
      <NumField
        label={t('trainingStudio.mm3.cropStartFrac', 'Crops at song start')}
        value={form.cropStartFrac}
        onChange={(v) => set('cropStartFrac', v)}
        step={0.05}
        defaultValue={base.cropStartFrac}
        onReset={() => reset('cropStartFrac')}
        info={
          t(
            'trainingStudio.mm3.cropStartFracHint',
            'Share anchored at frame 0 — what teaches songs to OPEN like songs. ' +
              'Too low and renders jump in mid-flow.',
          ) as string
        }
      />
      <NumField
        label={t('trainingStudio.mm3.cropStartTiles', 'Start tiles')}
        value={form.cropStartTiles}
        onChange={(v) => set('cropStartTiles', v)}
        step={1}
        defaultValue={base.cropStartTiles}
        onReset={() => reset('cropStartTiles')}
        info={
          t(
            'trainingStudio.mm3.cropStartTilesHint',
            'Half the start share stays at frame 0; the rest lands on aligned tiles ' +
              'after it, teaching the intro→build→verse arc under short crops. ' +
              '1 = frame 0 only.',
          ) as string
        }
      />
      <NumField
        label={t('trainingStudio.mm3.cropEndFrac', 'Crops at song end')}
        value={form.cropEndFrac}
        onChange={(v) => set('cropEndFrac', v)}
        step={0.05}
        defaultValue={base.cropEndFrac}
        onReset={() => reset('cropEndFrac')}
        info={
          t(
            'trainingStudio.mm3.cropEndFracHint',
            'Share flush to the track end — the only place EOS is taught. The ' +
              'REMAINDER of these two is the random share (currently ' +
              `${Math.max(0, Math.round((1 - form.cropStartFrac - form.cropEndFrac) * 100))}% mid-song crops).`,
          ) as string
        }
      />
      <NumField
        label={t('trainingStudio.mm3.depthLossWeight', 'Acoustic loss weight')}
        value={form.depthLossWeight}
        onChange={(v) => set('depthLossWeight', v)}
        step={0.1}
        defaultValue={base.depthLossWeight}
        onReset={() => reset('depthLossWeight')}
        info={
          t(
            'trainingStudio.mm3.depthLossWeightHint',
            'Trains the adapter to keep vocal timbre intact: acoustic codebooks are ' +
              'supervised through the frozen depth decoder. 0 disables — renders then ' +
              'drift into chipmunk/goblin voices. Leave at 1.',
          ) as string
        }
      />
      <Toggle
        accent="amber"
        className="col-span-2"
        checked={form.keepResumeState}
        onChange={(v) => set('keepResumeState', v)}
        defaultValue={base.keepResumeState}
        onReset={() => reset('keepResumeState')}
        label={t('trainingStudio.mm3.keepResumeState', 'Keep resume state after completion')}
        info={t(
          'trainingStudio.mm3.keepResumeStateHint',
          'The optimizer state (about 4 GB) lets a finished run be continued past its step ' +
            'count. Off: it is deleted once the run ends. A run that stops early keeps it either way.',
        )}
      />
      <Toggle
        accent="amber"
        className="col-span-2"
        checked={form.updateLinkedPresets}
        onChange={(v) => set('updateLinkedPresets', v)}
        defaultValue={base.updateLinkedPresets}
        onReset={() => reset('updateLinkedPresets')}
        label={t('trainingStudio.mm3.updateLinkedPresets', 'Update linked album presets')}
        info={t(
          'trainingStudio.mm3.updateLinkedPresetsHint',
          'When the run finishes, Lyric Studio album presets linked to this dataset are pointed at ' +
            'its final checkpoint. Turn off for test runs so they do not replace a preset you use.',
        )}
      />
      <Toggle
        accent="amber"
        className="col-span-2"
        checked={form.longTracks === 'exclude'}
        onChange={(v) => set('longTracks', v ? 'exclude' : 'crop')}
        defaultValue={base.longTracks === 'exclude'}
        onReset={() => reset('longTracks')}
        label={t(
          'trainingStudio.mm3.longTracksExclude',
          'Leave out tracks longer than the window',
        )}
        info={t(
          'trainingStudio.mm3.longTracksHint',
          'The recipe trains each track as one whole sequence. A track longer than the window ' +
            '(360 s at 9000 frames) cannot be, so it is left out and named in the log. Off: it is ' +
            'trained in crops of the window instead, which is the pre-2026-09-11 behaviour.',
        )}
      />
      <NumField
        label={t('trainingStudio.mm3.depthLossFrames', 'Acoustic frames/step')}
        value={form.depthLossFrames}
        onChange={(v) => set('depthLossFrames', v)}
        step={16}
        defaultValue={base.depthLossFrames}
        onReset={() => reset('depthLossFrames')}
        info={
          t(
            'trainingStudio.mm3.depthLossFramesHint',
            'Frames sampled per step for the acoustic loss.',
          ) as string
        }
      />
    </div>
  );
};
