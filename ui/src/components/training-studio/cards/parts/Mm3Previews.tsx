// Mm3Previews.tsx — the Mm3 card's previews section.
//
// Split out of `Mm3TrainCard.tsx`: the enable toggle, the two cadences, the
// length, the seed, the MLP scale, the checkpoint switches, the song picker and
// the caption/lyrics boxes, plus the two reference toggles.
//
// It sits above Advanced on purpose: this is the control that decides whether
// the user finds out at step 200 or at step 800 that the run is going the wrong
// way. The card keeps the gate (`locked`), the rungs the cadence produces and
// the ones picked (the last two by default); the rest is the form, whose set and
// reset pair is passed in so a field that never moved still tracks the server.

import React from 'react';
import { useTranslation } from 'react-i18next';

import type { PersistedForm } from '@/hooks/usePersistedForm';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';
import { INPUT } from '@/components/training-studio/lib/yue2CardUi';
import { TrainingPreviewSettings } from '@/components/training-studio/panels/TrainingPreviewPanel';

/** The preview fields `FormState` carries; the rest of the form stays outside. */
type Mm3PreviewFields = {
  steps: number;
  previewEverySteps: number;
  previewEveryMinutes: number;
  previewSeconds: number;
  previewSeed: number;
  previewScaleMlp: number;
  previewRungs: number[] | null;
  previewSongId: string;
  previewCaption: string;
  previewLyrics: string;
  previewControl: boolean;
  previewBaseline: boolean;
};

/** One row of the dataset's usable songs, as the status reports it. */
type Mm3PreviewSong = {
  id: string;
  filename: string;
  held: boolean;
  usableLyrics: boolean;
  durationS: number;
};

export type Mm3PreviewsProps = {
  form: Mm3PreviewFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3PreviewFields;
  /** `set` + `reset` are the card's FormState pair; the part's keys are the
   *  preview subset, so the values are the union of those fields. */
  set: (key: keyof Mm3PreviewFields, value: Mm3PreviewFields[keyof Mm3PreviewFields]) => void;
  setEdits: PersistedForm<Mm3PreviewFields>['setEdits'];
  reset: (key: keyof Mm3PreviewFields) => void;
  /** A running or queued job locks every field here. */
  locked: boolean;
  /** The checkpoint rungs the step cadence produces. */
  rungs: number[];
  /** The rungs picked to render; the card defaults to the last two. */
  pickedRungs: number[];
  previewSongs: readonly Mm3PreviewSong[];
};

export const Mm3Previews: React.FC<Mm3PreviewsProps> = ({
  form,
  base,
  set,
  setEdits,
  reset,
  locked,
  rungs,
  pickedRungs,
  previewSongs,
}) => {
  const { t } = useTranslation();

  return (
    <TrainingPreviewSettings
      disabled={locked}
      title={t('trainingStudio.mm3.previewTitle', 'Audio previews during training')}
      enabled={form.previewEverySteps > 0 || form.previewEveryMinutes > 0}
      onEnabledChange={(enabled) =>
        setEdits((previous) => ({
          ...previous,
          previewEverySteps: enabled ? base.previewEverySteps : 0,
          previewEveryMinutes: enabled ? base.previewEveryMinutes : 0,
        }))
      }
      enableLabel={t('trainingStudio.mm3.previewEnabled', 'Render previews during training')}
      enableInfo={t(
        'trainingStudio.mm3.previewEnabledInfo',
        'Pauses the trainer to render checkpoint samples, then resumes it. Turn off to set both preview cadences to zero.',
      )}
      enableDefault={base.previewEverySteps > 0 || base.previewEveryMinutes > 0}
      afterToggle={
        <p className="text-[10px] text-zinc-500 leading-snug mt-1">
          {t(
            'trainingStudio.mm3.previewBlurb',
            'Renders a sample from the checkpoint while the run is still going, so you can hear ' +
              'whether it is heading the right way and abort if not. Each preview point pauses ' +
              'training for about a minute: the trainer has to hand the whole card to the render, ' +
              'so it saves its optimizer state, exits, renders, and resumes exactly where it was. ' +
              'Zero in both fields turns previews off.',
          )}
        </p>
      }
    >
      <div className="md:col-span-2 grid grid-cols-2 md:grid-cols-4 gap-3">
        <NumField
          disabled={locked}
          label={t('trainingStudio.mm3.previewEverySteps', 'Every N steps')}
          value={form.previewEverySteps}
          onChange={(v) => set('previewEverySteps', v)}
          defaultValue={base.previewEverySteps}
          onReset={() => reset('previewEverySteps')}
          step={50}
          info={t('trainingStudio.mm3.previewStepsHint', '0 = off') as string}
        />
        <NumField
          disabled={locked}
          label={t('trainingStudio.mm3.previewEveryMinutes', 'Or every N minutes')}
          value={form.previewEveryMinutes}
          onChange={(v) => set('previewEveryMinutes', v)}
          defaultValue={base.previewEveryMinutes}
          onReset={() => reset('previewEveryMinutes')}
          step={5}
          info={t('trainingStudio.mm3.previewMinutesHint', 'Whichever comes first') as string}
        />
        <NumField
          disabled={locked}
          label={t('trainingStudio.mm3.previewSeconds', 'Length (s)')}
          value={form.previewSeconds}
          onChange={(v) => set('previewSeconds', v)}
          defaultValue={base.previewSeconds}
          onReset={() => reset('previewSeconds')}
          step={4}
          info={
            t('trainingStudio.mm3.previewSecondsHint', '24 s costs about 16 s of GPU') as string
          }
        />
        <NumField
          disabled={locked}
          label={t('trainingStudio.mm3.previewSeed', 'Preview seed')}
          value={form.previewSeed}
          onChange={(v) => set('previewSeed', v)}
          defaultValue={base.previewSeed}
          onReset={() => reset('previewSeed')}
          info={t('trainingStudio.mm3.previewSeedHint', 'Fixed across the run') as string}
        />
        <NumField
          disabled={locked}
          label={t('trainingStudio.mm3.previewScaleMlp', 'Preview MLP scale')}
          value={form.previewScaleMlp}
          onChange={(v) => set('previewScaleMlp', v)}
          defaultValue={base.previewScaleMlp}
          onReset={() => reset('previewScaleMlp')}
          step={0.05}
          info={
            t(
              'trainingStudio.mm3.previewScaleMlpHint',
              'How hard the adapter’s MLP delta is applied in previews only. ' +
                '1 = full, 0 = attention only.',
            ) as string
          }
        />
      </div>
      {rungs.length > 2 && (
        <div className="md:col-span-2 flex flex-col gap-1.5">
          <div className="flex items-center gap-2">
            <ParamLabel
              label={t('trainingStudio.mm3.previewRungs', 'Checkpoints to render')}
              info={t(
                'trainingStudio.mm3.previewRungsHint',
                'Which checkpoints render a preview. Each mid-run one pauses training for about ' +
                  'a minute; the final one renders after training ends. Every checkpoint is ' +
                  'still saved, and an unrendered one can be rendered later from the ladder. ' +
                  'Defaults to the last two. Timed previews (every N minutes) and the ' +
                  'no-adapter reference are not affected.',
              )}
              className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
              onReset={form.previewRungs ? () => reset('previewRungs') : undefined}
            />
            <span className="flex-1" />
            <button
              type="button"
              disabled={locked || pickedRungs.length >= rungs.length}
              onClick={() => set('previewRungs', rungs)}
              className="px-2 py-0.5 rounded-lg text-[11px] border border-zinc-300/70 dark:border-white/10 hover:bg-zinc-500/10 disabled:opacity-40"
            >
              {t('trainingStudio.mm3.previewRungsAll', 'Select all')}
            </button>
          </div>
          {/* ponytail: one switch per rung; a 1-step cadence on a long run lists every step. */}
          <div className="grid grid-cols-3 md:grid-cols-5 gap-x-4 gap-y-1.5">
            {rungs.map((r) => {
              const on = pickedRungs.includes(r);
              return (
                <Toggle
                  key={r}
                  accent="amber"
                  size="sm"
                  checked={on}
                  // The last one stays: no checkpoint previews at all is the toggle above.
                  disabled={locked || (on && pickedRungs.length === 1)}
                  onChange={(v) =>
                    set(
                      'previewRungs',
                      rungs.filter((x) => (x === r ? v : pickedRungs.includes(x))),
                    )
                  }
                  label={
                    r === form.steps
                      ? t('trainingStudio.mm3.previewRungFinal', {
                          step: r,
                          defaultValue: 'Step {{step}} (final)',
                        })
                      : t('trainingStudio.mm3.previewRung', {
                          step: r,
                          defaultValue: 'Step {{step}}',
                        })
                  }
                />
              );
            })}
          </div>
        </div>
      )}
      {/* Explicit song pick (2026-09-05): a select over the dataset's
        usable rows, default = auto. Fixes the auto-pick landing on
        a noise interlude (an album dataset's "instrumental_2",
        40s of "[Instrumental]") by letting a user route around
        whatever the ladder in mm3Preview.ts picks — the ladder
        itself was also fixed the same day, this is the manual
        override for when it still isn't the song you want. Wired
        through the SAME override the caption box below uses:
        picking a song here only takes effect while that box is
        blank. */}
      <label className="md:col-span-2 flex flex-col gap-1 mt-3">
        <ParamLabel
          label={t('trainingStudio.mm3.previewSong', 'Preview song')}
          info={
            form.previewCaption.trim()
              ? t(
                  'trainingStudio.mm3.previewSongDisabled',
                  'Ignored while the caption box below is filled in.',
                )
              : t(
                  'trainingStudio.mm3.previewSongHint',
                  'Which held-out song a preview render uses. Rows marked "likely instrumental" ' +
                    'are exactly what the auto-pick now avoids — pick one anyway if that is ' +
                    'deliberately what you want to hear.',
                )
          }
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
        />
        <StyledSelect
          accent="amber"
          value={form.previewSongId}
          disabled={locked || !!form.previewCaption.trim()}
          onChange={(v) => set('previewSongId', v)}
          options={[
            {
              value: '',
              label: t(
                'trainingStudio.mm3.previewSongAuto',
                'Auto (held-out, real lyrics preferred)',
              ),
            },
            ...(previewSongs ?? []).map((s) => ({
              value: s.id,
              label:
                `${s.filename}${s.held ? '' : ` (${t('trainingStudio.mm3.previewSongTraining', 'training')})`}` +
                `${!s.usableLyrics ? ` — ${t('trainingStudio.mm3.previewSongInstrumental', 'likely instrumental')}` : ''}` +
                `${s.durationS > 0 ? ` · ${Math.round(s.durationS)}s` : ''}`,
            })),
          ]}
          className="w-full"
        />
      </label>
      <label className="md:col-span-2 flex flex-col gap-1 mt-3">
        <ParamLabel
          label={t('trainingStudio.mm3.previewCaption', 'Preview caption')}
          info={t(
            'trainingStudio.mm3.previewCaptionHint',
            'Leave blank unless you have a reason not to: a held-out caption carries the ' +
              'artist’s true BPM and tuning, and a wrong one becomes audible as soon as ' +
              'identity bakes in. The trigger is prepended as "trigger, " on the caption’s ' +
              'first line, which is the exact shape the training rows use.',
          )}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={
            form.previewCaption !== base.previewCaption ? () => reset('previewCaption') : undefined
          }
        />
        <textarea
          disabled={locked}
          className={`${INPUT} font-mono text-[11px] leading-snug`}
          rows={3}
          placeholder={
            t(
              'trainingStudio.mm3.previewCaptionPlaceholder',
              'Blank = the preview-song pick above, or auto (first held-out song with real ' +
                'lyrics), with the trigger prepended',
            ) as string
          }
          value={form.previewCaption}
          onChange={(e) => set('previewCaption', e.target.value)}
        />
      </label>
      <label className="md:col-span-2 flex flex-col gap-1 mt-3">
        <ParamLabel
          label={t('trainingStudio.mm3.previewLyrics', 'Preview lyrics')}
          info={t(
            'trainingStudio.mm3.previewLyricsHint',
            'Lyrics sung in the preview. Blank uses the lyrics of the picked or auto-chosen song.',
          )}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
          onReset={
            form.previewLyrics !== base.previewLyrics ? () => reset('previewLyrics') : undefined
          }
        />
        <textarea
          disabled={locked}
          className={`${INPUT} font-mono text-[11px] leading-snug`}
          rows={3}
          value={form.previewLyrics}
          onChange={(e) => set('previewLyrics', e.target.value)}
        />
      </label>
      <div className="md:col-span-2 flex flex-col gap-1.5 mt-3">
        <Toggle
          accent="amber"
          disabled={locked}
          checked={form.previewControl}
          onChange={(v) => set('previewControl', v)}
          defaultValue={base.previewControl}
          onReset={() => reset('previewControl')}
          label={t('trainingStudio.mm3.previewControl', 'Also render a neutral control caption')}
          info={t(
            'trainingStudio.mm3.previewControlHint',
            'An off-genre prompt rendered WITH the adapter. This is the one that catches ' +
              'the adapter damaging the base planner - on the artist caption a damaged ' +
              'model and a good one both sound roughly like the artist.',
          )}
        />
        <Toggle
          accent="amber"
          disabled={locked}
          checked={form.previewBaseline}
          onChange={(v) => set('previewBaseline', v)}
          defaultValue={base.previewBaseline}
          onReset={() => reset('previewBaseline')}
          label={t('trainingStudio.mm3.previewBaseline', 'Render a no-adapter reference first')}
          info={t(
            'trainingStudio.mm3.previewBaselineHint',
            'Free - the engine is still up before the run starts. Without it there is ' +
              'nothing to judge "worse than base" against.',
          )}
        />
      </div>
    </TrainingPreviewSettings>
  );
};
