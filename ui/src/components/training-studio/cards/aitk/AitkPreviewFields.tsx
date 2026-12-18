// AitkPreviewFields.tsx — the optional fields inside the AITK checkpoint
// preview section, shown only when previews are enabled.

import type { Dispatch, ReactElement, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { Toggle } from '@/components/shared/controls/Toggle';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Yue2PreviewTrackPicker } from '@/components/training-studio/runs/Yue2PreviewTrackPicker';
import { LADDER_PREVIEW, defaultPreview } from '../yue2AitkPresets';

export function AitkPreviewFields({
  form,
  setForm,
  active,
  preparing,
  starting,
  yue2RunAllActive,
  busy,
  datasetId,
  batchDraft,
  field,
  fieldLocked,
  input,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  active: boolean;
  preparing: boolean;
  starting: boolean;
  yue2RunAllActive: boolean;
  busy: boolean;
  datasetId: string;
  batchDraft: string[] | null;
  field: (
    label: string,
    key: string,
    type?: string,
    source?: unknown,
    update?: (value: string) => void,
    info?: string,
    meta?: string,
    onReset?: () => void,
  ) => ReactElement;
  fieldLocked: (key: string, source?: unknown) => boolean;
  input: string;
}) {
  const { t } = useTranslation();
  return (
    <>
      {form.preview?.enabled && (
        <>
          {(form.preview.baseline || form.preview.control) &&
            field(
              t(
                'trainingStudio.yue2.method.previewComparisonSeconds',
                'Comparison preview seconds',
              ),
              'seconds',
              'number',
              form.preview,
              (value) =>
                setForm((previous) => {
                  const seconds = Math.max(8, Math.min(360, Number(value) || 300));
                  return {
                    ...previous,
                    preview: {
                      ...defaultPreview(previous.saveEvery),
                      ...previous.preview,
                      seconds,
                      previewMaxFrames: seconds * 25,
                    },
                  };
                }),
              t(
                'trainingStudio.yue2.method.previewComparisonSecondsInfo',
                'Duration cap in seconds for the optional baseline and control takes. Artist takes render the full song.',
              ),
              t('trainingStudio.yue2.method.previewSecondsMeta', 'default 300'),
              !fieldLocked('seconds', form.preview) &&
                form.preview.seconds !== LADDER_PREVIEW.seconds
                ? () =>
                    setForm((previous) => ({
                      ...previous,
                      preview: {
                        ...defaultPreview(previous.saveEvery),
                        ...previous.preview,
                        seconds: LADDER_PREVIEW.seconds,
                        previewMaxFrames: LADDER_PREVIEW.seconds * 25,
                      },
                    }))
                : undefined,
            )}
          {field(
            t('trainingStudio.yue2.method.previewSeed', 'Preview seed'),
            'seed',
            'number',
            form.preview,
            (value) =>
              setForm((previous) => ({
                ...previous,
                preview: {
                  ...defaultPreview(previous.saveEvery),
                  ...previous.preview,
                  seed: Number(value),
                },
              })),
            t(
              'trainingStudio.yue2.method.previewSeedInfo',
              'The random seed used for every preview render, so previews across checkpoints are directly comparable rather than each landing on a different random take.',
            ),
            t('trainingStudio.yue2.method.previewSeedMeta', 'default 424242'),
            !fieldLocked('seed', form.preview) && form.preview.seed !== LADDER_PREVIEW.seed
              ? () =>
                  setForm((previous) => ({
                    ...previous,
                    preview: {
                      ...defaultPreview(previous.saveEvery),
                      ...previous.preview,
                      seed: LADDER_PREVIEW.seed,
                    },
                  }))
              : undefined,
          )}
          {field(
            t('trainingStudio.yue2.method.previewTakes', 'Takes per checkpoint'),
            'takes',
            'number',
            form.preview,
            (value) =>
              setForm((previous) => ({
                ...previous,
                preview: {
                  ...defaultPreview(previous.saveEvery),
                  ...previous.preview,
                  takes: Math.max(1, Math.min(4, Math.round(Number(value)) || 1)),
                },
              })),
            t(
              'trainingStudio.yue2.method.previewTakesInfo',
              'How many preview tracks each checkpoint renders, 1 to 4. Take 1 uses the preview seed, so it compares like for like across checkpoints; every extra take uses a fresh random seed. Each take adds its render time to every checkpoint.',
            ),
            t('trainingStudio.yue2.method.previewTakesMeta', 'default 1'),
            !busy && (form.preview.takes ?? 1) !== LADDER_PREVIEW.takes
              ? () =>
                  setForm((previous) => ({
                    ...previous,
                    preview: {
                      ...defaultPreview(previous.saveEvery),
                      ...previous.preview,
                      takes: LADDER_PREVIEW.takes,
                    },
                  }))
              : undefined,
          )}
          {field(
            t('trainingStudio.yue2.method.previewArScale', 'Preview AR scale'),
            'arScale',
            'number',
            form.preview,
            (value) =>
              setForm((previous) => ({
                ...previous,
                preview: {
                  ...defaultPreview(previous.saveEvery),
                  ...previous.preview,
                  arScale: Math.max(0, Number(value) || 0),
                },
              })),
            t(
              'trainingStudio.yue2.method.previewArScaleInfo',
              'Music adapter strength for checkpoint previews, including manual renders. Default 0.6. The sound (NAR) adapter stays at 1.0.',
            ),
            t('trainingStudio.yue2.method.previewArScaleMeta', 'default 0.6'),
            !busy && form.preview.arScale !== LADDER_PREVIEW.arScale
              ? () =>
                  setForm((previous) => ({
                    ...previous,
                    preview: {
                      ...defaultPreview(previous.saveEvery),
                      ...previous.preview,
                      arScale: LADDER_PREVIEW.arScale,
                    },
                  }))
              : undefined,
          )}
          {!batchDraft?.length && (
            <Yue2PreviewTrackPicker
              datasetId={datasetId}
              className="md:col-span-2"
              value={form.preview.previewSampleId ?? ''}
              defaultLabel={t(
                'trainingStudio.yue2.method.previewTrackAuto',
                'Automatic (first sung track)',
              )}
              disabled={busy || !!form.resume}
              onChange={(previewSampleId) =>
                setForm((previous) => ({
                  ...previous,
                  preview: {
                    ...defaultPreview(previous.saveEvery),
                    ...previous.preview,
                    previewSampleId: previewSampleId || undefined,
                  },
                }))
              }
            />
          )}
          {!form.preview.previewSampleId && (
            <label className="flex flex-col gap-1 md:col-span-2">
              <ParamLabel
                label={t('trainingStudio.yue2.method.previewLyrics', 'Preview lyrics')}
                className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
                info={t(
                  'trainingStudio.yue2.method.previewLyricsInfo',
                  "Lyric Studio generation: the newest lyrics generated for this dataset's artist in Lyric Studio, so each rung sings a song it never trained on. Falls back to the dataset's lyrics when there are none. Dataset lyrics: the first sung track's own lyrics. Either way the caption comes from the dataset, because that is what training saw, and every rung of a run uses the same words.",
                )}
                onReset={
                  !busy && form.preview.lyricsSource !== undefined
                    ? () =>
                        setForm((previous) => ({
                          ...previous,
                          preview: {
                            ...defaultPreview(previous.saveEvery),
                            ...previous.preview,
                            lyricsSource: undefined,
                          },
                        }))
                    : undefined
                }
              />
              <StyledSelect
                accent="amber"
                value={form.preview.lyricsSource ?? 'generated'}
                disabled={busy}
                onChange={(value) =>
                  setForm((previous) => ({
                    ...previous,
                    preview: {
                      ...defaultPreview(previous.saveEvery),
                      ...previous.preview,
                      lyricsSource: value === 'dataset' ? 'dataset' : undefined,
                    },
                  }))
                }
                options={[
                  {
                    value: 'generated',
                    label: t(
                      'trainingStudio.yue2.method.previewLyricsGenerated',
                      'Lyric Studio generation (falls back to dataset lyrics)',
                    ),
                  },
                  {
                    value: 'dataset',
                    label: t('trainingStudio.yue2.method.previewLyricsDataset', 'Dataset lyrics'),
                  },
                ]}
                className="w-full"
              />
            </label>
          )}
          <Toggle
            accent="amber"
            size="sm"
            checked={form.preview.baseline}
            disabled={active || preparing || starting || yue2RunAllActive}
            onChange={(checked) =>
              setForm((previous) => ({
                ...previous,
                preview: {
                  ...defaultPreview(previous.saveEvery),
                  ...previous.preview,
                  baseline: checked,
                },
              }))
            }
            label={t('trainingStudio.yue2.method.previewBaseline', 'Include baseline')}
            info={t(
              'trainingStudio.yue2.method.previewBaselineInfo',
              'Also renders a take from the unmodified base model alongside the adapter, so you can hear what the adapter changed.',
            )}
            defaultValue={LADDER_PREVIEW.baseline}
          />
          <Toggle
            accent="amber"
            size="sm"
            checked={form.preview.control}
            disabled={active || preparing || starting || yue2RunAllActive}
            onChange={(checked) =>
              setForm((previous) => ({
                ...previous,
                preview: {
                  ...defaultPreview(previous.saveEvery),
                  ...previous.preview,
                  control: checked,
                },
              }))
            }
            label={t('trainingStudio.yue2.method.previewControl', 'Include control')}
            info={t(
              'trainingStudio.yue2.method.previewControlInfo',
              'Also renders a fixed reference take at every checkpoint, for a stable point of comparison as the adapter trains.',
            )}
            defaultValue={LADDER_PREVIEW.control}
          />
          <label className="md:col-span-2 flex flex-col gap-1">
            <ParamLabel
              label={t(
                'trainingStudio.yue2.method.previewCaption',
                'Caption override (optional)',
              )}
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={t(
                'trainingStudio.yue2.method.previewCaptionInfo',
                "Replaces the preview track's own caption for the rendered sample. Leave blank to use the track's caption as-is.",
              )}
              onReset={
                !busy && (form.preview.caption ?? '') !== ''
                  ? () =>
                      setForm((previous) => ({
                        ...previous,
                        preview: {
                          ...defaultPreview(previous.saveEvery),
                          ...previous.preview,
                          caption: undefined,
                        },
                      }))
                  : undefined
              }
            />
            <textarea
              className={`${input} min-h-16 resize-y`}
              value={form.preview.caption ?? ''}
              disabled={active || preparing || starting || yue2RunAllActive}
              onChange={(event) =>
                setForm((previous) => ({
                  ...previous,
                  preview: {
                    ...defaultPreview(previous.saveEvery),
                    ...previous.preview,
                    caption: event.target.value,
                  },
                }))
              }
            />
          </label>
          <label className="md:col-span-2 flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.yue2.method.previewLyrics', 'Lyrics override (optional)')}
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={t(
                'trainingStudio.yue2.method.previewLyricsInfo',
                "Replaces the preview track's own lyrics for the rendered sample. Leave blank to use the track's lyrics as-is.",
              )}
              onReset={
                !busy && (form.preview.lyrics ?? '') !== ''
                  ? () =>
                      setForm((previous) => ({
                        ...previous,
                        preview: {
                          ...defaultPreview(previous.saveEvery),
                          ...previous.preview,
                          lyrics: undefined,
                        },
                      }))
                  : undefined
              }
            />
            <textarea
              className={`${input} min-h-20 resize-y`}
              value={form.preview.lyrics ?? ''}
              disabled={active || preparing || starting || yue2RunAllActive}
              onChange={(event) =>
                setForm((previous) => ({
                  ...previous,
                  preview: {
                    ...defaultPreview(previous.saveEvery),
                    ...previous.preview,
                    lyrics: event.target.value,
                  },
                }))
              }
            />
          </label>
        </>
      )}
    </>
  );
}
