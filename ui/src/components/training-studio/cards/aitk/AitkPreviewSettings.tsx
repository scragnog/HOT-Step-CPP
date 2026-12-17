// AitkPreviewSettings.tsx — the "Checkpoint previews (optional)" section of the
// joint training card: engine stop, parallel render, seed, takes, scale,
// comparison takes, lyrics source and caption/lyrics overrides.

import type { Dispatch, ReactElement, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { Toggle } from '@/components/shared/controls/Toggle';
import { TrainingPreviewSettings } from '@/components/training-studio/panels/TrainingPreviewPanel';
import { AitkPreviewFields } from './AitkPreviewFields';
import { LADDER_PREVIEW, defaultPreview } from '../yue2AitkPresets';

export function AitkPreviewSettings({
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
    <TrainingPreviewSettings
      title={t('trainingStudio.yue2.method.previewTitle', 'Checkpoint previews (optional)')}
      enabled={form.preview?.enabled ?? false}
      disabled={active || preparing || starting || yue2RunAllActive}
      onEnabledChange={(checked) =>
        setForm((previous) => ({
          ...previous,
          preview: { ...(previous.preview ?? defaultPreview(form.saveEvery)), enabled: checked },
        }))
      }
      enableLabel={t(
        'trainingStudio.yue2.method.previewEnable',
        'Render a preview at every saved checkpoint',
      )}
      enableInfo={t(
        'trainingStudio.yue2.method.previewManual',
        'Each checkpoint gets a draft preview with 12 decoder steps. Turn previews off to render rungs by hand from the ladder.',
      )}
      enableDefault={LADDER_PREVIEW.enabled}
      lead={
        <Toggle
          accent="amber"
          className="mt-2"
          checked={form.stopEngine !== false}
          disabled={active || preparing || starting || yue2RunAllActive}
          onChange={(checked) => setForm((previous) => ({ ...previous, stopEngine: checked }))}
          label={t('trainingStudio.yue2.method.stopEngine', 'Stop the engine during training')}
          info={t(
            'trainingStudio.yue2.method.stopEngineHelp',
            'Off by default since the ladder previews render while training runs and need the engine up (about 14 GB for the trainer plus 10-12 GB for the engine and a render). On: the trainer gets the whole GPU, generation is unavailable, and no previews render until the run ends; use it on a smaller card and render the ladder afterwards.',
          )}
        />
      }
      afterToggle={
        <>
          {form.preview?.enabled && (
            <p className="mt-2 text-[11px] text-zinc-500">
              {t(
                'trainingStudio.yue2.method.previewFullSong',
                'Artist takes render the full song so you can hear if it fails to end.',
              )}
            </p>
          )}
          {form.preview?.enabled && form.stopEngine === false && (
            <Toggle
              accent="amber"
              size="sm"
              className="mt-2"
              checked={form.preview.parallel !== false}
              disabled={active || preparing || starting || yue2RunAllActive}
              onChange={(checked) =>
                setForm((previous) => ({
                  ...previous,
                  preview: {
                    ...defaultPreview(previous.saveEvery),
                    ...previous.preview,
                    parallel: checked,
                  },
                  ...(checked ? { stopEngine: false } : {}),
                }))
              }
              label={t('trainingStudio.yue2.method.previewParallel', 'In parallel with training')}
              info={t(
                'trainingStudio.yue2.method.previewParallelInfo',
                'Render each checkpoint\'s preview while training continues; needs the engine up (this also turns "Stop the engine during training" off). Off: training pauses at each checkpoint, renders, and resumes, which fits a smaller card but takes longer.',
              )}
              defaultValue={LADDER_PREVIEW.parallel}
            />
          )}
          {form.preview?.enabled && form.stopEngine !== false && (
            <p className="mt-2 text-[11px] text-zinc-500">
              {t(
                'trainingStudio.yue2.method.previewEngineStopped',
                'The engine is stopped during training, so only the final checkpoint gets a preview automatically; render the other rungs from the ladder after the run.',
              )}
            </p>
          )}
        </>
      }
    >
      <AitkPreviewFields
        form={form}
        setForm={setForm}
        active={active}
        preparing={preparing}
        starting={starting}
        yue2RunAllActive={yue2RunAllActive}
        busy={busy}
        datasetId={datasetId}
        batchDraft={batchDraft}
        field={field}
        fieldLocked={fieldLocked}
        input={input}
      />
    </TrainingPreviewSettings>
  );
}
