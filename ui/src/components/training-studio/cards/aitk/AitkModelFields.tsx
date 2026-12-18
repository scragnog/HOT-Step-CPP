// AitkModelFields.tsx — the base-model, GPU/device, adapter and numeric
// settings fields of the joint training card, plus its scale and size hints.

import type { Dispatch, ReactElement, SetStateAction } from 'react';
import { useTranslation } from 'react-i18next';
import type { Yue2JointTrainRequest } from '@/services/trainingApi';
import { formatDecimal } from '@/utils/format/format';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { AitkAdapterFields } from './AitkAdapterFields';

export function AitkModelFields({
  form,
  setForm,
  set,
  field,
  fieldLocked,
  input,
  defaultBase,
  defaultDevice,
  bases,
  nvidiaGpus,
  active,
  starting,
  preparing,
  yue2RunAllActive,
  resumeChoice,
}: {
  form: Yue2JointTrainRequest;
  setForm: Dispatch<SetStateAction<Yue2JointTrainRequest>>;
  set: <K extends keyof Yue2JointTrainRequest>(
    key: K,
    value: Yue2JointTrainRequest[K],
  ) => void;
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
  defaultBase: string;
  defaultDevice: string;
  bases: Array<{ id: string; runnable: boolean; convrot?: boolean; bytes: number }>;
  nvidiaGpus: Array<{ uuid: string; index: number; name: string; memoryMB: number }>;
  active: boolean;
  starting: boolean;
  preparing: boolean;
  yue2RunAllActive: boolean;
  resumeChoice: string;
}) {
  const { t } = useTranslation();
  return (
    <>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-3">
        <label className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.yue2.method.base', 'Base model')}
            className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
            info={t(
              'trainingStudio.yue2.method.baseInfo',
              'The frozen model the adapters train against. ConvRot (int8) is the checkpoint the recipe was tuned and ear-tested on, and needs a CUDA build. A GGUF base runs on any GPU: bf16 is full precision, and the quantized files trade a little accuracy for a lot of memory (Q4_K_M holds the base in about 2 GB). The adapter works with every base at generation time.',
            )}
            meta={t('trainingStudio.yue2.method.baseMeta', 'default {{base}}', {
              base: defaultBase || 'convrot',
            })}
          />
          <StyledSelect
            accent="amber"
            value={form.base || defaultBase}
            disabled={
              !!resumeChoice ||
              active ||
              starting ||
              preparing ||
              yue2RunAllActive ||
              bases.length === 0
            }
            className="w-full"
            onChange={(value) => set('base', value)}
            options={bases
              .filter((b) => b.runnable)
              .map((b) => ({
                value: b.id,
                label: `${b.convrot ? `${t('trainingStudio.yue2.method.baseConvrot', 'ConvRot int8')}${b.id === 'convrot' ? '' : ` ${b.id.replace(/-convrot$/, '')}`}` : `GGUF ${b.id}`} ·${formatDecimal(b.bytes / 1e9, 1)} GB`,
              }))}
          />
        </label>
        {defaultDevice === 'CUDA0' ? (
          <label className="flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.yue2.method.trainingGpu', 'Training GPU')}
              className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
              info={t(
                'trainingStudio.yue2.method.trainingGpuInfo',
                'Choose the NVIDIA card for this run. Settings uses the GPU selected in the Settings page. CUDA names the chosen card CUDA0 inside the trainer.',
              )}
            />
            <StyledSelect
              accent="amber"
              value={
                nvidiaGpus.find((gpu) => gpu.uuid.toLowerCase() === form.gpuUuid?.toLowerCase())
                  ?.uuid ??
                form.gpuUuid ??
                ''
              }
              disabled={!!resumeChoice || active || starting || preparing || yue2RunAllActive}
              className="w-full"
              onChange={(value) => set('gpuUuid', value)}
              options={[
                {
                  value: '',
                  label: t('trainingStudio.yue2.method.trainingGpuSettings', 'Settings GPU'),
                },
                ...nvidiaGpus.map((gpu) => ({
                  value: gpu.uuid,
                  label: `GPU ${gpu.index}: ${gpu.name} (${Math.round(gpu.memoryMB / 1024)} GB)`,
                })),
                ...(form.gpuUuid &&
                !nvidiaGpus.some((gpu) => gpu.uuid.toLowerCase() === form.gpuUuid?.toLowerCase())
                  ? [
                      {
                        value: form.gpuUuid,
                        label: t(
                          'trainingStudio.yue2.method.trainingGpuUnavailable',
                          'Unavailable GPU: {{uuid}}',
                          { uuid: form.gpuUuid },
                        ),
                      },
                    ]
                  : []),
              ]}
            />
          </label>
        ) : (
          field(
            t('trainingStudio.yue2.method.device', 'Device'),
            'device',
            'text',
            form,
            undefined,
            t(
              'trainingStudio.yue2.method.deviceInfo',
              'The ggml device for this run, such as Vulkan0 or Vulkan1. Leave empty for the first GPU.',
            ),
            t('trainingStudio.yue2.method.deviceMeta', 'default {{device}}', {
              device: defaultDevice || 'CUDA0',
            }),
          )
        )}
        <label className="flex flex-col gap-1">
          <ParamLabel
            label={t('trainingStudio.yue2.method.adapterType', 'Adapter type')}
            className="text-[10px] font-medium text-zinc-500 uppercase tracking-wider"
            info={t(
              'trainingStudio.yue2.method.adapterTypeInfo',
              "The adapter parameterization trained. LoRA is the standard low-rank pair. LoKr trains a Kronecker-factored delta per site instead, at a similar file size for more capacity; it is the default and what every preset was tested with. DoRA is a LoRA pair plus a learned magnitude per output row, so it uses the LoRA rank and alpha; it is untested on this model and needs a little more VRAM and time per update. Switching resets rank/alpha (or dim/factor/alpha) and the KL stop to that type's tested defaults.",
            )}
          />
          <StyledSelect
            accent="amber"
            value={form.adapterType ?? 'lora'}
            disabled={!!resumeChoice || active || starting || preparing || yue2RunAllActive}
            className="w-full"
            onChange={(value) => {
              const adapterType = value === 'lokr' || value === 'dora' ? value : 'lora';
              // LoKr's scale is alpha/dim, so alpha follows the dim by default
              // (LyCORIS scale 1); LoRA gets its rank/alpha defaults back.
              setForm((previous) =>
                adapterType === 'lokr'
                  ? {
                      ...previous,
                      adapterType,
                      lokrDim: previous.lokrDim ?? 128,
                      lokrFactor: previous.lokrFactor ?? 4,
                      alpha: 256,
                    }
                  : { ...previous, adapterType, alpha: previous.rank ?? 64 },
              );
            }}
            options={[
              {
                value: 'lora' as const,
                label: t('trainingStudio.yue2.method.adapterLora', 'LoRA'),
              },
              {
                value: 'lokr' as const,
                label: t('trainingStudio.yue2.method.adapterLokr', 'LoKr'),
              },
              {
                value: 'dora' as const,
                label: t('trainingStudio.yue2.method.adapterDora', 'DoRA'),
              },
            ]}
          />
        </label>
      </div>
        <AitkAdapterFields form={form} setForm={setForm} set={set} field={field} fieldLocked={fieldLocked} input={input} />
    </>
  );
}
