import React from 'react';
import { Cpu, Loader2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { LABEL } from '@/components/shared/layout/formField';
import { methodOf } from '../lib/adapterMethod';
import { NumericField, type NumericFieldProps } from '../shared/NumericField';
import { TrainingFormShell } from '../shared/TrainingFormShell';
import { readNumeric } from '../lib/numericInput';
import { isValidAdapterName } from '../lib/adapterName';
import {
  ALL_STAGES,
  LM_SIZES,
  TRAIN_LM_DEFAULTS,
  type LmMethod,
  type Props,
  type TrainLmFormState,
} from './trainLm/model';
import type { TrainLmStage } from '@/services/trainingApi';
import { LmFormContext, type LmFormApi } from './trainLm/lmFormContext';
import { LmBasicsFields } from './trainLm/LmBasicsFields';
import { LmSoftPromptFields } from './trainLm/LmSoftPromptFields';
import { LmAdvancedFields } from './trainLm/LmAdvancedFields';

export type { TrainLmFormState } from './trainLm/model';
export { TRAIN_LM_DEFAULTS } from './trainLm/model';

export const TrainLmForm: React.FC<Props> = ({
  capabilities,
  value,
  onChange,
  disabled,
  starting,
  onStart,
  vram,
  renderLayout,
}) => {
  const { t } = useTranslation();

  const tl = capabilities?.trainLm;
  const sizes = tl?.sizes?.length ? tl.sizes : LM_SIZES;
  // Only bases whose name carries the selected size token — the same `-<size>-`
  // rule pickLmFor() uses. All three sizes are now trainable, but the base file
  // must still match the declared size: picking a 4B base at size 0.6B is
  // accepted by the route, the runner then STOPS ace-server, and only then does
  // ace-train infer the real size from the weights and exit 1.
  const sizeToken = new RegExp(`-${value.lmSize.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}-`, 'i');
  const lmModels = (tl?.lmModels ?? []).filter((n) => sizeToken.test(n));
  // '' means "no installed base matches this size" — the server would 400.
  const defaultForSize = tl?.defaultLmBySize?.[value.lmSize] ?? '';
  // A cold boot with ace-server unreachable leaves the CACHED model snapshot
  // empty, so defaultLmBySize is '' for every size even though the file is
  // installed. Saying "download one in the Model Manager" then is simply wrong,
  // and the POST would succeed (the route re-probes). Distinguish the two, as
  // PreprocessOptionsForm does for its own model list.
  const modelsUnknown = capabilities?.engine?.up === false && (tl?.lmModels?.length ?? 0) === 0;
  const noLmForSize = !value.lmModel && defaultForSize === '' && !modelsUnknown;
  const lock = !!disabled;

  // The server's ADAPTER_NAME_RE and the empty-box rule each have one owner,
  // shared with TrainDitForm (lib/adapterName, lib/numericInput).
  const adapterNameOk = isValidAdapterName(value.adapterName);
  const num = readNumeric;

  const toggleStage = (stage: TrainLmStage, on: boolean) => {
    const next = ALL_STAGES.filter((s) => (s === stage ? on : value.stages.includes(s)));
    onChange({ stages: next });
  };

  // The LM form has no per-type default BUNDLE the way TrainDitForm's pickType
  // does (lokrDim/rank/alpha already live side by side in one flat state, only
  // their visibility changes), so switching method here is just the flag set —
  // no whole-form reset needed. PiSSA drops when hopping off plain LoRA; rsLoRA
  // drops for HRA, which has no meaning for reflections.
  const method = methodOf(value);
  const pickMethod = (m: LmMethod) => {
    if (m === method) return;
    if (m === 'lokr') {
      onChange({ adapterType: 'lokr' });
      return;
    }
    onChange({
      adapterType: 'lora',
      dora: m === 'dora',
      hira: m === 'hira',
      loha: m === 'loha',
      hra: m === 'hra',
      pissa: m === 'lora' ? value.pissa : false,
      hotPizza: m === 'lora' ? value.hotPizza : false,
      rslora: m === 'hra' ? false : value.rslora,
    });
  };

  const D = TRAIN_LM_DEFAULTS;
  const onReset = <K extends keyof TrainLmFormState>(key: K) =>
    !lock && value[key] !== D[key]
      ? () => onChange({ [key]: D[key] } as Partial<TrainLmFormState>)
      : undefined;

  /** Field label + hover explanation. `key` is the i18n suffix under
   *  trainingStudio.train.*; the explanation is that key + "Info", so the two
   *  can never drift apart. `meta` is the default/range line — numbers only,
   *  which is why it is not a translated string. */
  const P = (key: string, meta?: string, opts?: { className?: string; onReset?: () => void }) => (
    <ParamLabel
      label={t(`trainingStudio.train.${key}`)}
      info={t(`trainingStudio.train.${key}Info`)}
      meta={meta}
      className={opts?.className ?? LABEL}
      onReset={opts?.onReset}
    />
  );

  /** A numeric row: the label and its hover text are the same key pair `P`
   *  uses, so a field cannot end up with one and not the other. */
  const N = (key: string, props: Omit<NumericFieldProps, 'label' | 'info'>) => (
    <NumericField
      label={t(`trainingStudio.train.${key}`)}
      info={t(`trainingStudio.train.${key}Info`)}
      {...props}
    />
  );

  const api: LmFormApi = {
    value,
    onChange,
    lock,
    D,
    t,
    num,
    onReset,
    toggleStage,
    pickMethod,
    method,
    adapterNameOk,
    sizes,
    defaultForSize,
    lmModels,
    modelsUnknown,
    noLmForSize,
    vram: vram ?? null,
    P,
    N,
  };
  const controls = (
    <LmFormContext.Provider value={api}>
      <div className="flex flex-col gap-4">
        <LmBasicsFields />
        <LmSoftPromptFields />
        <LmAdvancedFields />
      {noLmForSize && (
        <div className="px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
          {t('trainingStudio.train.noLmForSize', { size: value.lmSize })}
        </div>
      )}

      {modelsUnknown && (
        <div className="px-3 py-2 rounded-lg border border-amber-500/25 bg-amber-500/10 text-xs text-amber-600 dark:text-amber-400">
          {t('trainingStudio.preprocess.engineDownForModels')}
        </div>
      )}
    </div>
  );
    </LmFormContext.Provider>
  );
  const action = (
    <button
      onClick={onStart}
      disabled={lock || noLmForSize || !adapterNameOk || value.stages.length === 0}
      className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
    >
      {starting ? <Loader2 size={15} className="animate-spin" /> : <Cpu size={15} />}
      {t('trainingStudio.train.start')}
    </button>
  );
  return <TrainingFormShell controls={controls} action={action} renderLayout={renderLayout} />;
};
