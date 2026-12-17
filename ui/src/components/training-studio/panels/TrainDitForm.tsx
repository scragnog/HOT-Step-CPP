// TrainDitForm.tsx — the DiT LoRA training controls
//
// Structural sibling of TrainLmForm: four visible controls (name, quality dial,
// target loss, epoch cap) and everything else behind the Advanced drawer, same
// pattern as PreprocessOptionsForm.
//
// The base model is a READ-ONLY chip, not a picker. The cached latents, context
// latents and encoder states in a preprocess variant are that DiT's own outputs,
// so training against a different base is meaningless — the server resolves
// --dit from preprocess_meta.json and ignores anything the client sends.

import React from 'react';
import { Loader2, Waves } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { LABEL } from '@/components/shared/layout/formField';
import { clamp } from '@/utils/format/clamp';
import { methodOf } from '../lib/adapterMethod';
import { NumericField, type NumericFieldProps } from '../shared/NumericField';
import { TrainingFormShell } from '../shared/TrainingFormShell';
import { readNumeric } from '../lib/numericInput';
import { isValidAdapterName } from '../lib/adapterName';
import type { DitAdapterType, TrainDitStage } from '@/services/trainingApi';
import {
  ALL_STAGES,
  DIT_LOKR_CROP_FRAMES,
  DIT_LOKR_EPOCHS,
  DIT_LOKR_TARGET_LOSS,
  DIT_QUALITY_PRESETS,
  LATENT_FPS,
  TRAIN_DIT_DEFAULTS,
  TRAIN_DIT_LOKR_DEFAULTS,
  deriveCropMode,
  secondsToFrames,
  type CropMode,
  type DitMethod,
  type DitQuality,
  type TrainDitFormState,
} from './trainDit/model';
import { TrainDitBasicFields } from './trainDit/TrainDitBasicFields';
import { TrainDitAdvanced } from './trainDit/TrainDitAdvanced';
import type { DitFormContext, DitSchedule } from './trainDit/context';

export { TRAIN_DIT_LOKR_DEFAULTS };
export type { TrainDitFormState };

interface Props {
  value: TrainDitFormState;
  onChange: (patch: Partial<TrainDitFormState>) => void;
  /** The variant's own DiT, from trainDitStatus.ditModel. Read-only. */
  ditModel: string;
  /** Usable cached songs in the variant, from trainDitStatus.sampleCount. Only
   *  feeds the schedule preview; 0/absent simply hides it. */
  sampleCount?: number;
  /** Locks every control (a job is running, or a start is in flight). */
  disabled?: boolean;
  starting?: boolean;
  onStart: () => void;
  /** Place the controls inside a folding stage while keeping its validated action visible. */
  renderLayout?: (controls: React.ReactNode, action: React.ReactNode) => React.ReactNode;
}

export const TrainDitForm: React.FC<Props> = ({
  value,
  onChange,
  ditModel,
  sampleCount,
  disabled,
  starting,
  onStart,
  renderLayout,
}) => {
  const { t } = useTranslation();

  const lock = !!disabled;

  // Schedule preview — deliberately the SAME arithmetic the engine runs in
  // dit-train-run.h: stepsPerEpoch = ceil(n / (batch * gradAccum)), then a
  // warmup floored at 50 steps and capped at half the run. Surfaced because
  // effective batch and warmup length are exactly the two quantities a ported
  // learning rate silently depends on, and getting them wrong blew up three
  // LoKR runs (2026-07-29). Hidden until the variant reports a sample count.
  const schedule = React.useMemo<DitSchedule>(() => {
    const n = Math.max(0, Math.trunc(sampleCount ?? 0));
    if (n === 0) return null;
    const winSongs = Math.max(1, Math.trunc(value.batch) * Math.trunc(value.gradAccum));
    const steps = Math.max(1, Math.ceil(n / winSongs) * Math.max(1, Math.trunc(value.epochs)));
    let warmup = 0;
    if (value.warmupRatio > 0) {
      warmup = clamp(Math.trunc(steps * value.warmupRatio), 50, Math.trunc(steps / 2));
      if (warmup < 1) warmup = 0; // only reachable at steps === 1
    }
    return { steps, effectiveBatch: Math.min(winSongs, n), warmup };
  }, [sampleCount, value.batch, value.gradAccum, value.epochs, value.warmupRatio]);

  // Display unit for `crop`. Seeded from the incoming state, then re-seeded
  // whenever something outside the component (a preset load, an adapter-type
  // swap) moves `crop` across the auto boundary — which is the only move the
  // current mode can no longer represent.
  const [cropMode, setCropMode] = React.useState<CropMode>(() => deriveCropMode(value));
  // Render-time re-seed: the mode follows `value` whenever the two disagree,
  // which after the set is never (the set makes them agree).
  if ((cropMode === 'auto') !== (value.crop === 0)) {
    setCropMode(deriveCropMode(value));
  }

  // The server's ADAPTER_NAME_RE (§4.5 step 6) and the empty-box rule each have
  // one owner, shared with TrainLmForm (lib/adapterName, lib/numericInput).
  const trimmed = value.adapterName.trim();
  const adapterNameOk = isValidAdapterName(value.adapterName);
  const num = readNumeric;

  const toggleStage = (stage: TrainDitStage, on: boolean) => {
    const next = ALL_STAGES.filter((s) => (s === stage ? on : value.stages.includes(s)));
    onChange({ stages: next });
  };

  const pickQuality = (q: DitQuality) =>
    onChange({
      quality: q,
      ...DIT_QUALITY_PRESETS[q],
      ...(value.adapterType === 'lokr'
        ? { targetLoss: DIT_LOKR_TARGET_LOSS[q], epochs: DIT_LOKR_EPOCHS[q] }
        : {}),
      // Presets carry exact-mode crop caps; re-pinning cropMax in flash mode
      // would silently kill the full-song lift.
      ...(value.attnBackend === 'flash' ? { cropMax: 0 } : {}),
    });

  // §4: switching adapter type swaps the WHOLE form state to that type's
  // default set (simplest option the plan sanctions over per-field "was it
  // touched" tracking) — except the adapter name, which is the one field
  // losing on a toggle would actually cost the user something.
  const pickType = (ty: DitAdapterType) => {
    if (ty === value.adapterType) return;
    const defaults = ty === 'lokr' ? TRAIN_DIT_LOKR_DEFAULTS : TRAIN_DIT_DEFAULTS;
    setCropMode(deriveCropMode(defaults));
    onChange({ ...defaults, adapterName: value.adapterName });
  };

  // The five LoRA-family methods differ by one flag; hopping in from LoKR is
  // the same whole-form reset pickType does, then the flag. PiSSA is a
  // plain-LoRA init and rsLoRA has no meaning for reflections, so both drop
  // when the method they cannot apply to is picked.
  const method = methodOf(value);
  const pickMethod = (m: DitMethod) => {
    if (m === method) return;
    if (m === 'lokr') {
      pickType('lokr');
      return;
    }
    const flags = {
      dora: m === 'dora',
      hira: m === 'hira',
      loha: m === 'loha',
      hra: m === 'hra',
      pissa: m === 'lora' ? value.pissa : false,
      rslora: m === 'hra' ? false : value.rslora,
    };
    if (value.adapterType === 'lokr') {
      setCropMode(deriveCropMode(TRAIN_DIT_DEFAULTS));
      onChange({ ...TRAIN_DIT_DEFAULTS, adapterName: value.adapterName, ...flags });
    } else {
      onChange(flags);
    }
  };

  const pickCropMode = (mode: CropMode) => {
    setCropMode(mode);
    if (mode === 'auto') {
      onChange({ crop: 0 });
    } else if (value.crop === 0) {
      // seconds <-> frames is lossless (same field, same number), so only the
      // hop out of auto has to invent one. Land on the documented 60 s window.
      onChange({ crop: DIT_LOKR_CROP_FRAMES });
    }
  };

  const setCropValue = (raw: string) => {
    if (cropMode === 'seconds') {
      onChange({ crop: secondsToFrames(num(raw, DIT_LOKR_CROP_FRAMES / LATENT_FPS)) });
    } else {
      onChange({ crop: num(raw, 0) });
    }
  };

  const isLokr = value.adapterType === 'lokr';

  // The defaults to reset against: LoKR and LoRA/DoRA/HiRA/LoHa/HRA share the
  // same form shape but different numbers for several fields, and
  // TRAIN_DIT_LOKR_DEFAULTS already carries the right value for every one of
  // them (it spreads TRAIN_DIT_DEFAULTS and overrides only where LoKR's
  // validated recipe differs) — so resetting a field is just "write back D's
  // copy of it", with no isLokr branching needed at the call site.
  const D = isLokr ? TRAIN_DIT_LOKR_DEFAULTS : TRAIN_DIT_DEFAULTS;
  const onReset = <K extends keyof TrainDitFormState>(key: K) =>
    !lock && value[key] !== D[key]
      ? () => onChange({ [key]: D[key] } as Partial<TrainDitFormState>)
      : undefined;

  /** Field label + hover explanation. `key` is the i18n suffix under
   *  trainingStudio.train.dit.*; the explanation is that key + "Info", so the
   *  two cannot drift apart. `meta` is the default/range line — numbers only,
   *  which is why it is not a translated string. */
  const P = (key: string, meta?: string, opts?: { className?: string; onReset?: () => void }) => (
    <ParamLabel
      label={t(`trainingStudio.train.dit.${key}`)}
      info={t(`trainingStudio.train.dit.${key}Info`)}
      meta={meta}
      className={opts?.className ?? LABEL}
      onReset={opts?.onReset}
    />
  );

  /** A numeric row: the label and its hover text are the same key pair `P`
   *  uses, so a field cannot end up with one and not the other. */
  const N = (key: string, props: Omit<NumericFieldProps, 'label' | 'info'>) => (
    <NumericField
      label={t(`trainingStudio.train.dit.${key}`)}
      info={t(`trainingStudio.train.dit.${key}Info`)}
      {...props}
    />
  );

  const cropShown =
    cropMode === 'seconds' ? Math.round((value.crop / LATENT_FPS) * 10) / 10 : value.crop;

  // cropMax below cropMin is a 400 from the server (§4.5 step 7); flag it here.
  // 0 = unpinned (flash mode lifts the cap server-side), so only a real pin
  // has to clear cropMin.
  const cropRangeOk = value.cropMax === 0 || value.cropMax >= value.cropMin;
  const tWindowOk = value.tMin < value.tMax;
  // Server range: -1 or [2,64] (§2.1). 0/1/negative-not-(-1) values are refused.
  const lokrFactorOk = value.lokrFactor === -1 || (value.lokrFactor >= 2 && value.lokrFactor <= 64);
  // The server accepts crop 0 (auto) or 128..8192 — the 2..126 band the stepper
  // walks through is a guaranteed 400. Same for lr (strictly > 0) and seed.
  const cropOk = value.crop === 0 || (value.crop >= 128 && value.crop <= 8192);
  const lrOk = value.learningRate > 0 && value.learningRate <= 1;
  const seedOk = value.seed >= 0 && value.seed <= 2147483647;

  const ctx: DitFormContext = {
    value,
    onChange,
    lock,
    t,
    P,
    N,
    onReset,
    D,
    isLokr,
    method,
    cropMode,
    cropShown,
    pickCropMode,
    setCropValue,
    pickQuality,
    pickType,
    pickMethod,
    toggleStage,
    num,
    trimmed,
    adapterNameOk,
    cropRangeOk,
    tWindowOk,
    lokrFactorOk,
    cropOk,
    lrOk,
    seedOk,
    schedule,
    ditModel,
  };

  const controls = (
    <div className="flex flex-col gap-4">
      <TrainDitBasicFields ctx={ctx} />
      <TrainDitAdvanced ctx={ctx} />
    </div>
  );
  const action = (
    <button
      onClick={onStart}
      disabled={
        lock ||
        !adapterNameOk ||
        !cropRangeOk ||
        !tWindowOk ||
        !cropOk ||
        !lrOk ||
        !seedOk ||
        !lokrFactorOk ||
        value.stages.length === 0
      }
      className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg text-sm font-semibold bg-amber-500 text-black hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
    >
      {starting ? <Loader2 size={15} className="animate-spin" /> : <Waves size={15} />}
      {t('trainingStudio.train.dit.start')}
    </button>
  );
  return <TrainingFormShell controls={controls} action={action} renderLayout={renderLayout} />;
};
