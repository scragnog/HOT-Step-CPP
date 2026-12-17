// Mm3AdvancedDrawer.tsx — the MM3 card's Advanced drawer: the disclosure and
// the three sections behind it (the numeric knobs and method row, the base and
// evaluation pair, and the crop position).
//
// Split out of `Mm3TrainCard.tsx`. The drawer's open state lives here because it
// is local to the disclosure: the card has no other use for it, and nothing
// outside needs to know whether it is open.

import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ChevronDown, ChevronRight } from 'lucide-react';

import type { PersistedForm } from '@/hooks/usePersistedForm';
import type { Mm3Status } from '@/services/training/mm3-types';
import type { Mm3Method } from '../parts/Mm3MethodRow';
import type { FormState } from './mm3FormState';
import { Mm3AdvancedFields } from './Mm3AdvancedFields';
import { Mm3BaseFields } from './Mm3BaseFields';
import { Mm3CropFields } from './Mm3CropFields';

export type Mm3AdvancedDrawerProps = {
  form: FormState;
  /** The server-derived defaults the reset icons compare against. */
  base: FormState;
  set: <K extends keyof FormState>(key: K, value: FormState[K]) => void;
  reset: <K extends keyof FormState>(key: K) => void;
  setEdits: PersistedForm<FormState>['setEdits'];
  method: Mm3Method;
  baseMethod: Mm3Method;
  onPick: (m: Mm3Method) => void;
  onResetMethod: () => void;
  onResetPissa: () => void;
  onResetHotPizza: () => void;
  status: Mm3Status | null;
  flashSupported: boolean;
  flashCalibrated: boolean;
  attnEffective: 'exact' | 'flash';
};

export const Mm3AdvancedDrawer: React.FC<Mm3AdvancedDrawerProps> = (props) => {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const { form, base, set, reset, setEdits, method, baseMethod, status } = props;

  return (
    <>
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1 mt-3 text-[11px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors"
      >
        {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        {t('trainingStudio.mm3.advanced', 'Advanced')}
      </button>

      {open && (
        <div className="mt-3 pl-3 border-l-2 border-zinc-200 dark:border-white/10 flex flex-col gap-3">
          <Mm3AdvancedFields
            form={form}
            base={base}
            set={set}
            reset={reset}
            setEdits={setEdits}
            method={method}
            baseMethod={baseMethod}
            onPick={props.onPick}
            onResetMethod={props.onResetMethod}
            onResetPissa={props.onResetPissa}
            onResetHotPizza={props.onResetHotPizza}
            flashSupported={props.flashSupported}
            flashCalibrated={props.flashCalibrated}
            attnEffective={props.attnEffective}
            engineBackend={status?.engineBackend}
          />
          <Mm3BaseFields
            form={form}
            base={base}
            set={set}
            reset={reset}
            status={status}
            attnEffective={props.attnEffective}
            flashCalibrated={props.flashCalibrated}
          />
          <Mm3CropFields form={form} base={base} set={set} reset={reset} status={status} />
        </div>
      )}
    </>
  );
};
