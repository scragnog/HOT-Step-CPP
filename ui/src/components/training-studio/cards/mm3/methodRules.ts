// methodRules.ts — which adapter method the MM3 form is on, and the coupling
// rules that keep a method's flags from being left behind.
//
// Split out of `Mm3TrainCard.tsx`. These are decision tables over the form, not
// state: picking a method turns the whole LoRA family on, and every reset path
// has to apply the same coupling the `onChange` applied, which is exactly the
// kind of rule that belongs somewhere a test can call it.
//
// The card has no per-type default BUNDLE the way TrainDitForm's pickType does
// — lokrFactor/rank/alpha coexist in one flat state and only their visibility
// changes — so switching method here is just the flag set. PiSSA drops when
// hopping off plain LoRA; rsLoRA drops for HRA.

import type { PersistedForm } from '@/hooks/usePersistedForm';
import { methodOf } from '@/components/training-studio/lib/adapterMethod';
import type { Mm3Method } from '../parts/Mm3MethodRow';
import { PRESET_EXCLUDED, type FormState } from './mm3FormState';

export interface Mm3MethodRulesInput {
  form: FormState | null;
  base: FormState | null;
  set: <K extends keyof FormState>(key: K, value: FormState[K]) => void;
  /** Deletes the override, so the field keeps tracking the server default. */
  reset: <K extends keyof FormState>(key: K) => void;
  setEdits: PersistedForm<FormState>['setEdits'];
}

export function mm3MethodRules({ form, base, set, reset, setEdits }: Mm3MethodRulesInput) {
  const method: Mm3Method = form ? methodOf(form) : 'lora';

  const pickMethod = (m: Mm3Method) => {
    if (!form || m === method) return;
    if (m === 'lokr') {
      set('adapterType', 'lokr');
      return;
    }
    setEdits((prev) => ({
      ...prev,
      adapterType: 'lora',
      dora: m === 'dora',
      hira: m === 'hira',
      loha: m === 'loha',
      hra: m === 'hra',
      pissa: m === 'lora' ? form.pissa : false,
      hotPizza: m === 'lora' ? form.hotPizza : false,
      rslora: m === 'hra' ? false : form.rslora,
    }));
  };

  // PiSSA's own onChange forces hotPizza off whenever pissa goes false
  // (HOT-PiZZA needs PiSSA underneath it); resetting pissa back to a false base
  // has to apply that same coupling, or hotPizza could be left on with pissa
  // off.
  const resetPissa = () => {
    if (!base) return;
    setEdits((prev) => {
      const rest = { ...prev };
      delete rest.pissa;
      if (!base.pissa) rest.hotPizza = false;
      return rest;
    });
  };

  // HOT-PiZZA's own onChange forces pissa ON whenever hotPizza goes true. A
  // plain delete of hotPizza is not enough when a PISSA OVERRIDE is sitting
  // underneath it (pissa turned off by hand, then HOT-PiZZA reset back toward a
  // shipped recipe where base.hotPizza is true): the displayed value is
  // form.pissa && form.hotPizza, so with pissa still pinned false the icon
  // never clears. Dropping the pissa override too lets it fall back to
  // base.pissa, which is what HOT-PiZZA being on in the recipe implies.
  const resetHotPizza = () => {
    if (!base) return;
    setEdits((prev) => {
      const rest = { ...prev };
      delete rest.hotPizza;
      if (base.hotPizza) delete rest.pissa;
      return rest;
    });
  };

  // pickMethod('lokr') writes only adapterType, but every LoRA-family method
  // (m !== 'lokr') also pins dora/hira/loha/hra plus pissa/hotPizza/rslora into
  // edits — a reset that called pickMethod would leave those overrides sitting
  // in edits even after the method itself went back to the server's, pinning
  // them against any future default change. Delete the method-row keys
  // outright instead, then apply the same coupling pickMethod applies, relative
  // to the method the restored base now shows.
  const resetMethod = () => {
    if (!base) return;
    setEdits((prev) => {
      const rest = { ...prev };
      delete rest.adapterType;
      delete rest.dora;
      delete rest.hira;
      delete rest.loha;
      delete rest.hra;
      const baseMethod = methodOf(base);
      if (baseMethod !== 'lora') {
        delete rest.pissa;
        delete rest.hotPizza;
      }
      if (baseMethod === 'hra') delete rest.rslora;
      return rest;
    });
  };

  // Coupled fields reset through their own handlers so a chip never leaves one half behind.
  const resetSetting = (key: string) => {
    if (key === 'pissa') resetPissa();
    else if (key === 'hotPizza') resetHotPizza();
    else if (['adapterType', 'dora', 'hira', 'loha', 'hra'].includes(key)) resetMethod();
    else reset(key as keyof FormState);
  };

  const resetAllSettings = () =>
    setEdits(
      (prev) =>
        Object.fromEntries(
          Object.entries(prev).filter(([k]) => PRESET_EXCLUDED.has(k)),
        ) as Partial<FormState>,
    );

  return { method, pickMethod, resetMethod, resetPissa, resetHotPizza, resetSetting, resetAllSettings };
}
