// Mm3TriggerField.tsx — the MM3 card's trigger word and its training flag.
//
// Split out of `Mm3TrainCard.tsx`. The toggle is a SIBLING of the input, not a
// child: a label nested inside a label is invalid and clicking the toggle would
// focus the text input instead.

import React from 'react';
import { useTranslation } from 'react-i18next';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { INPUT } from '@/components/training-studio/lib/yue2CardUi';

/** The trigger fields this part reads; the rest of the form stays in the card. */
type Mm3TriggerFields = {
  trigger: string;
  triggerPrepend: boolean;
};

export type Mm3TriggerFieldProps = {
  form: Mm3TriggerFields;
  /** The server-derived defaults the reset icons compare against. */
  base: Mm3TriggerFields;
  set: (key: keyof Mm3TriggerFields, value: Mm3TriggerFields[keyof Mm3TriggerFields]) => void;
  reset: (key: keyof Mm3TriggerFields) => void;
};

export const Mm3TriggerField: React.FC<Mm3TriggerFieldProps> = ({ form, base, set, reset }) => {
  const { t } = useTranslation();

  return (
    <>
      <label className="flex flex-col gap-1 mt-3">
        <ParamLabel
          label={t('trainingStudio.mm3.trigger', 'Trigger word')}
          info={t(
            'trainingStudio.mm3.triggerInfo',
            'A word associated with this adapter. Typed into a prompt at render time, it invokes ' +
              "the adapter's identity. Leave blank to skip triggering entirely — the adapter still " +
              'trains and still loads, it just has no invocation word.',
          )}
          className="text-[11px] font-medium text-zinc-500 uppercase tracking-wider"
        />
        <input
          className={INPUT}
          value={form.trigger}
          onChange={(e) => set('trigger', e.target.value)}
        />
      </label>
      <Toggle
        accent="amber"
        className="mt-2"
        checked={form.triggerPrepend}
        onChange={(v) => set('triggerPrepend', v)}
        disabled={!form.trigger.trim()}
        defaultValue={base.triggerPrepend}
        onReset={() => reset('triggerPrepend')}
        label={t('trainingStudio.mm3.triggerPrepend', 'Train the trigger')}
        info={t(
          'trainingStudio.mm3.triggerPrependHint',
          'Puts "trigger, " at the front of every training caption, in memory — your files ' +
            'are not touched. Leave this ON. Off: the word is only recorded in the ' +
            'adapter sidecar and never learned, so typing it at render time bolts an unseen ' +
            'token sequence onto your prompt and makes the result WORSE, not better.',
        )}
      />
    </>
  );
};
