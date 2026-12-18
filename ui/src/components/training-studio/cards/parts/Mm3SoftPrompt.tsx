// Mm3SoftPrompt.tsx — the Mm3 card's trainable soft prompt.
//
// Split out of `Mm3TrainCard.tsx`: the artist-token toggle, the token's three
// fields and the trainable prefix columns. The card keeps the form and the
// `set`/`reset` semantics, so this part reports edits and reads the derived
// form; it never writes the server defaults, because `reset` deletes the
// override and the base is re-derived every render.

import { useTranslation } from 'react-i18next';

import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import { INPUT } from '@/components/training-studio/lib/yue2CardUi';
import { NumField } from '@/components/training-studio/panels/TrainingNumberField';

/** The soft-prompt fields; the card's form carries more, `set` stays typed. */
export type Mm3SoftPromptFields = {
  trigger: string;
  artistTokenOn: boolean;
  artistToken: string;
  artistTokenK: number;
  artistTokenLr: number;
  prefixN: number;
  regDatasetId: string;
};

export type Mm3SoftPromptProps<S extends Mm3SoftPromptFields> = {
  form: S;
  base: S;
  set: <K extends keyof S>(key: K, value: S[K]) => void;
  reset: <K extends keyof S>(key: K) => void;
  setEdits: (value: Partial<S> | ((prev: Partial<S>) => Partial<S>)) => void;
};

export function Mm3SoftPrompt<S extends Mm3SoftPromptFields>({
  form,
  base,
  set,
  reset,
  setEdits,
}: Mm3SoftPromptProps<S>) {
  const { t } = useTranslation();
  return (
    <div className="rounded-lg border border-zinc-200 dark:border-white/10 p-3 flex flex-col gap-2">
      <span className="text-xs font-semibold text-zinc-800 dark:text-zinc-200">
        {t('trainingStudio.mm3.softPromptGroup', 'Soft prompt (trainable, this run)')}
      </span>
      <span className="text-[10px] text-zinc-500 leading-snug">
        {t(
          'trainingStudio.mm3.softPromptGroupHelp',
          'A named token adds k learned vectors behind a placeholder in every caption; the ' +
            'prefix adds n trainable key/value columns per layer. Both train WITH the LoRA ' +
            'and ship in the same adapter file. Different mechanism from "History before ' +
            'crop" below, which is FROZEN real-audio context, not a trained parameter.',
        )}
      </span>
      <Toggle
        accent="amber"
        checked={form.artistTokenOn}
        onChange={(on) => {
          setEdits((prev) => ({
            ...prev,
            artistTokenOn: on,
            artistToken:
              on && !form.artistToken.trim()
                ? form.trigger.trim() || 'artist'
                : form.artistToken,
          }));
        }}
        defaultValue={base.artistTokenOn}
        onReset={() => reset('artistTokenOn')}
        label={t('trainingStudio.mm3.artistTokenOn', 'Train an artist token')}
        info={t(
          'trainingStudio.mm3.artistTokenOnInfo',
          'Adds a named token whose learned vectors sit behind a placeholder in every ' +
            'training caption, trained alongside the LoRA. Off: no soft-prompt token is ' +
            'added — only the LoRA weights carry the identity.',
        )}
      />
      {form.artistTokenOn && (
        <div className="grid grid-cols-3 gap-2">
          <label className="flex flex-col gap-1">
            <ParamLabel
              label={t('trainingStudio.mm3.artistToken', 'Token name')}
              info={t(
                'trainingStudio.mm3.artistTokenInfo',
                'The placeholder word the learned vectors attach to in captions. ' +
                  'Defaults to the trigger word if one is set.',
              )}
              className="text-[10px] text-zinc-500"
              onReset={
                form.artistToken !== base.artistToken
                  ? () => reset('artistToken')
                  : undefined
              }
            />
            <input
              className={INPUT}
              value={form.artistToken}
              onChange={(e) =>
                set('artistToken', e.target.value.replace(/[^A-Za-z0-9_-]/g, ''))
              }
            />
          </label>
          <NumField
            label={t('trainingStudio.mm3.artistTokenK', 'Token vectors (k)')}
            value={form.artistTokenK}
            onChange={(v) => set('artistTokenK', v)}
            defaultValue={base.artistTokenK}
            onReset={() => reset('artistTokenK')}
            meta={t('trainingStudio.mm3.artistTokenKMeta', 'default 32')}
            info={t(
              'trainingStudio.mm3.artistTokenKInfo',
              'How many learned vectors the artist token adds behind its placeholder. More ' +
                'vectors give the token more room to encode identity but add trainable ' +
                'parameters; fewer is cheaper but may undercapture it.',
            )}
          />
          <NumField
            label={t('trainingStudio.mm3.artistTokenLr', 'Token LR')}
            value={form.artistTokenLr}
            onChange={(v) => set('artistTokenLr', v)}
            step={0.0005}
            defaultValue={base.artistTokenLr}
            onReset={() => reset('artistTokenLr')}
            meta={t('trainingStudio.mm3.artistTokenLrMeta', 'default 0.005')}
            info={t(
              'trainingStudio.mm3.artistTokenLrInfo',
              'The learning rate for the artist token and its vectors, separate from the ' +
                "adapter's own learning rate above. Higher moves the token's identity in " +
                'faster but risks overshooting; lower is safer but slower to bake in.',
            )}
          />
        </div>
      )}
      <NumField
        label={t('trainingStudio.mm3.prefixN', 'Prefix columns (trainable)')}
        value={form.regDatasetId ? 0 : form.prefixN}
        onChange={(v) => set('prefixN', Math.max(0, Math.min(64, v)))}
        disabled={!!form.regDatasetId}
        defaultValue={base.prefixN}
        onReset={() => reset('prefixN')}
        info={
          (form.regDatasetId
            ? t(
                'trainingStudio.mm3.prefixNVsReg',
                'Unavailable with a regularisation dataset: the prior capture needs an inert ' +
                  'model, and a prefix is non-zero from initialisation. The engine refuses ' +
                  'the pair.',
              )
            : t(
                'trainingStudio.mm3.prefixNInfo',
                'n trainable key/value columns per layer that every position attends to. 0 = off. ' +
                  'Not the frozen history prefix below — this one trains.',
              )) as string
        }
      />
    </div>
  );
}
