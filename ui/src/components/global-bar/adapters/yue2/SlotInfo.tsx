// SlotInfo.tsx — one slot's picker and what the picked adapter is: its trigger
// word (embedded, inferred, or typed by the user), its provenance line, and
// whether it is merged yet.
//
// The trigger is not decoration. A YuE2 adapter is addressed by the word it was
// trained under, and a style prompt that does not lead with it gets a model that
// has been nudged and not much else.
import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertTriangle } from 'lucide-react';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { formatBytes } from '@/utils/format/format';
import { formatLoss } from '@/utils/format/format';
import { isPresent } from '@/utils/guards';
import type { BackendModelCatalogue } from '@/stores/backendStore';
import { AdapterPicker, type AdapterPickerEntry } from '../AdapterPicker';
import { shortName, type SlotKind } from './model';

export interface SlotInfoProps {
  kind: SlotKind;
  /** Heading for this half; named `label` because `title` reads as a native
   *  tooltip. */
  label: string;
  blurb: string;
  paths: string[];
  meta: NonNullable<BackendModelCatalogue['lmAdapterMeta']>;
  selected: string;
  inForce: boolean;
  loadedVariant: string;
  disabled: boolean;
  onPick: (path: string) => void;
  /** Save a typed trigger word for an adapter file that carries none. */
  onTrigger: (path: string, trigger: string) => Promise<void>;
}

export const SlotInfo: React.FC<SlotInfoProps> = ({
  label,
  blurb,
  paths,
  meta,
  selected,
  inForce,
  loadedVariant,
  disabled,
  onPick,
  onTrigger,
}) => {
  const { t } = useTranslation();
  const entry = selected ? meta[selected] : undefined;
  // Trained on another variant: the engine re-bases it onto the loaded LM.
  const variantName = (v: string) => v || t('globalBar.yue2BaseVariant', 'YuE2 base');
  const home =
    typeof entry?.home === 'string' && entry.home !== loadedVariant ? variantName(entry.home) : '';
  // A trigger the file itself (or its run/dataset) carries is shown as-is; one
  // the user typed, or none at all, is an editable LoRA trigger word field.
  const triggerEmbedded = !!entry?.trigger && !entry.triggerManual;
  const initialTrigger = entry?.triggerManual ? (entry.trigger ?? '') : '';
  const [triggerDraft, setTriggerDraft] = useState(initialTrigger);
  // A different adapter (or a saved trigger) resets the field during render.
  const [triggerSyncedFrom, setTriggerSyncedFrom] = useState(initialTrigger);
  if (initialTrigger !== triggerSyncedFrom) {
    setTriggerSyncedFrom(initialTrigger);
    setTriggerDraft(initialTrigger);
  }
  const saveTrigger = () => {
    const typed = triggerDraft.trim();
    const saved = entry?.triggerManual ? (entry.trigger ?? '') : '';
    if (selected && typed !== saved) void onTrigger(selected, typed);
  };

  return (
    <div className="space-y-3">
      <div>
        <ParamLabel
          label={label}
          info={blurb}
          rootClassName="flex mb-1.5"
          className="text-xs font-medium text-zinc-500 uppercase tracking-wider"
        />
        <AdapterPicker
          selected={selected}
          entries={paths.map<AdapterPickerEntry>((p) => {
            const label = meta[p]?.label || shortName(p);
            const h = meta[p]?.home;
            return {
              path: p,
              label,
              tags: typeof h === 'string' && h !== loadedVariant ? [variantName(h)] : undefined,
            };
          })}
          noneLabel={t('globalBar.yue2AdapterBase', 'None — base model')}
          missingLabel={t('globalBar.yue2AdapterMissing', '(file not found)')}
          labelForMissing={shortName}
          disabled={disabled}
          placeholder={t('globalBar.yue2AdapterBase', 'None — base model') as string}
          onChange={(v) => onPick(v)}
        />
      </div>

      {selected && (
        <div className="px-3 py-2 rounded-xl bg-zinc-100/50 dark:bg-zinc-800/50 border border-zinc-200 dark:border-white/5 space-y-1">
          {triggerEmbedded ? (
            <div className="flex items-baseline gap-2">
              <span className="text-[10px] uppercase tracking-wider text-zinc-500">
                {t('globalBar.yue2AdapterTrigger', 'Trigger')}
              </span>
              <span className="text-xs font-mono text-emerald-500 select-all break-all">
                {entry!.trigger}
              </span>
            </div>
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center gap-2">
                <ParamLabel
                  label={t('globalBar.yue2AdapterManualTrigger', 'LoRA trigger word')}
                  info={t(
                    'globalBar.yue2AdapterManualTriggerInfo',
                    'This adapter carries no trigger word. If you know the word it was trained with, type it here: it is put at the start of the style prompt for every render with this adapter. Saved for this adapter file when you leave the box or press Enter; clear it to stop.',
                  )}
                  className="text-[10px] uppercase tracking-wider text-zinc-500 shrink-0"
                />
                <input
                  type="text"
                  value={triggerDraft}
                  onChange={(e) => setTriggerDraft(e.target.value)}
                  onBlur={saveTrigger}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') saveTrigger();
                  }}
                  disabled={disabled}
                  placeholder={t('globalBar.yue2AdapterManualTriggerPlaceholder', 'none')}
                  className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-white dark:bg-zinc-900 border border-zinc-300 dark:border-white/10 text-xs font-mono text-zinc-700 dark:text-zinc-300 placeholder:text-zinc-400 dark:placeholder:text-zinc-600 outline-none focus:border-emerald-500/40 disabled:opacity-50"
                />
              </div>
              {!entry?.triggerManual && (
                <div className="flex gap-2 items-start">
                  <AlertTriangle size={12} className="text-amber-500 flex-shrink-0 mt-0.5" />
                  <p className="text-[10px] text-amber-500/90 leading-relaxed">
                    {t(
                      'globalBar.yue2AdapterNoTrigger',
                      'This adapter records no trigger word, so there is no phrase that reliably calls its style up. It was trained without one.',
                    )}
                  </p>
                </div>
              )}
            </div>
          )}
          {entry?.triggerInferred && (
            <p className="text-[10px] text-amber-500/90 leading-relaxed">
              {t(
                'globalBar.yue2AdapterInferredTrigger',
                'Dataset tag inferred for this joint checkpoint. The adapter was trained without the trigger phrase; adding it to the prompt is experimental.',
              )}
            </p>
          )}
          {triggerEmbedded && !entry!.triggerInferred && (
            <p className="text-[10px] text-zinc-600 dark:text-zinc-500 leading-relaxed">
              {t(
                'globalBar.yue2AdapterTriggerUse',
                'Start the style prompt with this word — it is how the adapter is addressed.',
              )}
            </p>
          )}
          <p className="text-[10px] text-zinc-600 dark:text-zinc-500 leading-relaxed">
            {[
              entry?.dataset,
              entry?.rank ? `rank ${entry.rank}` : '',
              entry?.steps ? `${entry.steps} steps` : '',
              entry?.final ? 'final export' : '',
              formatBytes(entry?.bytes, { zero: '' }),
            ]
              .filter(isPresent)
              .join(' · ')}
          </p>
          <p className="text-[10px] text-zinc-500 font-mono break-all">{selected}</p>
          <p className="text-[11px] text-zinc-700 dark:text-zinc-300 tabular-nums">
            {typeof entry?.loss === 'number' && Number.isFinite(entry.loss)
              ? t('globalBar.yue2AdapterLoss', 'Mean of last 20 logged losses: {{loss}}', {
                  loss: formatLoss(entry.loss),
                })
              : t('globalBar.yue2AdapterLossUnknown', 'Training loss: not recorded')}
            {typeof entry?.valLoss === 'number' &&
              Number.isFinite(entry.valLoss) &&
              ` · ${t('globalBar.yue2AdapterVal', 'Held-out val: {{val}}', { val: formatLoss(entry.valLoss) })}`}
          </p>
          {/* Chosen vs merged: the delta is baked in at load, so a fresh pick
              is not in force until the next generation warms the model.
              Saying "merged" while nothing is merged would be a lie for that
              window, and with two slots it is a per-slot answer. */}
          <p className="text-[10px] text-zinc-600 dark:text-zinc-500 leading-relaxed">
            {inForce
              ? t('globalBar.yue2AdapterInForce', 'Merged into the resident model now.')
              : t(
                  'globalBar.yue2AdapterPending',
                  'The selected adapter or strength takes effect when the model next loads; the next generation may need a reload.',
                )}
          </p>
        </div>
      )}

      {home && (
        <p className="text-[11px] text-emerald-600 dark:text-emerald-400 leading-relaxed">
          {t(
            'globalBar.yue2AdapterRebased',
            'Trained on {{home}}: re-based onto {{loaded}}. The layers it targets move toward {{home}} before it merges, which needs a {{home}} LM installed.',
            { home, loaded: variantName(loadedVariant) },
          )}
        </p>
      )}
    </div>
  );
};
