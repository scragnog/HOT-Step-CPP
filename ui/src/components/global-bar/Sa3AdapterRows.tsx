import { useTranslation } from 'react-i18next';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { Toggle } from '@/components/shared/controls/Toggle';
import type { StableStepAdapterList } from '@/queries/global-models/options';
import type { Sa3AdapterSelection } from '@/stores/globalParamsStore';
import { formatPercent } from '@/utils/format/format';

interface Props {
  catalogue: StableStepAdapterList['adapters'];
  selection: Sa3AdapterSelection[];
  onChange: (selection: Sa3AdapterSelection[]) => void;
}

export function Sa3AdapterRows({ catalogue, selection, onChange }: Props) {
  const { t } = useTranslation();
  const setAdapter = (
    name: string,
    patch: Partial<Pick<Sa3AdapterSelection, 'enabled' | 'scale'>>,
  ) => {
    const existing = selection.find((a) => a.name === name);
    onChange(
      existing
        ? selection.map((a) => (a.name === name ? { ...a, ...patch } : a))
        : [...selection, { name, scale: 1, enabled: false, ...patch }],
    );
  };

  return (
    <div className="space-y-1.5">
      {catalogue.map(({ name, sizeMb }) => {
        const selected = selection.find((a) => a.name === name);
        const enabled = !!selected?.enabled;
        const scale = selected?.scale ?? 1;
        return (
          <div
            key={name}
            className={`rounded-lg border px-2 py-1.5 ${
              enabled ? 'border-sky-400/40 bg-sky-500/5' : 'border-zinc-300 dark:border-white/10'
            }`}
          >
            <div className="flex items-center gap-2">
              <Toggle
                size="sm"
                accent="sky"
                checked={enabled}
                onChange={(value) => setAdapter(name, { enabled: value })}
                aria-label={`Enable ${name}`}
              />
              <span
                className="flex-1 text-xs text-zinc-700 dark:text-zinc-300 font-mono truncate"
                data-tooltip={`${name} (${sizeMb} MB)`}
              >
                {name}
              </span>
              {enabled && (
                <span className="text-[10px] text-zinc-500 tabular-nums">
                  {formatPercent(scale)}
                </span>
              )}
            </div>
            {enabled && (
              <ParamLabel
                label={t('pp.adapterStrength', 'Adapter strength')}
                info={t(
                  'pp.adapterStrengthInfo',
                  '100% = trained strength; above 100% amplifies the adapter.',
                )}
                rootClassName="w-full mt-1"
              >
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={scale}
                  onChange={(e) => setAdapter(name, { scale: e.target.valueAsNumber })}
                  aria-label={t('pp.adapterStrength', 'Adapter strength')}
                  className="w-full accent-sky-500"
                />
              </ParamLabel>
            )}
          </div>
        );
      })}
    </div>
  );
}
