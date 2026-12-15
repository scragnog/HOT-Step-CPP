import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';
import { backendModelsOptions } from '@/queries/global-models/options';
import { useBackendStore } from '@/stores/backendStore';
import { useGlobalParamsStore } from '@/stores/globalParamsStore';
import { ParamLabel } from '@/components/shared/controls/ParamLabel';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Slider } from '@/components/shared/controls/Slider';

const name = (value: string) => value.split(/[\\/]/).slice(-2).join('/');

export function FlashLmAdapterDropdown() {
  const { t } = useTranslation();
  const backend = useBackendStore(s => s.activeBackendId);
  const { data, error, isPending } = useQuery(backendModelsOptions(backend));
  const params = useGlobalParamsStore(s => s.backendParams);
  const set = useGlobalParamsStore(s => s.setBackendParam);
  const selected = String(params?.flashLmAdapter ?? '');
  const scale = Number(params?.flashLmAdapterScale ?? 1);
  const adapters = data?.lmAdapters ?? [];
  const ditAdapters = data?.adapters ?? [];
  const dit = String(params?.flashDitAdapter ?? '');
  const ditScale = Number(params?.flashDitAdapterScale ?? 1);
  const missingDit = !!dit && !isPending && !error && !ditAdapters.includes(dit);
  const missing = !!selected && !isPending && !error && !adapters.includes(selected);
  return <div className="space-y-3">
    <ParamLabel label={t('globalBar.flashAdapter', 'Flash LM adapter')}
      info={t('globalBar.flashAdapterInfo', 'Choose a Flash LM adapter for this generation. None uses the base model.')}/>
    <StyledSelect accent="emerald" className="w-full" value={selected} disabled={isPending || !!error}
      options={[{ value: '', label: t('globalBar.flashAdapterNone', 'None, base model') },
        ...(missing ? [{ value: selected, label: `${name(selected)} (file not found)` }] : []),
        ...adapters.map(value => ({ value, label: name(value) }))]}
      onChange={value => set('flashLmAdapter', value)} />
    {error && <p className="text-xs text-amber-500">{error.message}</p>}
    {missing && <p className="text-xs text-amber-500">{t('globalBar.flashAdapterMissing', 'This adapter is no longer installed. Pick another or None.')}</p>}
    {!isPending && !error && !adapters.length && <p className="text-xs text-zinc-500">{t('globalBar.flashAdapterEmpty', 'Place Flash LM adapter files in the flash-lm-adapters folder inside your adapters folder.')}</p>}
    {selected && <Slider label={t('globalBar.flashAdapterStrength', 'Strength')}
      info={t('globalBar.flashAdapterStrengthInfo', 'Scales the adapter contribution. Zero leaves the base model unchanged.')}
      value={Number.isFinite(scale) ? scale : 1} onChange={v => set('flashLmAdapterScale', v)}
      min={0} max={2} step={0.05} showInput defaultValue={1} />}
    <ParamLabel label={t('globalBar.flashDitAdapter', 'Flash DiT adapter')}
      info={t('globalBar.flashDitAdapterInfo', 'Choose a Flash DiT adapter alongside the LM adapter.')} />
    <StyledSelect accent="emerald" className="w-full" value={dit} disabled={isPending || !!error}
      options={[{ value: '', label: t('globalBar.flashAdapterNone', 'None, base model') },
        ...(missingDit ? [{ value: dit, label: `${name(dit)} (file not found)` }] : []),
        ...ditAdapters.map(value => ({ value, label: name(value) }))]}
      onChange={value => set('flashDitAdapter', value)} />
    {missingDit && <p className="text-xs text-amber-500">{t('globalBar.flashAdapterMissing', 'This adapter is no longer installed. Pick another or None.')}</p>}
    {dit && <Slider label={t('globalBar.flashDitStrength', 'DiT strength')}
      info={t('globalBar.flashAdapterStrengthInfo', 'Scales the adapter contribution. Zero leaves the base model unchanged.')}
      value={Number.isFinite(ditScale) ? ditScale : 1} onChange={v => set('flashDitAdapterScale', v)}
      min={0} max={2} step={0.05} showInput defaultValue={1} />}
  </div>;
}

export function FlashLmAdapterBadge() {
  const selected = useGlobalParamsStore(s => String(s.backendParams?.flashLmAdapter ?? ''));
  return <span className="text-[10px] text-zinc-500 font-mono truncate">{selected ? name(selected) : 'None'}</span>;
}
