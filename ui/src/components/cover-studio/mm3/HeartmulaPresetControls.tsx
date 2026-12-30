import { useEffect, useState, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';
import { PresetCollection } from '@/services/presetCollection';
import { StyledSelect } from '@/components/shared/controls/StyledSelect';
import { Toggle } from '@/components/shared/controls/Toggle';
import { Fold } from '@/components/shared/controls/Fold';
import { usePersistedState } from '@/hooks/usePersistedState';
import type { HeartmulaCoverPresetBody } from '../../../../../server/src/contracts/preferences';
import { copyHeartmulaTags, hasHeartmulaTags, validHeartmulaTags, type HeartmulaCoverTags } from './heartmulaCoverState';

const collection = new PresetCollection<HeartmulaCoverPresetBody>({ family: 'heartmula-cover', migratedFlag: 'heartmula-cover:no-legacy', legacyItems: async () => [] });

export function HeartmulaPresetControls({ tags, onTags, queueBlockReason, onQueue }: {
  tags: HeartmulaCoverTags; onTags: (tags: HeartmulaCoverTags) => void;
  queueBlockReason: string; onQueue: (tags: readonly HeartmulaCoverTags[]) => void;
}) {
  const { t } = useTranslation();
  const { entries, loaded, loadError } = useSyncExternalStore(collection.subscribe, collection.getSnapshot);
  useEffect(() => { void collection.load(); }, []);
  const [name, setName] = useState('');
  const [open, setOpen] = useState(false);
  const [ids, setIds] = usePersistedState<string[]>('hs-heartmula-cover-stylePool', [], v => Array.isArray(v) ? v : []);
  const saved = entries.filter(entry => entry.status === 'saved');
  const pool = saved.filter(entry => ids.includes(entry.key));
  const canSave = hasHeartmulaTags(tags) && validHeartmulaTags(tags) && loaded && !loadError;
  const button = 'rounded border border-current px-2 py-1 text-xs disabled:opacity-50';
  return <div className="space-y-2">
    <div className="relative z-10 flex flex-wrap justify-end gap-1.5 [container-type:inline-size]">
      <StyledSelect accent="pink" size="sm" triggerLabel={t('contentSection.stylePresets', 'Presets')} value=""
        aria-label={t('contentSection.stylePresetAria', 'Style preset')}
        options={saved.map(entry => ({ value: entry.key, label: entry.body.label }))}
        onChange={key => { const entry = saved.find(item => item.key === key); if (entry) onTags(copyHeartmulaTags(entry.body)); }} />
      <button type="button" className={button} onClick={() => { setOpen(!open); if (!open && loaded) void collection.refresh().catch(() => {}); }}>
        {t('stylePresets.manage', 'Manage presets')}
      </button>
      {open && <div className="absolute right-0 top-full z-50 w-80 max-w-[min(90vw,100cqw)] max-h-96 overflow-auto rounded-lg border border-zinc-500 bg-white p-3 text-zinc-900 shadow-xl dark:bg-zinc-900 dark:text-zinc-100">
        <div className="flex gap-1">
          <input className="min-w-0 flex-1 rounded border border-zinc-500 bg-transparent px-2 py-1 text-sm" value={name} maxLength={200} onChange={e => setName(e.target.value)} placeholder={t('stylePresets.name', 'Preset name')} aria-label={t('stylePresets.name', 'Preset name')} />
          <button type="button" className={button} disabled={!canSave || !name.trim()} onClick={() => { void collection.create({ label: name.trim(), ...copyHeartmulaTags(tags) }); setName(''); }}>{t('stylePresets.save', 'Save current')}</button>
        </div>
        {entries.map(entry => <div key={entry.key} className="my-2 border-t border-zinc-500 pt-2 text-sm">
          <div className="break-words font-medium">{entry.body.label}</div>
          <div className="mt-1 flex flex-wrap gap-1">
            <button type="button" className={button} disabled={entry.status !== 'saved' || !canSave} onClick={() => collection.update(entry.key, { label: entry.body.label, ...copyHeartmulaTags(tags) })}>{t('stylePresets.overwrite', 'Overwrite with current')}</button>
            <button type="button" className={button} disabled={entry.status !== 'saved'} onClick={() => { if (window.confirm(t('stylePresets.confirmDelete', 'Delete this preset?'))) void collection.remove(entry.key); }}>{t('stylePresets.delete', 'Delete')}</button>
          </div>
          {entry.error && <div role="alert">{entry.error} <button type="button" className={button} onClick={() => void collection.reapply(entry.key)}>{t('stylePresets.reapply', 'Reapply')}</button> <button type="button" className={button} onClick={() => collection.discard(entry.key)}>{t('stylePresets.discard', 'Discard change')}</button></div>}
        </div>)}
      </div>}
    </div>
    {loadError && <p role="alert" className="text-xs text-red-500">{loadError} <button type="button" className={button} onClick={() => void collection.load()}>{t('stylePresets.retry', 'Retry')}</button></p>}
    <Fold title={t('stylePresets.pool', 'Preset pool ({{count}})', { count: pool.length })} storageKey="hs-heartmula-cover-fold-stylePool">
      <div className="space-y-2 rounded-lg border border-pink-500/20 p-2">
        <Toggle size="sm" label={t('library.selectAll', 'Select all')} aria-label={t('library.selectAll', 'Select all')}
          info={t('cover.heartmula.poolInfo', 'Random applies the four saved tag fields. Add to queue uses each selected preset with the same prepared source and leaves your fields unchanged.')}
          disabled={!loaded || !saved.length} checked={saved.length > 0 && pool.length === saved.length}
          onChange={checked => setIds(checked ? saved.map(entry => entry.key) : [])} />
        {saved.map(entry => <Toggle key={entry.key} size="sm" label={entry.body.label} aria-label={entry.body.label}
          info={[entry.body.topic, entry.body.genre, entry.body.instrument, entry.body.mood].filter(Boolean).join(', ')}
          checked={ids.includes(entry.key)} onChange={checked => setIds(prev => checked ? [...prev, entry.key] : prev.filter(id => id !== entry.key))} />)}
        <div className="flex flex-wrap gap-2">
          <button type="button" className={button} disabled={!pool.length} onClick={() => { const entry = pool[Math.floor(Math.random() * pool.length)]; if (entry) onTags(copyHeartmulaTags(entry.body)); }}>{t('stylePresets.random', 'Random from pool')}</button>
          <button type="button" className={button} disabled={!pool.length || !!queueBlockReason} onClick={() => onQueue(pool.map(entry => copyHeartmulaTags(entry.body)))}>{t('stylePresets.queue', 'Add to queue ({{count}})', { count: pool.length })}</button>
        </div>
        {queueBlockReason && <p className="text-xs text-amber-700 dark:text-amber-300">{queueBlockReason}</p>}
      </div>
    </Fold>
  </div>;
}
