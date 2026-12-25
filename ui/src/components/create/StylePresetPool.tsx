import { useTranslation } from 'react-i18next';
import { ListPlus, Shuffle } from 'lucide-react';
import { Fold } from '@/components/shared/controls/Fold';
import { Toggle } from '@/components/shared/controls/Toggle';
import { usePersistedState } from '@/hooks/usePersistedState';
import { STYLE_PRESETS, type StylePreset } from './stylePresetData';
import { useStylePresets } from './stylePresetManager';
import { randomStyle, selectedStyles } from './stylePool';

export interface StylePresetPoolProps {
  onCaptionChange: (value: string) => void;
  onQueue: (pool: readonly StylePreset[]) => void;
  queueBlockReason: (pool: readonly StylePreset[]) => string;
}

export function StylePresetPool({ onCaptionChange, onQueue, queueBlockReason }: StylePresetPoolProps) {
  const { t } = useTranslation();
  const { entries, loaded, loadError } = useStylePresets();
  const [ids, setIds] = usePersistedState<string[]>('hs-create-stylePool', [], v => Array.isArray(v) ? v : []);
  const mine = entries.filter(p => p.status === 'saved').map(p => ({
    id: `user:${p.key}`, label: p.body.label, value: p.body.value,
  }));
  const presets = [...mine, ...STYLE_PRESETS];
  const pool = selectedStyles(presets, ids);
  const blocked = queueBlockReason(pool);
  const button = 'inline-flex items-center gap-1.5 rounded-md border border-zinc-400/30 px-2 py-1 text-xs hover:bg-zinc-400/10 disabled:opacity-50 disabled:cursor-not-allowed';
  const row = (preset: StylePreset) => (
    <Toggle key={preset.id} size="sm" label={preset.label} aria-label={preset.label} info={preset.value}
      checked={ids.includes(preset.id)}
      onChange={checked => setIds(prev => checked ? [...prev, preset.id] : prev.filter(id => id !== preset.id))}
    />
  );

  return (
    <Fold title={t('stylePresets.pool', 'Preset pool ({{count}})', { count: pool.length })} storageKey="hs-create-fold-stylePool">
      <div className="space-y-2 rounded-lg border border-pink-500/20 p-2">
        <Toggle size="sm" label={t('library.selectAll', 'Select all')} aria-label={t('library.selectAll', 'Select all')}
          info={t('stylePresets.poolInfo', 'Random replaces Style Description. Add to queue uses each selected preset on its own and leaves your text in the box.')}
          disabled={!loaded} checked={pool.length === presets.length}
          onChange={checked => setIds(checked ? presets.map(p => p.id) : [])}
        />
        <div className="max-h-48 space-y-2 overflow-y-auto border-t border-pink-500/20 pt-2">
          {loadError && <p role="alert" className="text-xs text-red-500">{loadError}</p>}
          {mine.length > 0 && <>
            <p className="text-xs font-semibold">{t('stylePresets.mine', 'My presets')}</p>
            {mine.map(row)}
          </>}
          <p className="text-xs font-semibold">{t('stylePresets.builtins', 'Built-in presets')}</p>
          {STYLE_PRESETS.map(row)}
        </div>
        <div className="flex flex-wrap gap-2">
          <button type="button" className={button} disabled={!loaded || !pool.length} onClick={() => {
            const pick = randomStyle(pool);
            if (pick) onCaptionChange(pick.value);
          }}>
            <Shuffle size={14} />{t('stylePresets.random', 'Random from pool')}
          </button>
          <button type="button" className={`${button} bg-pink-500/10`} disabled={!loaded || !pool.length || !!blocked}
            onClick={() => onQueue(pool)}>
            <ListPlus size={14} />{t('stylePresets.queue', 'Add to queue ({{count}})', { count: pool.length })}
          </button>
        </div>
        {blocked && <p className="text-xs text-amber-700 dark:text-amber-300">{blocked}</p>}
      </div>
    </Fold>
  );
}
