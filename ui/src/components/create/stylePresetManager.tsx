import { useState } from 'react';
import { useTranslation } from 'react-i18next';
import { stylePresetCollection as collection, useStylePresets } from './stylePresetStore';

export function StylePresetManager({ caption }: { caption: string }) {
  const { t } = useTranslation();
  const { entries, loadError, loaded } = useStylePresets();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState('');
  const [renaming, setRenaming] = useState<string | null>(null);
  const [rename, setRename] = useState('');
  const button = 'rounded border border-current px-2 py-1 text-xs';
  return (
    <span className="relative inline-block">
      <button
        type="button"
        className={button}
        onClick={() => {
          setOpen(!open);
          if (!open && loaded) void collection.refresh().catch(() => {});
        }}
      >
        {t('stylePresets.manage', 'Manage presets')}
      </button>
      {open && (
        <div className="absolute right-0 z-50 mt-1 w-80 max-w-[90vw] max-h-96 overflow-auto rounded-lg border border-zinc-500 bg-white p-3 text-zinc-900 shadow-xl dark:bg-zinc-900 dark:text-zinc-100">
          <div className="flex gap-1">
            <input
              className="min-w-0 flex-1 rounded border border-zinc-500 bg-transparent px-2 py-1 text-sm"
              value={name}
              maxLength={200}
              onChange={(e) => setName(e.target.value)}
              placeholder={t('stylePresets.name', 'Preset name')}
              aria-label={t('stylePresets.name', 'Preset name')}
            />
            <button
              type="button"
              className={button}
              disabled={!name.trim() || !caption.trim() || !loaded || !!loadError}
              onClick={() => {
                void collection.create({ label: name.trim(), value: caption });
                setName('');
              }}
            >
              {t('stylePresets.save', 'Save current')}
            </button>
          </div>
          {loadError && (
            <p role="alert">
              {loadError}{' '}
              <button type="button" className={button} onClick={() => void collection.load()}>
                {t('stylePresets.retry', 'Retry')}
              </button>
            </p>
          )}
          <p className="mt-2 text-xs font-bold">{t('stylePresets.mine', 'My presets')}</p>
          {entries.map((entry) => (
            <div key={entry.key} className="my-2 border-t border-zinc-500 pt-2 text-sm">
              {renaming === entry.key ? (
                <div className="flex gap-1">
                  <input
                    className="min-w-0 flex-1 rounded border border-zinc-500 bg-transparent px-2"
                    value={rename}
                    maxLength={200}
                    onChange={(e) => setRename(e.target.value)}
                    aria-label={t('stylePresets.name', 'Preset name')}
                  />
                  <button
                    type="button"
                    className={button}
                    disabled={!rename.trim()}
                    onClick={() => {
                      collection.update(entry.key, { ...entry.body, label: rename.trim() });
                      setRenaming(null);
                    }}
                  >
                    {t('stylePresets.saveName', 'Save name')}
                  </button>
                  <button type="button" className={button} onClick={() => setRenaming(null)}>
                    {t('stylePresets.cancel', 'Cancel')}
                  </button>
                </div>
              ) : (
                <div className="break-words font-medium">{entry.body.label}</div>
              )}
              <div className="mt-1 flex flex-wrap gap-1">
                <button
                  type="button"
                  className={button}
                  disabled={entry.status !== 'saved' || !caption.trim()}
                  onClick={() => collection.update(entry.key, { ...entry.body, value: caption })}
                >
                  {t('stylePresets.overwrite', 'Overwrite with current')}
                </button>
                <button
                  type="button"
                  className={button}
                  disabled={entry.status !== 'saved'}
                  onClick={() => {
                    setRenaming(entry.key);
                    setRename(entry.body.label);
                  }}
                >
                  {t('stylePresets.rename', 'Rename')}
                </button>
                <button
                  type="button"
                  className={button}
                  disabled={entry.status !== 'saved'}
                  onClick={() => {
                    if (window.confirm(t('stylePresets.confirmDelete', 'Delete this preset?')))
                      void collection.remove(entry.key);
                  }}
                >
                  {t('stylePresets.delete', 'Delete')}
                </button>
              </div>
              {entry.error && (
                <div role="alert" className="mt-1">
                  {entry.error}{' '}
                  <button
                    type="button"
                    className={button}
                    onClick={() => void collection.reapply(entry.key)}
                  >
                    {t('stylePresets.reapply', 'Reapply')}
                  </button>{' '}
                  <button
                    type="button"
                    className={button}
                    onClick={() => collection.discard(entry.key)}
                  >
                    {t('stylePresets.discard', 'Discard change')}
                  </button>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </span>
  );
}
