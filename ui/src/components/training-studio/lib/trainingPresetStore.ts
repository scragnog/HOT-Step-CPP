// trainingPresetStore.ts — named training presets: localStorage helpers and the
// hook that owns the list (save with overwrite-confirm, update, delete, export,
// import). Split out of trainingUserPresets.tsx so that file exports components
// only (react-refresh/only-export-components).

import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { safeFileStem, saveJson } from '@/utils/storage/saveFile';
import { errorMessage } from '@/utils/format/errorMessage';
import { readJson, writeJson } from '@/utils/storage/storageJson';
import { parseJson } from '@/utils/json';
import { confirmAction } from '@/stores/confirmStore';
import { confirmDeleteEntity, confirmOverwritePreset } from '@/utils/confirmations';

const INVALID_JSON = Symbol('invalid-json');

export function readStored<T>(key: string, fallback: T): T {
  if (typeof window === 'undefined') return fallback;
  return readJson(key, fallback);
}

export function writeStored(key: string, value: unknown): void {
  if (typeof window === 'undefined') return;
  writeJson(key, value);
}

export interface NamedPreset<S> {
  version?: 2;
  name: string;
  settings: Partial<S>;
}

export interface NamedPresetsOptions<S> {
  /** localStorage key; one list per family. */
  storageKey: string;
  /** Exported file kind, so a file from another family is still accepted but labelled. */
  fileKind: string;
  /** The current form settings, per-run paths already left out. */
  snapshot: () => Partial<S>;
  /** Keys a shared file must not carry into this machine's run. */
  excluded: ReadonlySet<string>;
  /** Migrations on first read. */
  initial?: () => NamedPreset<S>[];
}

export function useNamedPresets<S>({
  storageKey,
  fileKind,
  snapshot,
  excluded,
  initial,
}: NamedPresetsOptions<S>) {
  const { t } = useTranslation();
  const [presets, setPresets] = useState<NamedPreset<S>[]>(() =>
    initial ? initial() : readStored<NamedPreset<S>[]>(storageKey, []),
  );
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  useEffect(() => {
    writeStored(storageKey, presets);
  }, [storageKey, presets]);

  const save = () => {
    const trimmed = name.trim();
    if (!trimmed) {
      setError(t('trainingStudio.yue2.method.presetNameRequired', 'Give the preset a name first.'));
      return;
    }
    // Saving under an existing name updates that preset, after asking (#203).
    const existing = presets.find((preset) => preset.name.toLowerCase() === trimmed.toLowerCase());
    const commit = () => {
      setError('');
      const saved: NamedPreset<S> = {
        version: 2,
        name: existing?.name ?? trimmed,
        settings: snapshot(),
      };
      setPresets((previous) =>
        existing
          ? previous.map((preset) => (preset === existing ? saved : preset))
          : [...previous, saved],
      );
      setName('');
    };
    if (!existing) {
      commit();
      return;
    }
    void confirmAction(
      confirmOverwritePreset({
        name: existing.name,
        title: t(
          'trainingStudio.yue2.method.presetOverwrite',
          'Replace the preset "{{name}}" with the current settings?',
          { name: existing.name },
        ),
      }),
    ).then((ok) => {
      if (ok) commit();
    });
  };
  const update = (preset: NamedPreset<S>) => {
    void confirmAction(
      confirmOverwritePreset({
        name: preset.name,
        title: t(
          'trainingStudio.yue2.method.presetOverwrite',
          'Replace the preset "{{name}}" with the current settings?',
          { name: preset.name },
        ),
      }),
    ).then((ok) => {
      if (!ok) return;
      const saved: NamedPreset<S> = { version: 2, name: preset.name, settings: snapshot() };
      setPresets((previous) => previous.map((p) => (p === preset ? saved : p)));
    });
  };
  const remove = (presetName: string) => {
    void confirmAction(
      confirmDeleteEntity({
        entity: 'preset',
        name: presetName,
        title: t(
          'trainingStudio.yue2.method.presetDeleteConfirm',
          'Delete the preset "{{name}}"?',
          { name: presetName },
        ),
      }),
    ).then((ok) => {
      if (ok) setPresets((previous) => previous.filter((preset) => preset.name !== presetName));
    });
  };
  const exportOne = (preset: NamedPreset<S>) => {
    saveJson({ kind: fileKind, ...preset }, `${safeFileStem(preset.name, 'preset')}.json`);
  };
  const importFile = async (file: File) => {
    try {
      const parsed = parseJson<unknown>(await file.text(), INVALID_JSON);
      if (parsed === INVALID_JSON) throw new Error('invalid JSON');
      const incoming = (Array.isArray(parsed) ? parsed : [parsed]).filter(
        (item): item is NamedPreset<S> =>
          !!item &&
          typeof item === 'object' &&
          typeof (item as NamedPreset<S>).name === 'string' &&
          !!(item as NamedPreset<S>).settings &&
          typeof (item as NamedPreset<S>).settings === 'object',
      );
      if (!incoming.length) throw new Error('no preset in that file');
      setPresets((previous) => {
        const next = [...previous];
        for (const item of incoming) {
          // A shared file must not carry someone else's paths into this machine's run.
          const settings = Object.fromEntries(
            Object.entries(item.settings).filter(([key]) => !excluded.has(key)),
          ) as Partial<S>;
          let presetName = item.name.trim() || 'Imported preset';
          for (let n = 2; next.some((p) => p.name.toLowerCase() === presetName.toLowerCase()); n++)
            presetName = `${item.name.trim()} (${n})`;
          next.push({ version: 2, name: presetName, settings });
        }
        return next;
      });
      setError('');
    } catch (err) {
      setError(
        t(
          'trainingStudio.yue2.method.presetImportFailed',
          'Could not import that file: {{error}}',
          { error: errorMessage(err) },
        ),
      );
    }
  };
  return {
    presets,
    setPresets,
    name,
    setName,
    error,
    setError,
    save,
    update,
    remove,
    exportOne,
    importFile,
  };
}

export type NamedPresets<S> = ReturnType<typeof useNamedPresets<S>>;
