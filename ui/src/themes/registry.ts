// registry.ts — discovers theme skins (docs/dev/skins.md). A theme is a folder
// `ui/src/themes/<id>/` with `theme.css` and `manifest.json`; the globs find it,
// so adding one never edits a central list. The CSS is scoped to
// html[data-skin="<id>"], so loading every theme is inert until one is selected.
// data-skin is set early by public/theme-boot.js; main.tsx drops it when it does not target the running shell.

import { useCallback, useEffect, useState } from 'react';
import { readStringOrNull, removeKey, writeString } from '@/utils/storage/storageJson';

export interface ThemeManifest {
  id: string;
  name: string;
  author: string;
  version: string;
  api: 0;
  kind: 'theme';
  /** Which UIs the theme applies to. Studio themes set kit tokens only. */
  targets: Array<'studio' | 'classic'>;
  /** 2 to 4 hex colours shown as the picker swatch. */
  preview: string[];
}

import.meta.glob('./*/theme.css', { eager: true });
const manifests = import.meta.glob<ThemeManifest>('./*/manifest.json', { eager: true, import: 'default' });

const THEMES: ThemeManifest[] = Object.values(manifests).sort((a, b) => a.name.localeCompare(b.name));
export const SKIN_KEY = 'hs-skin';

/** Themes that apply to a shell (the picker lists these). */
export const themesFor = (shell: 'studio' | 'classic'): ThemeManifest[] => THEMES.filter(t => t.targets.includes(shell));

/** Remove html[data-skin] when the saved skin does not target this shell (or is unknown). */
export function dropForeignSkin(shell: 'studio' | 'classic'): void {
  const html = document.documentElement, id = html.getAttribute('data-skin');
  if (id && !themesFor(shell).some(t => t.id === id)) html.removeAttribute('data-skin');
}

/** The saved id if it is a studio theme, else null: the picker only ever offers studio themes. */
function stored(): string | null {
  const id = readStringOrNull(SKIN_KEY);
  return id && themesFor('studio').some(t => t.id === id) ? id : null;
}

function setAttr(id: string | null): void {
  const html = document.documentElement;
  if (id) html.setAttribute('data-skin', id); else html.removeAttribute('data-skin');
}

/** The studio skin shown by the studio shell and the /kit page (null = the default kit) and a setter.
 *  The page previews the skin only while mounted and restores whatever the shell had on exit, so /kit
 *  inside classic never leaks a studio skin. The caller decides persistence: the studio shell passes
 *  true and saves picks to hs-skin; the kit page passes false (a session preview), so it never
 *  overwrites the saved skin, whichever shell another tab has switched to. */
export function useSkin(persist: boolean): { skin: string | null; setSkin: (id: string | null) => void } {
  const [skin, setSkinState] = useState<string | null>(stored);
  // Apply the opening skin once on mount; later picks go through setSkin, which
  // writes the attribute itself and must not re-run the restore cleanup.
  const [initialSkin] = useState<string | null>(skin);
  useEffect(() => {
    const prev = document.documentElement.getAttribute('data-skin');
    setAttr(initialSkin);
    return () => setAttr(prev);
  }, [initialSkin]);
  const setSkin = useCallback((id: string | null) => {
    setAttr(id);
    if (persist) {
      if (id) writeString(SKIN_KEY, id); else removeKey(SKIN_KEY);
    }
    setSkinState(id);
  }, [persist]);
  return { skin, setSkin };
}
