// modelFamilies.ts — which backend family a catalogue entry belongs to.
//
// The catalogue groups registry files and starter packs by family (ACE-Step
// 1.5 / MiniMax-Music3 / YuE2 / Stable Audio 3 / HeartMuLa / Shared). Split out
// of ModelCatalogueTab.tsx so that file exports components only
// (react-refresh/only-export-components), and so ModelManagerModal can filter
// its starter packs by the same rule the catalogue uses.

import type { RegistryFile } from '@/types';

export type FamilyTab = 'as1.5' | 'mm3' | 'yue2' | 'sa3' | 'heartmula' | 'flash' | 'shared';

export const FAMILY_TABS: { id: FamilyTab; label: string }[] = [
  { id: 'as1.5', label: 'ACE-Step 1.5' },
  { id: 'mm3', label: 'MiniMax-Music3' },
  { id: 'yue2', label: 'YuE2' },
  { id: 'sa3', label: 'Stable Audio 3' },
  { id: 'heartmula', label: 'HeartMuLa' },
  { id: 'flash', label: 'ACE Music Flash' },
  { id: 'shared', label: 'Shared' },
];

/** The catalogue's role sub-tabs: the component a registry file provides. */
export type RoleTab =
  | 'dit'
  | 'lm'
  | 'embedding'
  | 'vae'
  | 'pp-vae'
  | 'stablestep'
  | 'supersep'
  | 'whisper'
  | 'mm3'
  | 'moss'
  | 'yue2'
  | 'heartmula'
  | 'muscriptor'
  | 'flash';

/** Role → family fallback, for entries with no `family` field of their own
 *  (a hand-edited catalogue, or one written before this field existed). Every
 *  entry in the shipped registry carries `family` directly — this only
 *  matters as a safety net. */
const ROLE_FAMILY_FALLBACK: Record<RoleTab, FamilyTab> = {
  dit: 'as1.5',
  lm: 'as1.5',
  embedding: 'as1.5',
  vae: 'as1.5',
  'pp-vae': 'as1.5',
  stablestep: 'sa3',
  supersep: 'shared',
  whisper: 'shared',
  moss: 'shared',
  mm3: 'mm3',
  yue2: 'yue2',
  heartmula: 'heartmula',
  muscriptor: 'shared',
  flash: 'flash',
};

/** Family for one registry file, honoring an explicit `family` first. The
 *  'runtime' role has no tab of its own and splits across two families: the
 *  TensorRT DLLs are MM3-only, and cuDNN runtime DLLs are shared. */
function familyForFile(f: RegistryFile): FamilyTab {
  if (f.family) return f.family;
  if (f.role === 'runtime') return f.id.startsWith('trt-rt-') ? 'mm3' : 'shared';
  return ROLE_FAMILY_FALLBACK[f.role as RoleTab] ?? 'shared';
}

/** Family for a starter pack: its own `family` field, or (fallback) the
 *  family of its most common constituent file. */
export function familyForPack(
  pack: { family?: FamilyTab; fileIds?: string[] },
  files: RegistryFile[],
): FamilyTab {
  if (pack.family) return pack.family;
  const counts: Partial<Record<FamilyTab, number>> = {};
  for (const id of pack.fileIds ?? []) {
    const f = files.find((x) => x.id === id);
    if (!f) continue;
    const fam = familyForFile(f);
    counts[fam] = (counts[fam] ?? 0) + 1;
  }
  let best: FamilyTab = 'shared';
  let bestCount = -1;
  for (const [fam, count] of Object.entries(counts) as [FamilyTab, number][]) {
    if (count > bestCount) {
      best = fam;
      bestCount = count;
    }
  }
  return best;
}
