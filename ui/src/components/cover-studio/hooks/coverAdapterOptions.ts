// coverAdapterOptions.ts — the AR/NAR adapter picker options for Cover Studio.

type AdapterModels = {
  lmAdapters?: string[];
  lmAdapterMeta?: Record<string, { kind?: string; label?: string } | undefined>;
} | null | undefined;

export function coverAdapterOptions(
  kind: 'ar' | 'nar',
  yue2Models: AdapterModels,
  yue2Ar: string,
  yue2Nar: string,
) {
  const selected = kind === 'ar' ? yue2Ar : yue2Nar;
  return [
    { value: '', label: `Base ${kind.toUpperCase()}` },
    ...(yue2Models?.lmAdapters || [])
      .filter((path) => yue2Models?.lmAdapterMeta?.[path]?.kind === kind)
      .map((path) => ({
        value: path,
        label: yue2Models?.lmAdapterMeta?.[path]?.label || path.split(/[\\/]/).pop() || path,
      })),
    ...(selected && !(yue2Models?.lmAdapters || []).includes(selected)
      ? [
          {
            value: selected,
            label: selected.split(/[\\/]/).pop() || 'Album adapter',
          },
        ]
      : []),
  ];
}
