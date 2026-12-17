// AdaptersBadge.tsx — the one-line summary the closed Adapters section shows:
// the stack's first adapter plus a count, or the single adapter and its scale.
import React from 'react';
import { useGlobalParamsSlice } from '@/stores/globalParamsStore';
import { formatDecimal } from '@/utils/format/format';
import { baseName } from '@/utils/paths/baseName';
import { ADAPTER_BADGE_KEYS } from './adapterCatalog';

export const AdaptersBadge: React.FC = () => {
  const { adapter, adapterScale, adapterStack, advancedAdapters } =
    useGlobalParamsSlice(ADAPTER_BADGE_KEYS);
  const stack: { path: string; scale: number }[] = adapterStack || [];
  const useStack = advancedAdapters && stack.length > 0;
  const shortName = (p: string) => baseName(p);

  if (useStack) {
    const first = shortName(stack[0].path);
    return (
      <div className="flex items-center gap-1.5">
        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
        <span
          className="text-[10px] text-emerald-400 font-mono truncate max-w-[120px]"
          data-tooltip={stack.map((a) => a.path).join('\n')}
        >
          {first}
        </span>
        {stack.length > 1 && <span className="text-[10px] text-zinc-600">+{stack.length - 1}</span>}
      </div>
    );
  }

  const filename = adapter ? shortName(adapter) : '';
  return (
    <div className="flex items-center gap-1.5">
      {adapter ? (
        <>
          <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
          <span className="text-[10px] text-emerald-400 font-mono">{filename}</span>
          <span className="text-[10px] text-zinc-600">×{formatDecimal(adapterScale, 2)}</span>
        </>
      ) : (
        <span className="text-[10px] text-zinc-600">None</span>
      )}
    </div>
  );
};
