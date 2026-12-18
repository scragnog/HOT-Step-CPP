// Yue2LmAdapterBadge.tsx — the closed-section summary: what is picked in each
// half, or the base model.
import React from 'react';
import { useBackendStore } from '@/stores/backendStore';
import { isPresent } from '@/utils/guards';
import { SLOTS, keysFor, shortName, type SlotKind } from './model';

export const Yue2LmAdapterBadge: React.FC = () => {
  const catalogue = useBackendStore((s) => s.models[s.activeBackendId] ?? null);
  const defaults = (catalogue?.defaults ?? {}) as Record<string, unknown>;

  const picked = SLOTS.map((kind) => {
    const p = String(defaults[keysFor(kind).path] ?? '');
    if (!p) return null;
    const m = catalogue?.lmAdapterMeta?.[p];
    return { kind, label: m?.trigger || m?.runName || shortName(p), path: p };
  }).filter(isPresent) as Array<{ kind: SlotKind; label: string; path: string }>;

  if (picked.length === 0) return <span className="text-[10px] text-zinc-600">None</span>;

  return (
    <div className="flex items-center gap-1.5 min-w-0">
      <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 flex-shrink-0" />
      <span
        className="text-[10px] text-emerald-400 font-mono truncate max-w-[150px]"
        data-tooltip={picked.map((p) => `${p.kind.toUpperCase()}: ${p.path}`).join('\n')}
      >
        {picked.map((p) => `${p.kind.toUpperCase()} ${p.label}`).join(' + ')}
      </span>
    </div>
  );
};
