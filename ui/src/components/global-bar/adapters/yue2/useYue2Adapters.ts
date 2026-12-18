// useYue2Adapters.ts — the catalogue rows the pickers render, plus what the
// engine says is actually merged right now.
//
// Both come from the one models catalogue, which the store refetches after every
// successful selection.
import { useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { backendModelsOptions } from '@/queries/global-models/options';
import { useBackendStore } from '@/stores/backendStore';
import { clamp01 } from '@/utils/format/clamp';
import { DEFAULT_STRENGTH, UNITY, keysFor, type Dials, type SlotKind } from './model';

export function useYue2Adapters() {
  const activeBackendId = useBackendStore((s) => s.activeBackendId);
  const {
    data: catalogue,
    isError,
    error,
    refetch,
  } = useQuery(backendModelsOptions(activeBackendId));

  const meta = catalogue?.lmAdapterMeta ?? {};
  const paths = useMemo(() => catalogue?.lmAdapters ?? [], [catalogue]);
  const defaults = (catalogue?.defaults ?? {}) as Record<string, unknown>;

  /** An entry whose `kind` the server did not record belongs to neither slot
   *  cleanly. Show it in BOTH rather than hiding it: the engine's format gate
   *  is the real authority, and a picker that silently drops a file someone
   *  trained is worse than one that lets them try it. */
  const pathsFor = (kind: SlotKind) =>
    paths.filter((p) => {
      const k = (meta[p] as { kind?: string } | undefined)?.kind;
      return k === undefined || k === kind;
    });

  const dialsFor = (kind: SlotKind): Dials => {
    const k = keysFor(kind);
    const num = (key: string, fallback = 1) => {
      const v = Number(defaults[key]);
      return Number.isFinite(v) && v >= 0 ? v : fallback;
    };
    return {
      scale: num(k.scale, DEFAULT_STRENGTH[kind]),
      attn: num(k.attn),
      mlp: num(k.mlp),
      early: num(k.early),
      mid: num(k.mid),
      late: num(k.late),
      plan: defaults[k.plan] === undefined ? null : num(k.plan),
      rebase:
        Number.isFinite(Number(defaults[k.rebase])) && defaults[k.rebase] !== undefined
          ? clamp01(Number(defaults[k.rebase]))
          : UNITY.rebase,
    };
  };

  return {
    activeBackendId,
    catalogue,
    isError,
    error,
    refetch,
    meta,
    pathsFor,
    dialsFor,
    selectedFor: (kind: SlotKind) => String(defaults[keysFor(kind).path] ?? ''),
    /** false until the next warm/synth after a pick — the merge happens at
     *  load, so "chosen" and "in force" genuinely differ for that window. */
    inForceFor: (kind: SlotKind) => defaults[keysFor(kind).inForce] === true,
    /** The picked LM's variant ('' = base); an adapter whose `home` differs is re-based. */
    loadedVariant: String(defaults.lmVariant ?? ''),
  };
}
