// model.ts — the YuE2 adapter panel's dial model, its default, and the exact
// selection keys the server reads.
//
// The key spelling has to match backends/yue2/index.ts character for
// character: a typo here is a dial that silently does nothing.
import { tailPath } from '@/utils/paths/tailPath';

export const inputClasses =
  'w-full px-3 py-2 rounded-xl bg-zinc-100 dark:bg-zinc-800 border border-zinc-300 dark:border-white/10 ' +
  'text-sm text-zinc-800 dark:text-zinc-200 outline-none focus:border-emerald-500/50 focus:ring-1 focus:ring-emerald-500/20 ' +
  'disabled:opacity-50';

/** The two halves, in the order the server stacks them. */
export type SlotKind = 'ar' | 'nar';
export const SLOTS: SlotKind[] = ['ar', 'nar'];

/** Mirrors the engine's Yue2LmAdapterScales: a master, two module-kind dials,
 *  and three depth-band dials, every one defaulting to 1.0 and multiplying
 *  independently. */
export interface Dials {
  scale: number;
  attn: number;
  mlp: number;
  early: number;
  mid: number;
  late: number;
  /** Planner strength (AR only): the master while the score is written.
   *  null = follow `scale`. */
  plan: number | null;
  /** Basin re-base beta, 0 to 1 (engine default 0.75): used only when the
   *  adapter was trained on another YuE2 variant than the loaded LM. */
  rebase: number;
}

export const UNITY: Dials = {
  scale: 1,
  attn: 1,
  mlp: 1,
  early: 1,
  mid: 1,
  late: 1,
  plan: null,
  rebase: 0.75,
};

/** Per-half default strength: the composer defaults lighter than the decoder. */
export const DEFAULT_STRENGTH: Record<SlotKind, number> = { ar: 0.6, nar: 1 };

/** Selection keys the server reads, per slot. Kept in one place because the
 *  spelling has to match backends/yue2/index.ts exactly — a typo here is a
 *  dial that silently does nothing. */
export function keysFor(kind: SlotKind) {
  const Slot = kind === 'ar' ? 'Ar' : 'Nar';
  return {
    path: `lmAdapter${Slot}`,
    scale: `lmAdapter${Slot}Scale`,
    attn: `lmAdapter${Slot}ScaleAttn`,
    mlp: `lmAdapter${Slot}ScaleMlp`,
    early: `lmAdapter${Slot}ScaleEarly`,
    mid: `lmAdapter${Slot}ScaleMid`,
    late: `lmAdapter${Slot}ScaleLate`,
    plan: `lmAdapter${Slot}ScalePlan`,
    rebase: `lmAdapter${Slot}Rebase`,
    inForce: `lmAdapter${Slot}InForce`,
  };
}

/** Last two path segments, extension dropped — enough to tell two runs apart
 *  without spilling an absolute path across the badge. */
export function shortName(p: string): string {
  return tailPath(p, 2).replace(/\.safetensors$/i, '');
}

export function sameDials(a: Dials, b: Dials): boolean {
  return (
    a.scale === b.scale &&
    a.attn === b.attn &&
    a.mlp === b.mlp &&
    a.early === b.early &&
    a.mid === b.mid &&
    a.late === b.late &&
    a.plan === b.plan &&
    a.rebase === b.rebase
  );
}
