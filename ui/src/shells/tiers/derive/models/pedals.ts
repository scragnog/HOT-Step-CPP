// The board and its pedals and side units: whether the chain runs, where each pedal or unit stands,
// and the laid-out cells each one draws. Pure data, worked out from the definitions and the desk.

import type { Definition, ModuleDef, Node, PedalDef, Tier, UnitDef } from '../../definitions/types.ts';
import { PARTS } from '../../definitions/parts.ts';
import { type Desk, type Index, valueOf } from '../core.ts';
import { type Msg, type Slot, list, msg } from '../messages.ts';
import { paramWords } from '../strings.ts';
import { defName } from '../steps.ts';
import { boardNodes, type Cell, idleOf } from '../view.ts';
import { boardCount, usedHere } from '../desk.ts';
import type { CellWords } from '../models.ts';

/** The module that holds the board, and its chain switch: its one switch, the module's `on` (post.ts `pp.on`). */
export const boardOf = (ix: Index): ModuleDef => ix.defs.find((d): d is ModuleDef => d.kind === 'module' && !!d.board)!;
export const chainOf = (ix: Index): string | null => boardOf(ix).params.find(p => p.type === 'boolean')?.key ?? null;
const chainOn = (ix: Index, desk: Desk) => { const c = chainOf(ix); return c === null || valueOf(ix, c, desk) === true; };

/** Where a pedal or unit stands: on, bypassed (its switch off), held (on, but the chain is bypassed), idle (on with
 *  nothing to run), always (no switch: it always runs). */
export type PedalState = 'on' | 'bypassed' | 'held' | 'idle' | 'always';
export function pedalState(ix: Index, d: PedalDef | UnitDef, desk: Desk): PedalState {
  if (!d.on) return 'always';
  if (valueOf(ix, d.on, desk) !== true) return 'bypassed';
  if (d.kind === 'pedal' && !chainOn(ix, desk)) return 'held';
  if (d.kind === 'unit' && d.gated && !chainOn(ix, desk)) return 'held';
  return idleOf(ix, d, desk) ? 'idle' : 'on';
}

export interface BoardModel { chainOn: boolean; count: Slot; pedals: string[]; units: string[] }
/** The board: whether the chain runs, its count, and the pedals and units the engine uses, in chain order. */
export function boardModel(ix: Index, desk: Desk, board: readonly string[]): BoardModel {
  const used = (k: 'pedal' | 'unit') => board.filter(id => { const x = ix.defs.find(d => d.id === id); return x?.kind === k && usedHere(x, desk.engine); });
  return { chainOn: chainOn(ix, desk), count: boardCount(ix, desk, chainOf(ix)), pedals: used('pedal'), units: used('unit') };
}

/** A laid-out cell of a pedal or unit, with the core's words for it. */
export interface CellModel { part: string; param?: string; node?: Node; plate?: Slot | null; beside?: string; shown: boolean; words: CellWords; label?: Slot; text: boolean }
const cellOf = (ix: Index, d: Definition, c: Cell, desk: Desk): CellModel => {
  const base = { part: c.part, shown: c.shown, ...(c.param ? { param: c.param } : {}), ...(c.node ? { node: c.node } : {}), ...(c.plate !== undefined ? { plate: c.plate } : {}), ...(c.beside ? { beside: c.beside } : {}), text: !!c.param && ix.params.get(c.param)?.p.type === 'text' };
  if (!c.param || c.part === 'plate') return { ...base, words: {} };
  const w = paramWords(ix, c.param, desk), f = w.face;
  /* a pedal knob prints its short name below Lab and its full name at Lab, says its full name, and its tip names it
     before how to work it; a unit that is not a percent prints on its own line under the number */
  if (c.part === 'knob') {
    const how = { id: 'part.knob.howTo', en: PARTS.knob.howTo };
    return { ...base, words: { small: true, bare: !!f.unit && f.unit !== '%', label: f.short && w.short ? w.short : w.label, aria: w.label, title: msg('pedal.tip', { a: w.label, b: how }) } };
  }
  if (c.part === 'ledButton') return { ...base, words: { small: true } };
  return { ...base, words: {}, label: w.label };
  void d;
};

export interface PedalModel {
  id: string; kind: 'pedal' | 'unit'; state: PedalState; cls: string; hue: number | null;
  name: Slot; full: Slot; tip: Slot | null; idle: Slot | null;
  /** The foot switch (or a unit's power): its key and whether it is on, with its words; null: always on. */
  foot: { key: string; on: boolean; label: Slot; title: Slot | null } | null;
  units: 1 | 2; cols: number; tier: Tier;
  knobs: CellModel[]; plates: CellModel[]; sels: CellModel[]; nodes: CellModel[]; switches: CellModel[]; mid: CellModel[];
  gated: boolean; waits: boolean; wide: boolean;
}
/** A pedal or a side unit on the board (27-pedals.js pedalHTML, 28-side-units.js): its state and classes, its name at
 *  the tier, its tip, its foot switch, and its body laid out at the tier: knobs (and the plates of hidden ones),
 *  selectors, its own nodes, switches, and at Studio its main knob or its Studio nodes. */
export function pedalModel(ix: Index, d: PedalDef | UnitDef, desk: Desk): PedalModel {
  const state = pedalState(ix, d, desk), lab = desk.tier === 'lab', full = defName(d, desk);
  const cells = boardNodes(ix, d, desk).cells.map(c => cellOf(ix, d, c, desk));
  const idle = d.kind === 'pedal' ? idleOf(ix, d, desk) : null;
  const name = d.kind === 'pedal' && d.short && !lab ? { id: `create.${d.id}.short`, en: d.short } as Msg : full;
  const knobs = d.kind === 'unit' && !lab ? [] : cells.filter(c => c.part === 'knob' && !c.beside && c.shown), plates = cells.filter(c => c.part === 'plate');
  const sels = cells.filter(c => (c.part === 'pick' || c.part === 'textField' || c.part === 'chips') && !c.beside);
  const nodes = cells.filter(c => c.part === 'node');
  const switches = d.kind === 'unit'
    ? (lab ? cells.filter(c => c.part !== 'node' && c.part !== 'knob' && c.part !== 'plate' && c.param !== d.on).sort((a, b) => d.params.findIndex(p => p.key === a.param) - d.params.findIndex(p => p.key === b.param)) : [])
    : cells.filter(c => (c.part === 'ledButton' && c.param !== d.on) || !!c.beside);
  const n = knobs.length + plates.length;
  const main = desk.tier === 'studio' ? cells.find(c => c.part === 'knob') : undefined;
  const on = !!d.on && valueOf(ix, d.on, desk) === true;
  const tip = [d.kind === 'pedal' && d.short && !lab ? full : null, idle ? idle.says : null].filter((x): x is Msg => !!x);
  /* a pedal runs when it is on (or has no switch) and the chain runs; held: on, while the chain is bypassed */
  const runs = (!d.on || on) && chainOn(ix, desk);
  const cls = d.kind === 'pedal'
    ? `pedal u${lab && knobs.length >= 3 ? 2 : 1} ${runs ? '' : 'off'} ${state === 'held' ? 'held' : ''} ${idle ? 'idle' : ''} ${state === 'bypassed' ? 'byp' : ''} ${d.on ? '' : 'neutral'}`
    : `pedal xunit ${d.wide ? 'u-wide' : ''} ${state === 'on' ? '' : 'off'}`;
  return {
    id: d.id, kind: d.kind, state, cls, hue: d.kind === 'pedal' ? d.hue : null, name, full, idle: idle ? idle.says : null,
    tip: tip.length ? list(tip, 'sentences') : null,
    foot: d.on ? { key: d.on, on, label: msg(on ? 'pedal.off' : 'pedal.on', { name: full }), title: d.kind === 'unit' ? msg(on ? 'unit.off' : 'unit.on') : null } : null,
    units: lab && knobs.length >= 3 ? 2 : 1, cols: n <= 5 ? n : Math.ceil(n / 2), tier: desk.tier,
    knobs, plates, sels, nodes, switches, mid: main ? (main.shown ? [main] : nodes) : desk.tier === 'studio' ? nodes : [],
    gated: d.kind === 'unit' && !!d.gated, waits: d.kind === 'unit' && !!d.gated && !chainOn(ix, desk), wide: d.kind === 'unit' && !!d.wide,
  };
}
