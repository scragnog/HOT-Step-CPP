// Contracts and option specs for the parts catalogue.

import type { StateDef, ValueType } from './types.ts';

export type PartKind = 'control' | 'container' | 'readout' | 'bespoke';
export type Drive = 'keys' | 'click' | 'choose' | 'type' | 'file';

/** An option a node may pass to its part: its type, and what it does. */
export interface OptSpec {
  /** boolean, number, text, texts (a list of words), param (a parameter key), or a list of the words it may be. */
  type: 'boolean' | 'number' | 'text' | 'texts' | 'param' | readonly string[];
  doc: string;
}

export interface PartSpec {
  kind: PartKind;
  /** What its node's `param`/`params` may edit. */
  edits?: readonly (ValueType | 'pair')[];
  /** The kinds of state its node's `state` may name. */
  state?: readonly StateDef['kind'][];
  /** It shows values it does not edit, listed in its node's `reads`: any (true), or exactly these first, in order, for a
   *  part whose drawing or formula uses each (a parameter of that type, or 'state'). */
  reads?: true | readonly (ValueType | 'state')[];
  /** How the generated tests operate it. Every part that edits has one. */
  drive?: Drive;
  /** What it is for, in one or two sentences. */
  doc: string;
  /** The states it draws beyond the shared ones (changed, focus, hover, dim, hidden). */
  states?: readonly string[];
  opts?: { readonly [name: string]: OptSpec };
  css: readonly string[];
  /** For a bespoke part: exactly what it is responsible for, and what it leaves to the generic machinery. */
  responsible?: string;
  /** How a hand or a key works it, said at the end of its tip ("Drag up or down ..."). */
  howTo?: string;
  /** For a bespoke part: the named steps it takes, which its node's state or first parameter must declare. A file's
   *  `load` and `clear` are declared without saying. */
  steps?: readonly string[];
}
