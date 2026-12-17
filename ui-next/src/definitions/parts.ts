// The parts inventory: every part a definition may name in a face, what each one edits, reads and takes, and the
// other lists a definition draws from (units, text checks, option sources, desk facts, named actions).
//
// A part is one of four kinds:
//   control    edits a parameter (or two): its value contract, changed marker, tip and undo come from the parameter
//   container  holds other nodes and gives them the design language's housing (a rack, a well, an LCD, a terminal)
//   readout    shows something, edits nothing
//   bespoke    a part written for one module because what it draws or does cannot be said as data. It edits only
//              what its node binds (param, params, state), reads only what its node lists in `reads`, and names no
//              undo step of its own: its PartView (src/app/kit/types.ts) is all it is given, built on PartProps below.
//
// `edits` lists the value types a node's `param`/`params` may have ('pair' is two numbers in `params`), `state` the
// kinds of state its node's `state` may name, `reads` whether it takes a `reads` list, `drive` how the generated
// tests operate it (docs/05, "Automated tests"). `opts` lists the options a node may pass, each with its type and
// what it does: the type check refuses an option a part does not list or of the wrong type. `css` names the
// concept's stylesheets (C:\Users\sneth\misc\HOT-Step-UI\src\css) that hold its look; the first is its own file.
// Every part also takes 35-changed.css, 35-states.css and 35-labels.css where it has a label.
//
// To add a part: add an entry here, write its React component under the name (it receives a PartView: its model and
// setters, src/app/kit/types.ts), and give it
// its stylesheet. Every definition can then name it. docs/06-how-to.md has the steps.

import type { StateDef, ValueType, Tier, EngineId, Json, Value, Node, ParamFace } from './types.ts';
import type { Slot } from '../derive/messages.ts';
import type { PartName } from './partsCatalog.ts';

export * from './partsCatalog.ts';

/* ---------------------------------------------------------------- what a part is given
   A part's component receives a PartView (its model and these setters, src/app/kit/types.ts); a bespoke part's hands
   in the core (partAct) receive PartProps (src/derive/parts.ts bindPart builds them). The only way either
   changes the desk is a setter here, and there is one for exactly what its node binds: `param` and `params`, the
   state in its node's `state`, and the parameters a named step it takes lists in `changes`. It never names an undo
   step: a setter's change is named by the core from the definition (src/derive/steps.ts), or the part asks for one of
   its definition's named steps by its name. Several setters inside one `batch` are one step (an XY pad's drag). */

/** A parameter as the part sees it on the engine in use: its resolved face, its value, and how to change it. */
export interface BoundParam {
  key: string;
  face: ParamFace;
  value: Value;
  /** The value written as everywhere else, as a message (src/derive/messages.ts say). */
  text: Slot;
  changed: boolean;
  /** On auto, for a parameter with auto. */
  auto: boolean;
  /** Its `when` holds. */
  applies: boolean;
  /** Sets it (cleaned, on the engine's step grid, a pair's end kept from the other), one undo step. With `step`, the
   *  step is the parameter's named step of that name, its slots filled from `slots`, and `also` may set the parameters
   *  that step lists in `changes`. */
  set(value: Value, step?: string, slots?: { [slot: string]: string | number }, also?: { [param: string]: Value }): void;
  setAuto(on: boolean): void;
  reset(): void;
  /** The value contract's keys (arrows, Shift, Page Up and Down, Home, End) on a number: true when the key was one of
   *  them and the value moved by it (src/derive/models.ts keyStep, the contract's one statement). */
  press(key: string, shift: boolean): boolean;
  /** A number typed in: read as the page writes numbers (parseTyped); outside its range it is put at the end and the
   *  page says so, and what is no number is said and changes nothing. */
  typed(text: string): void;
  /** A hand's place along a number's range, 0 to 1. */
  toFraction(f: number): void;
  /** A hand dragging a scrub token sideways: `px` pixels on from the value it started at (src/derive/controls.ts
   *  scrubValue: a wide range moves with the value). */
  scrub(from: number, px: number, shift: boolean): void;
  /** A hand on a ruler: its place `f` along a scale spanning `span` from 0, on a track `px` pixels wide; a length is
   *  snapped to round values (src/derive/controls.ts rulerSnap). */
  along(f: number, span: number, px: number): void;
}

/** A state the node binds. `apply` takes the name of one of its StateDef's steps; the step's words come from the
 *  definition. `also` may set the node's own parameters and those the step lists in `changes` (Roll once sets the
 *  seed and its lock; loading a second adapter stacks them). A state another definition lends (a drop zone's
 *  `from`) can be read and not applied. */
export interface BoundState {
  key: string;
  kind: StateDef['kind'];
  value: Json;
  apply(step: string, next: Json, also?: { [param: string]: Value }, slots?: { [slot: string]: string | number }): void;
}

/** What a node reads: a parameter (its value, text, auto switch, whether it applies and whether its definition is on
 *  the desk: the lyric sheet's time estimate at the tempo in force), a state's value, or a desk fact. */
export interface ReadValue {
  key: string;
  value: Value | Json;
  text: Slot;
  auto: boolean;
  applies: boolean;
  onDesk: boolean;
}

/** What a part's component receives. */
export interface PartProps {
  node: Node;
  engine: EngineId;
  tier: Tier;
  /** The parameters its node edits (`param`, `params`), and nothing else. */
  params: Readonly<Record<string, BoundParam>>;
  /** The state its node names. */
  state: Readonly<Record<string, BoundState>>;
  /** What its node reads, with no setter. */
  reads: Readonly<Record<string, ReadValue>>;
  /** Runs `fn`, whose sets are one undo step. */
  batch(fn: () => void): void;
  /** Its node's actions, ready to run. */
  run(action: number): void;
  /** Its children, drawn. */
  children: readonly unknown[];
}

/* ---------------------------------------------------------------- the other lists */

/** Units a number is shown in. Adding one here is all a new unit needs. */
export const UNITS = {
  s: 'seconds; reads as m:ss from a minute (docs/05, "How a number is written")',
  ms: 'milliseconds',
  Hz: 'hertz',
  dB: 'decibels',
  dBFS: 'decibels full scale; on a pedal knob, on its own line under the number',
  LUFS: 'loudness units; on a pedal knob, on its own line under the number',
  '%': 'percent, written right after the number',
} as const;
export type UnitName = keyof typeof UNITS;

/** The text checks a parameter may name: what each accepts, in words and as the test the page, the cleaner and the
 *  validator all run. */
const seedText = (s: string) => /^\d{1,10}$/.test(s.trim()) && Number(s.trim()) <= 4294967295;
export const CHECKS = {
  seed: { doc: 'A whole number from 0 to 4294967295.', test: seedText },
  seedOrMinusOne: { doc: 'A whole number from 0 to 4294967295, or -1.', test: (s: string) => s.trim() === '-1' || seedText(s) },
  seedOrEmpty: { doc: 'A whole number from 0 to 4294967295, or empty.', test: (s: string) => s.trim() === '' || seedText(s) },
  timesteps: {
    doc: 'Numbers from 0 to 1, comma-separated, at least two, each smaller than the last.',
    test: (s: string) => { const v = s.split(',').map(x => x.trim()).filter(Boolean).map(Number); return v.length >= 2 && v.every((x, i) => Number.isFinite(x) && x >= 0 && x <= 1 && (i === 0 || x < v[i - 1]!)); },
  },
} as const satisfies Record<string, { doc: string; test(text: string): boolean }>;
export type CheckName = keyof typeof CHECKS;

/** Where a server-listed choice's options come from, and which fixture list the validator checks its values
 *  against (tools/fixtures/real-app.json). */
export const OPTION_SOURCES = {
  'plugins.solver': { doc: 'GET /api/plugins solvers', fixture: 'plugins.solver' },
  'plugins.scheduler': { doc: 'GET /api/plugins schedulers', fixture: 'plugins.scheduler' },
  'plugins.guidance': { doc: 'GET /api/plugins guidance modes', fixture: 'plugins.guidance' },
  'plugins.postprocess': { doc: 'GET /api/plugins post-process plugins', fixture: 'plugins.postprocess' },
  models: { doc: 'GET /api/backends/models, one bucket', fixture: null },
  languages: { doc: 'the vocal languages the app knows', fixture: null },
  'adapters.lm': { doc: 'the planner LM adapters installed', fixture: null },
  'mm3.planks': { doc: 'MiniMax-Music3\'s saved Planks', fixture: null },
  'mm3.hiddens': { doc: 'MiniMax-Music3\'s saved full plans', fixture: null },
  'caption.sources': { doc: 'the caption source\'s tracks', fixture: null },
  'caption.datasets': { doc: 'the caption datasets', fixture: null },
} as const;
export type OptionSourceName = keyof typeof OPTION_SOURCES;

/** What a desk fact is worked out from: the values and the state in force (a definition off the desk reads as its
 *  defaults and holds no state: src/derive/core.ts, "the value in force"), and the engine. */
export interface FactInput {
  value(key: string): Value | undefined;
  state: { readonly [key: string]: Json | undefined };
  engine: EngineId;
}
const lines = (t: unknown) => String(t ?? '').split('\n');
const DIRECTIVE = /^\s*\[[^\]]+\]\s*\{[^}]*#\d+\s*=/;
const slotsOf = (f: FactInput) => (Array.isArray(f.state.slots) ? f.state.slots : []) as { ph?: number[] }[];
const stackOn = (f: FactInput) => f.engine === 'ace' && f.value('ad.adv') === 'advanced' && slotsOf(f).length >= 2;
const directives = (f: FactInput) => stackOn(f) && lines(f.value('lyrics.text')).some(l => DIRECTIVE.test(l));

/** Desk facts a condition may name besides the definitions' own state keys: facts the page works out, each with the
 *  rule it is worked out by (`of`), or none when the page is told it (the plugin host, another engine's stash). */
export const DESK_FACTS = {
  adapters: { doc: 'How many adapters are loaded on this engine (atLeast).', of: (f: FactInput) => slotsOf(f).length },
  adaptersAway: { doc: 'The other engines that keep adapters for when you switch back, as words (" · ACE-Step 1.5 keeps its adapter for when you switch back"), or nothing. From the engines\' stashes.' },
  runtimeForced: {
    doc: 'Adapters are forced to runtime mode: section directives or a phase window, with a stack of two or more.',
    of: (f: FactInput) => directives(f) || (stackOn(f) && slotsOf(f).some(s => !!s.ph && (s.ph[0]! > 0 || s.ph[1]! < 100))),
  },
  sectionDirectives: { doc: 'The lyrics carry per-section adapter directives, with a stack of two or more.', of: directives },
  sectionTags: { doc: 'How many section tags ([Verse], [Chorus]) the lyrics hold (atLeast).', of: (f: FactInput) => lines(f.value('lyrics.text')).filter(l => /^\s*\[[^\]]+\]/.test(l)).length },
  customTimesteps: {
    doc: 'Latent & correction holds two or more valid custom timesteps, which replace Steps and Schedule.',
    of: (f: FactInput) => CHECKS.timesteps.test(String(f.value('lat.ts') ?? '')),
  },
  vstPlugins: { doc: 'How many VST3 plugins are in the chain (atLeast). Told by the plugin host.' },
} as const satisfies Record<string, { doc: string; of?: (f: FactInput) => number | boolean }>;
export type DeskFactName = keyof typeof DESK_FACTS;

/** Named actions a node may run that are not changes of a value: each opens something or talks to the server. */
export const ACTIONS = {
  vstHost: 'Opens the VST3 host to add a plugin to the chain.',
  loadAdapter: 'Opens the adapter list to load one into the next slot.',
  loadPlannerAdapter: 'Opens the planner LM adapter list (ACE-Step).',
  composeCaption: 'Runs Compose caption, which writes BPM, key and vocal details into the caption.',
  scorePreview: 'Opens the score preview for the lead sheet, or plans one first.',
  promptWrite: 'Write it for me: fills an empty box and empty lyrics (simulated), or asks before replacing the lyrics.',
  expandWildcards: 'Replaces each {a|b|c} wildcard in the box or the lyrics (its argument) with one of its choices.',
  moveToLyrics: 'Moves what looks like lyrics from the box to the lyric sheet.',
  tempoFromPrompt: 'Sets the tempo field to the BPM the box names, bringing the module that has it.',
  plainCaption: 'Turns a Structured Caption into plain words on an engine that reads plain words.',
  editCaptionCopy: "Makes the caption a dataset supplies the box's own text, and the source Custom.",
  datasetTag: "Adds the dataset tag it is given to the box's items, or takes it out.",
  chooseDataset: 'Chooses the caption dataset it is given; a source track it does not hold goes back to Custom.',
  importLatent: 'Continues from the latent file it is given, with its tempo, key, lyrics and caption.',
  clearLatent: 'Stops using the latent.',
  promptLocked: 'Says why a caption a dataset supplies cannot be typed over.',
  insertSectionTag: 'Inserts the section tag it is given into the lyrics at a line boundary.',
  stylePresets: 'Opens Presets & genres: style presets that replace the box, and genres added to it or taken out.',
  moreRefs: 'Opens every recent reference track in the popover; one loads it as the reference.',
} as const;
export type ActionName = keyof typeof ACTIONS;

/** The containers every definition gets without naming them: drawn by the shell from the definition itself. */
export const SHELLS = {
  tile: { css: ['20-tile.css', '21-desk.css'], doc: 'The tile: header with grip, group and name, its ×, the body, the "Also set" foot, the unsupported note, and the one-line strip a tile becomes when it has nothing to show.' },
  pedal: { css: ['27-pedals.css', '27-pedalboard.css'], doc: 'The pedal: face in its hue (the neutral face when it has no switch), name, LED, foot switch (or "Always on"), remove tab, jacks and cables; 1U or 2U at Lab (2U from three numbers), one size at Studio (132 x 196) and at Quick (112 wide). Its Lab body is laid out from its parameters by layOut below.' },
  sideUnit: { css: ['28-side-units.css'], doc: 'The side unit: a rack strip with a name column, its object, its controls at Lab (laid out by layOut below), a power button and a remove button.' },
  board: { css: ['27-pedalboard.css'], doc: 'The Pedalboard tile: chain switch, count, the board with cables, the side units row.' },
} as const;

/** The part a pedal's or a side unit's parameter is laid out with at Lab (docs/01, "How a pedal and a side unit are
 *  laid out"). The shell and the validator both call this; it is the only statement of the rule. */
export function layOut(kind: 'pedal' | 'unit', type: ValueType, optionCount: number | null): PartName {
  if (type === 'number') return 'knob';
  if (type === 'boolean') return 'ledButton';
  if (type === 'text') return 'textField';
  return kind === 'unit' && optionCount !== null && optionCount <= 4 ? 'chips' : 'pick';
}

/** A pedal is 2U at Lab, and in its thumbnail, from three numbers. */
export const pedalUnits = (numbers: number): 1 | 2 => (numbers >= 3 ? 2 : 1);
