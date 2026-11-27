// The desk store: what is on the desk (modules in the user's order, the board in chain order), the tier, the engine,
// the values, undo and redo, and the autosave. Every change goes through the core: a value through the Change a part's
// setter built (bindPart, src/derive/parts.ts), which the core has already cleaned and named; an engine switch through
// switchEngine(); a record through readDesk() and savedDeskOf(). The store decides nothing about a value: it applies
// what the core returns, records it as one undo step, and puts back only what a step changed.

import { create } from 'zustand';
import type { Definition, EngineId, Tier, Value } from '../../definitions/types.ts';
import {
  addTo, applyChange, arrivalChange, boardOrder, deskStep, emptyBook, emptyDesk, engineStep, leavesWith, newOn, onOf as coreOnOf, paramSetter, readDesk, removeFrom, removedWords, savedDeskOf,
  stepWords, switchEngine, msg, keptWords, resolve, type Change, type DeskPath, type Desk, type EngineBook, type Msg, type Slot, type StepWords,
} from '../../derive.ts';
import { defOf, ix, MODELS } from '../model/index.ts';
import { undoables } from '../register/undoable.ts';
import { service } from '../register/services.ts';
import { SERVER_MODEL_BUCKETS } from '../services/models.ts';
import { keepAside, tellOnBoot } from './stored.ts';
import { bootDesk, deskRead, writeDesk } from './desk-tabs.ts';
import { readPref, writePref } from '../kit/storage.ts';

/** Where the desk is kept between visits. */
export const DESK_KEY = 'hotstep.create.desk';
/** The engines this browser has been on (the concept's hs3-engseen): the first switch to another says what it brings. */
const SEEN_KEY = 'hotstep.create.engines';
const seenEngines = (): string[] => readPref<string[]>(SEEN_KEY, [], (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : undefined));
const seeEngine = (e: string) => { const a = seenEngines(); if (!a.includes(e)) writePref(SEEN_KEY, [...a, e]); };

/* ---------------------------------------------------------------- undo: what a step changed, path by path */

/** The desk as paths (a value, an auto switch, a state, the modules, the board, the engine, the tier, the engines' book), each
 *  with its JSON: a step is the paths it changed, and undoing it puts back only those that nothing has changed since. */
export type Flat = Map<string, string>;
export interface Parts { desk: Desk; book: EngineBook; mods: string[]; board: string[] }
function flatOf(p: Parts): Flat {
  const f: Flat = new Map();
  for (const [k, v] of Object.entries(p.desk.vals)) f.set('v:' + k, JSON.stringify(v));
  for (const [k, v] of Object.entries(p.desk.auto)) f.set('a:' + k, JSON.stringify(v));
  for (const [k, v] of Object.entries(p.desk.state)) f.set('s:' + k, JSON.stringify(v));
  f.set('mods', JSON.stringify(p.mods)); f.set('board', JSON.stringify(p.board)); f.set('engine', JSON.stringify(p.desk.engine)); f.set('tier', JSON.stringify(p.desk.tier)); f.set('book', JSON.stringify(p.book));
  /* the packages' undoable state, as it is now (register/undoable.ts) */
  for (const [n, s] of undoables()) f.set('x:' + n, JSON.stringify(s.read()));
  return f;
}
/** The parts with the paths `moved` set as `to` has them (a path `to` lacks is taken away); everything else is kept as
 *  it is, the same objects, so what did not change is not new to anything that watches it. */
function unflat(base: Parts, moved: string[], to: Flat): Parts {
  const p = base.desk;
  let vals = p.vals, auto = p.auto, state = p.state, engine = p.engine, tier = p.tier, mods = base.mods, board = base.board, book = base.book;
  const put = <V,>(o: { [k: string]: V }, was: { [k: string]: V }, k: string, j: string | undefined): { [k: string]: V } => { const n = o === was ? { ...o } : o; if (j === undefined) delete n[k]; else n[k] = JSON.parse(j) as V; return n; };
  for (const path of moved) {
    const j = to.get(path);
    if (path.startsWith('v:')) vals = put(vals, p.vals, path.slice(2), j);
    else if (path.startsWith('a:')) auto = put(auto, p.auto, path.slice(2), j);
    else if (path.startsWith('s:')) state = put(state, p.state, path.slice(2), j);
    else if (path.startsWith('x:')) { const s = undoables().get(path.slice(2)); if (s && j !== undefined && JSON.stringify(s.read()) !== j) s.write(JSON.parse(j)); }
    else if (path === 'mods') mods = JSON.parse(j!) as string[];
    else if (path === 'board') board = JSON.parse(j!) as string[];
    else if (path === 'engine') engine = JSON.parse(j!) as EngineId;
    else if (path === 'tier') tier = JSON.parse(j!) as Tier;
    else if (path === 'book') book = JSON.parse(j!) as EngineBook;
  }
  const on = onOf(mods, board), same = on.size === p.on.size && [...on].every(x => p.on.has(x));
  const desk: Desk = vals === p.vals && auto === p.auto && state === p.state && engine === p.engine && tier === p.tier && same ? p : { ...p, vals, auto, state, engine, tier, on: same ? p.on : on };
  return { desk, book, mods, board };
}
const onOf = (mods: readonly string[], board: readonly string[]) => coreOnOf(ix, mods, board);
/** What takes focus for a module, pedal or side unit that comes back (its grip, foot switch or power): an Undo of its
 *  removal, a Redo of its adding. */
export const gripOf = (d: Definition): string => (d.kind === 'module' ? `.tile[data-m="${d.id}"] .grip` : d.kind === 'unit' ? `[data-xid="${d.id}"] .u-pow` : `[data-pid="${d.id}"] .foot, [data-pid="${d.id}"] .px`);

export interface Entry {
  words: StepWords;
  /** The desk before the step, for naming a merged run (stepWords from the first desk to the last). */
  first: Desk;
  before: Flat;
  after: Flat;
  /** Steps of one gesture (a drag, a held key, typing in one field) merge into one entry: the gesture's id. */
  gesture: string | null;
  at: number;
  /** Where focus goes when the step is undone (a selector). */
  back?: string;
  /** Where focus goes when the step is redone (a selector): the tile or pedal an add brings back (RC-07). */
  forth?: string;
  /** A step that is no change to the desk (a saved record replaced, renamed or deleted: store/workflows.ts) undoes and
   *  redoes itself, by name, on the records as they are then; either may say what it left alone. */
  run?: { undo(): Slot | void; redo(): Slot | void };
}

export interface Toast { text: Slot; action?: { label: Slot; run: () => void } }

export interface DeskStore extends Parts {
  undo: Entry[];
  redo: Entry[];
  toast: Toast | null;
  /** Spoken in the live region: everything said in one task, together (the concept's say(), F-12). Every toast is said
   *  too, so what the page shows is also told to a screen reader. */
  said: { text: Slot[]; n: number } | null;
  /** Where focus should go once the desk has redrawn: selectors tried in order, the first on the page wins. Set by a
   *  step that removed what had focus. */
  focus: string[] | null;
  /** Where each removed module stood (the module after it), so adding it back puts it there. */
  gone: { [id: string]: string | null };
  /** What the last add should ring because it was already there: a tile (`flash`) or a pedal or unit (`here`). */
  flash: { id: string; ring: 'flash' | 'here'; n: number } | null;

  /** Applies a change a part made and records it as one step. `from` names the part: a gesture is one part's, and a
   *  change from another part while it runs is a step of its own. Returns the step it recorded (or the gesture's step
   *  it joined): the one a toast's Undo takes back. Every way of making a step returns its own, so nothing guesses
   *  which step is "the newest". */
  commit(c: Change, from?: string): Entry;
  /** A value set from outside any part (Reuse, "Use N takes", a foot switch on the board): cleaned and named as a
   *  control's change is (the core's paramSetter), `label` renaming the step; the step, or null when nothing changed. */
  setValue(key: string, v: Value, label?: Msg): Entry | null;
  beginGesture(tag: string): void;
  endGesture(tag?: string): void;
  /** The gesture in progress, if any (the test layer's scripts ask). */
  gestureNow(): string | null;
  setTier(t: Tier): void;
  switchEngine(to: EngineId): void;
  /** Adds a module, pedal or unit where the core puts it: `added` with its step, `there` (already on the desk: it rings)
   *  or `lab` (a Lab module outside Lab, offered by the caller). */
  add(id: string, before?: string | null): { did: 'added' | 'there' | 'lab'; step: Entry | null };
  remove(id: string, focusAfter?: string | string[] | null): void;
  move(id: string, before: string | null, back?: string): void;
  runUndo(entry?: Entry): void;
  runRedo(entry?: Entry): void;
  showToast(t: Toast | null): void;
  say(text: Slot): void;
  setFocus(sel: string | string[] | null): void;
  /** A change to a package's undoable state (register/undoable.ts) or to the desk's make-up, made by fn (with
   *  applyDesk): one step with the core's words; the step, or null when fn changed nothing. */
  deskStep(words: StepWords, fn: () => void): Entry | null;
  /** Sets the desk's parts at once, inside a deskStep: what is on the desk (Desk.on) follows the modules and the board
   *  given, by the core's one rule (onOf); `flash` rings a module that arrived. A feature never writes the store's
   *  fields itself. */
  applyDesk(p: Partial<Parts> & { flash?: string }): void;
  /** A text field's own Ctrl+Z moved `e` (a step that wrote its text) to `after`, or took it back to where it started
   *  (null: it goes); `desk` is the desk with the field's text (store/fields.ts). */
  amendStep(e: Entry, after: Flat | null, desk: Desk): void;
  /** A step that undoes and redoes itself (Entry.run): a saved record's replacement, rename or deletion. */
  recordStep(words: StepWords, run: NonNullable<Entry['run']>, back?: string): Entry;
  /** What the engine told the page: its lists, the selected models, the plugin host's count, the VRAM figures. Lists
   *  and selections are added to what it was told before (each engine's model buckets arrive on their own). */
  told(o: { lists?: Desk['lists']; selection?: Desk['selection']; vstPlugins?: number; vram?: Desk['vram']; adaptersAway?: string; songs?: Desk['songs']; sessions?: Desk['sessions']; hold?: NonNullable<Desk['told']>['hold'] }): void;
}

const UNDO_MAX = 100;
let gestures = 0;
let modelChanges: Promise<void> = Promise.resolve();

/** A stored desk's text as the store's parts (null: it cannot be used). */
export function deskOf(text: string | null): (Parts & { told: Msg | null }) | null {
  let raw: unknown = null;
  try { raw = text ? JSON.parse(text) : null; } catch { raw = null; }
  const r = raw ? readDesk(ix, raw) : null;
  if (!r) return null;
  const ids = [...r.desk.on];
  const mods = ids.filter(id => { const d = defOf(id); return d?.kind === 'module' && !d.builtIn; });
  const board = boardOrder(ix, ids.filter(id => defOf(id)?.kind !== 'module'));
  return { desk: { ...r.desk, on: onOf(mods, board) }, book: r.book, mods, board, told: r.told };
}

function initial(): Parts & { told: Msg | null } {
  /* storage's desk, or this tab's own when another tab wrote since (store/desk-tabs.ts, RC-08) */
  const text = bootDesk(DESK_KEY), r = deskOf(text);
  /* a desk that cannot be used is copied aside before the next autosave writes over it, and said once (F-16) */
  if (!r && text) { keepAside(DESK_KEY, text); tellOnBoot(msg('store.desk')); }
  if (!r) return { desk: emptyDesk(ix), book: emptyBook(), mods: [], board: [], told: null };
  /* what was read is not written back unchanged, so a tab that only looks never writes over another's newer desk */
  deskRead(JSON.stringify(savedDeskOf(ix, r.desk, r.book)));
  return r;
}

export const useDesk = create<DeskStore>()((set, get) => {
  const start = initial();
  seeEngine(start.desk.engine);
  let saying = false;
  /* the gesture in progress, whose changes merge into one step: the store's own bookkeeping, which nothing draws, so
     beginning or ending one tells no one */
  let gesture: string | null = null;
  /** What the live region says next: everything said in one task, together. */
  const saidWith = (text: Slot): DeskStore['said'] => {
    const was = get().said, out = { text: saying && was ? [...was.text, text] : [text], n: (was?.n ?? 0) + 1 };
    if (!saying) { saying = true; queueMicrotask(() => { saying = false; }); }
    return out;
  };
  /** A toast, and its words said: what a step adds to its one update of the store. */
  const notice = (t: Toast | null): Partial<DeskStore> => (t ? { toast: t, said: saidWith(t.text) } : { toast: null });
  /** Records a step from the parts as they were to the parts as they are now, in one update of the store with what
   *  `also` adds for the step (a toast, a focus request). `g0`: the gesture the step belongs to, when the caller says (a
   *  run of moves). */
  const record = (prev: Parts, next: Parts, words: StepWords, back?: string, from?: string, named?: Change['named'], forth?: string, also?: (e: Entry) => Partial<DeskStore>, g0?: string): Entry => {
    const s = get(), before = flatOf(prev), after = flatOf(next), last = s.undo[s.undo.length - 1];
    /* the gesture in progress is this change's when the change comes from the part that began it */
    const g = g0 ?? (gesture && (from === undefined || gesture.startsWith(from + '|')) ? gesture : null);
    if (g && last && last.gesture === g) {
      const merged = stepWords(ix, last.first, next.desk, named ? { named } : undefined) ?? words;
      const joined: Entry = { ...last, after, words: merged, at: Date.now() };
      set({ ...next, undo: [...s.undo.slice(0, -1), joined], redo: [], ...also?.(joined) });
      return joined;
    }
    const entry: Entry = { words, first: prev.desk, before, after, gesture: g, at: Date.now(), ...(back ? { back } : {}), ...(forth ? { forth } : {}) };
    set({ ...next, undo: [...s.undo, entry].slice(-UNDO_MAX), redo: [], ...also?.(entry) });
    return entry;
  };
  const parts = (): Parts => { const s = get(); return { desk: s.desk, book: s.book, mods: s.mods, board: s.board }; };
  /** Moves the desk across an entry, path by path: a path changed since stays as it is, and the note says so (the core's
   *  keptWords). `moved` is false when nothing of the step was left to move: it is spent (F-24). */
  const cross = (from: Flat, to: Flat): { moved: boolean; note: Slot | null; next: Parts | null } => {
    const now = flatOf(parts()), paths = new Set([...from.keys(), ...to.keys()]), kept: string[] = [], moved: string[] = [];
    for (const p of paths) {
      if (from.get(p) === to.get(p)) continue;
      if (now.get(p) !== from.get(p)) { if (now.get(p) !== to.get(p)) kept.push(p); continue; }
      moved.push(p);
    }
    /* the parts it moves to, which the Undo or Redo sets in its one update of the store */
    const next = moved.length ? unflat(parts(), moved, to) : null;
    const of = (pre: string) => kept.filter(p => p.startsWith(pre)).map(p => p.slice(2));
    return { moved: moved.length > 0, next, note: keptWords(ix, { keys: [...of('v:'), ...of('a:')], state: of('s:'), parts: kept.filter((p): p is DeskPath => /^(mods|board|engine|tier)$/.test(p)) }, (next ?? parts()).desk, !moved.length) };
  };
  /** What an Undo or Redo says: done, with what it left alone; or nothing to do, and why. */
  const crossed = (e: Entry, way: 'undone' | 'redone', r: { moved: boolean; note: Slot | null }): Slot => {
    if (!r.moved) return { id: `ui.${way}.nothing${r.note ? '.kept' : ''}`, slots: { what: e.words.label, ...(r.note ? { kept: r.note } : {}) } };
    const said: Slot = { id: `ui.${way}`, slots: { what: e.words[way] ?? e.words.label } };
    return r.note ? { list: [said, r.note], join: 'sentences' } : said;
  };
  return {
    ...start, undo: [], redo: [], toast: start.told ? { text: start.told } : null, said: null, focus: null, gone: {}, flash: null,

    commit(c, from) {
      const prev = parts(), desk = applyChange(prev.desk, c), said = c.said;
      const keys = Object.keys(c.vals);
      const engine = prev.desk.engine, param = MODELS.params.find(p => p.key === keys[0]);
      const options = param && resolve(param, engine).options;
      const bucket = options && !Array.isArray(options) && options.from === 'models' ? options.bucket : undefined;
      const select = keys.length === 1 && bucket && SERVER_MODEL_BUCKETS[engine]?.includes(bucket) && !Object.keys(c.auto).length && !Object.keys(c.state).length ? service('models').select : undefined;
      if (select && bucket) {
        const key = keys[0]!, value = c.vals[key];
        modelChanges = modelChanges.then(async () => {
          const prefix = `${engine}.`;
          const selection = Object.fromEntries(Object.entries(get().desk.selection ?? {}).filter(([k]) => k.startsWith(prefix)).map(([k, v]) => [k.slice(prefix.length), v]));
          selection[bucket] = typeof value === 'string' ? value : '';
          if (!await select(engine, selection)) throw new Error('Model selection failed');
          const current = get().desk;
          const vals = { ...current.vals };
          if (current.engine === engine) delete vals[key];
          set({ desk: { ...current, vals, selection: { ...current.selection, [`${prefix}${bucket}`]: selection[bucket]! } } });
        }).catch(() => get().showToast({ text: { id: 'models.selectFailed', en: 'Could not switch model.' } }));
        const before = flatOf(prev);
        return { words: c.words, first: prev.desk, before, after: before, gesture: null, at: Date.now() };
      }
      return record(prev, { ...prev, desk }, c.words, undefined, from, c.named, undefined, said ? () => notice({ text: said }) : undefined);
    },
    setValue(key, v, label) {
      let e: Entry | null = null;
      paramSetter(ix, key, () => get().desk, c => { e = get().commit(label ? { ...c, words: { ...c.words, label } } : c); })?.set(v as never);
      return e;
    },
    beginGesture(tag) { if (!gesture || !gesture.startsWith(tag + '#')) gesture = `${tag}#${++gestures}`; },
    endGesture(tag) { if (gesture && (!tag || gesture.startsWith(tag + '#'))) gesture = null; },
    gestureNow: () => gesture,
    setTier(t) { const s = get(); if (s.desk.tier !== t) set({ desk: { ...s.desk, tier: t } }); },

    switchEngine(to) {
      const prev = parts();
      if (prev.desk.engine === to) return;
      const r = switchEngine(ix, prev.desk, prev.book, to);
      /* a module the new engine does not have and that cannot wait parked (a source) leaves the desk with it */
      const mods = prev.mods.filter(id => r.desk.on.has(id)), board = prev.board.filter(id => r.desk.on.has(id));
      const fresh = !seenEngines().includes(to), desk = { ...r.desk, on: onOf(mods, board) };
      seeEngine(to);
      record(prev, { desk, book: r.book, mods, board }, engineStep(to), undefined, undefined, undefined, undefined, entry => notice({ text: (fresh && newOn(ix, desk, to, r.toast)) || r.toast, action: { label: { id: 'ui.undo' }, run: () => get().runUndo(entry) } }));
    },

    add(id, before) {
      const s = get(), d = defOf(id); if (!d) return { did: 'there', step: null };
      /* where it goes is the core's (addTo), and what a pedal or side unit arrives as (engaged, unless it would have
         nothing to run: arrivalChange) */
      const r = addTo(ix, s.desk, s.mods, s.board, d.id, before, s.gone);
      if (r.did === 'there') set({ flash: { id: d.id, ring: d.kind === 'module' ? 'flash' : 'here', n: (s.flash?.n ?? 0) + 1 } });
      if (r.did !== 'added') return { did: r.did, step: null };
      const prev = parts(), desk = d.kind === 'module' ? prev.desk : applyChange(prev.desk, arrivalChange(ix, d, prev.desk));
      return { did: 'added', step: record(prev, { desk: { ...desk, on: onOf(r.mods, r.board) }, book: prev.book, mods: r.mods, board: r.board }, deskStep('add', d, prev.desk, ix), undefined, undefined, undefined, gripOf(d)) };
    },

    remove(id, focusAfter?: string | string[] | null) {
      const prev = parts(), d = defOf(id); if (!d || !prev.desk.on.has(d.id)) return;
      /* what leaves with it, and where it stood, are the core's (removeFrom) */
      const { mods, board, stood, pedals, last } = removeFrom(ix, prev.mods, prev.board, d.id);
      const gone = d.kind === 'module' ? { ...get().gone, [d.id]: stood } : get().gone;
      const words = deskStep('remove', d, prev.desk, ix);
      record(prev, { ...prev, desk: { ...prev.desk, on: onOf(mods, board), state: leavesWith(d, prev.desk.state) }, mods, board }, words, gripOf(d), undefined, undefined, undefined,
        entry => ({ gone, focus: focusAfter ? [focusAfter].flat() : null, ...notice({ text: removedWords(d, prev.desk, pedals, last), action: { label: { id: 'ui.undo' }, run: () => get().runUndo(entry) } }) }));
    },

    move(id, before, back) {
      const prev = parts(), d = defOf(id); if (!d) return;
      const mods = prev.mods.filter(x => x !== id), i = before ? mods.indexOf(before) : -1;
      if (i >= 0) mods.splice(i, 0, id); else mods.push(id);
      if (mods.join() === prev.mods.join()) return;
      /* a run of presses on one tile's grip, each within two seconds of the last, is one move (30-desk.js) */
      const s = get(), lastE = s.undo[s.undo.length - 1], tag = `move:${id}#`;
      const g = lastE?.gesture?.startsWith(tag) && Date.now() - lastE.at < 2000 ? lastE.gesture : `${tag}${++gestures}`;
      record(prev, { ...prev, desk: { ...prev.desk, on: onOf(mods, prev.board) }, mods }, deskStep('move', d, prev.desk, ix), back, undefined, undefined, undefined, undefined, g);
      gesture = null;
    },

    /* an Undo or a Redo is one update of the store: the history, the parts it puts back, the focus and the toast */
    runUndo(entry) {
      const s = get(), e = entry ?? s.undo[s.undo.length - 1]; if (!e) return;
      const i = s.undo.indexOf(e); if (i < 0) return;
      gesture = null;
      const r = e.run ? { moved: true, note: e.run.undo() ?? null, next: null } : cross(e.after, e.before), now = get();
      set({ ...r.next, undo: now.undo.filter(x => x !== e), redo: [...now.redo, e], focus: e.back ? [e.back] : null, ...notice({ text: crossed(e, 'undone', r), action: { label: { id: 'ui.redo' }, run: () => get().runRedo(e) } }) });
    },
    runRedo(entry) {
      const s = get(), e = entry ?? s.redo[s.redo.length - 1]; if (!e) return;
      const i = s.redo.indexOf(e); if (i < 0) return;
      gesture = null;
      const r = e.run ? { moved: true, note: e.run.redo() ?? null, next: null } : cross(e.before, e.after), now = get();
      set({ ...r.next, redo: now.redo.filter(x => x !== e), undo: [...now.undo, e], ...(e.forth ? { focus: [e.forth] } : {}), ...notice({ text: crossed(e, 'redone', r), action: { label: { id: 'ui.undo' }, run: () => get().runUndo(e) } }) });
    },
    deskStep(words, fn) {
      const prev = parts(), before = flatOf(prev); fn();
      const s = get(), after = flatOf(parts());
      if ([...after].every(([k, v]) => before.get(k) === v)) return null;
      const e: Entry = { words, first: prev.desk, before, after, gesture: null, at: Date.now() };
      set({ undo: [...s.undo, e].slice(-UNDO_MAX), redo: [] });
      return e;
    },
    applyDesk(p) {
      const s = get(), mods = p.mods ?? s.mods, board = p.board ?? s.board;
      set({ desk: { ...(p.desk ?? s.desk), on: onOf(mods, board) }, book: p.book ?? s.book, mods, board, ...(p.flash ? { flash: { id: p.flash, ring: 'flash' as const, n: (s.flash?.n ?? 0) + 1 } } : {}) });
    },
    amendStep(e, after, desk) {
      const s = get();
      set({ desk, undo: after ? s.undo.map(x => (x === e ? { ...e, after } : x)) : s.undo.filter(x => x !== e) });
    },
    recordStep(words, run, back) {
      const s = get(), f = flatOf(parts()), e: Entry = { words, first: s.desk, before: f, after: f, gesture: null, at: Date.now(), run, ...(back ? { back } : {}) };
      set({ undo: [...s.undo, e].slice(-UNDO_MAX), redo: [] });
      return e;
    },
    showToast(t) { set(notice(t)); },
    say(text) { set({ said: saidWith(text) }); },
    setFocus(sel) { set({ focus: sel === null ? null : [sel].flat() }); },
    /* what the page is told is set in one update, and only what differs from what it was told before: told the same
       again (the engines' book's holds after an Undo), nothing changes */
    told(o) {
      const d = get().desk, same = (a: unknown, b: unknown) => a === b || JSON.stringify(a) === JSON.stringify(b);
      const merged = <V,>(was: { [k: string]: V } | undefined, add: { [k: string]: V } | undefined) => (add && Object.keys(add).some(k => !was || !(k in was) || !same(was[k], add[k])) ? { ...was, ...add } : null);
      const lists = merged(d.lists, o.lists), selection = merged(d.selection, o.selection), songs = merged(d.songs, o.songs), sessions = merged(d.sessions, o.sessions);
      const vram = o.vram && !same(o.vram, d.vram) ? o.vram : null;
      let told = d.told;
      if (o.vstPlugins !== undefined && o.vstPlugins !== told?.vstPlugins) told = { ...told, vstPlugins: o.vstPlugins };
      /* the words for another engine's adapters (package 3b: features/adapters.tsx, from the engines' book) */
      if (o.adaptersAway !== undefined && o.adaptersAway !== told?.adaptersAway) told = { ...told, adaptersAway: o.adaptersAway };
      /* what the engines' book holds for another engine, which a held value's control says (features/held.ts, RD-03) */
      if (o.hold !== undefined && JSON.stringify(o.hold) !== JSON.stringify(told?.hold ?? {})) told = { ...told, hold: o.hold };
      if (!lists && !selection && !songs && !sessions && !vram && told === d.told) return;
      set({ desk: { ...d, ...(lists ? { lists } : {}), ...(selection ? { selection } : {}), ...(vram ? { vram } : {}), ...(songs ? { songs } : {}), ...(sessions ? { sessions } : {}), ...(told !== d.told ? { told } : {}) } });
    },
  };
});

/** Model changes finish before the host enqueues a render. */
export const pendingModelChanges = (): Promise<void> => modelChanges;

/* ---------------------------------------------------------------- the autosave
   Everything, on every change of the desk or the engines' book, as the core writes it (savedDeskOf), read back by
   readDesk() on the next visit; marked with the tab that wrote it (store/desk-tabs.ts). A toast, a focus request or
   the history moving writes nothing. A refused write (storage full or off) is reported (store/stored.ts): the read-out
   says Not saved, and the desk lives while the tab is open; it is written again with the next change, or when the tab
   is hidden (features/desk-tabs.ts). */
export const saveDesk = (): boolean => { const s = useDesk.getState(); return writeDesk(DESK_KEY, JSON.stringify(savedDeskOf(ix, s.desk, s.book))); };
useDesk.subscribe((s, prev) => { if (s.desk !== prev.desk || s.book !== prev.book) saveDesk(); });

/** The definitions of the modules on the desk, in the user's order. */
export const modsOf = (s: Pick<DeskStore, 'mods'>): Definition[] => s.mods.map(id => defOf(id)).filter((d): d is Definition => !!d);
