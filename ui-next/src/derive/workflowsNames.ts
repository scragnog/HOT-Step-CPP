// Names, saved-work lookups and name checks for workflows and revisions.

import type { EngineId, Revision, Workflow } from '../definitions/types.ts';
import { FACTORY_REVISIONS, FACTORY_WORKFLOWS } from '../definitions/factory.ts';
import { msg, type Msg } from './messages.ts';

/* ---------------------------------------------------------------- names (F-02, F-10)
   One rule for every path that names a workflow or a revision: save, Save as, rename, import, the stored list and the
   merge between tabs. A name is taken in its normalised form (NFC, trimmed, a run of white space as one space) and
   compared in that form whatever its capitals, so two names that look the same are the same name, and no path can file
   two records under one key. An exact match is looked up first, so a list saved before the rule that holds
   "songwriter" beside the factory "Songwriter" still opens each. */

export const NAME_MAX = 28;
export const DRAFT_NAME_MAX = 40;
export const DRAFT_MAX = 30;
export const normName = (s: unknown): string => String(s ?? '').normalize('NFC').replace(/\s+/g, ' ').trim();
export const nameKey = (s: unknown): string => normName(s).toLowerCase();
export const sameName = (a: unknown, b: unknown): boolean => nameKey(a) === nameKey(b);

/** The user's saved workflows and revisions. A revision names its workflow (`workflow`), so a workflow may be called
 *  anything, "__proto__" included (F-20). */
export interface Saved { workflows: Workflow[]; revisions: Revision[] }
export const emptySaved = (): Saved => ({ workflows: [], revisions: [] });

/** A workflow by name, the user's or the factory's: an exact match first, then the same name. */
export function findWorkflow(saved: Saved, name: string | null | undefined): { w: Workflow; user: boolean } | null {
  if (name == null) return null;
  const u = saved.workflows.find(w => w.name === name), f = FACTORY_WORKFLOWS.find(w => w.name === name);
  if (u) return { w: u, user: true };
  if (f) return { w: f, user: false };
  const u2 = saved.workflows.find(w => sameName(w.name, name)), f2 = FACTORY_WORKFLOWS.find(w => sameName(w.name, name));
  return u2 ? { w: u2, user: true } : f2 ? { w: f2, user: false } : null;
}
export const isFactory = (name: string): boolean => FACTORY_WORKFLOWS.some(w => w.name === name);

/** A revision's identity: its workflow, its engine and its name. */
export interface RevId { workflow: string; engine: EngineId; name: string }
export const sameRev = (r: RevId, id: RevId) => sameName(r.workflow, id.workflow) && r.engine === id.engine && sameName(r.name, id.name);
/** The revisions under a workflow: the user's first, then the factory's. */
export function revisionsOf(saved: Saved, wf: string): { r: Revision; user: boolean }[] {
  return [...saved.revisions.filter(r => sameName(r.workflow, wf)).map(r => ({ r, user: true })), ...FACTORY_REVISIONS.filter(r => r.workflow === wf).map(r => ({ r, user: false }))];
}
/** A revision by its identity, the user's (exactly named first) or the factory's. */
export function findRevision(saved: Saved, id: RevId, user?: boolean): Revision | null {
  const mine = () => saved.revisions.find(r => r.workflow === id.workflow && r.engine === id.engine && r.name === id.name) ?? saved.revisions.find(r => sameRev(r, id));
  const factory = () => FACTORY_REVISIONS.find(r => r.workflow === id.workflow && r.engine === id.engine && r.name === id.name);
  return (user === false ? factory() : user === true ? mine() : mine() ?? factory()) ?? null;
}

/** Why a workflow cannot take this name (null: it can); `self` is the workflow being renamed. */
export function wfNameClash(saved: Saved, name: string, self?: string): Msg | null {
  if (FACTORY_WORKFLOWS.some(w => sameName(w.name, name) && w.name !== self)) return msg('wf.name.factory');
  const c = saved.workflows.find(w => sameName(w.name, name) && w.name !== self);
  return c ? msg('wf.name.taken', { name: c.name }) : null;
}
/** Why a revision cannot take this name under its workflow on its engine (null: it can). */
export function revNameClash(saved: Saved, wf: string, engine: EngineId, name: string, self?: string): Msg | null {
  if (FACTORY_REVISIONS.some(r => r.workflow === wf && r.engine === engine && sameName(r.name, name))) return msg('rev.name.factory');
  const c = saved.revisions.find(r => sameName(r.workflow, wf) && r.engine === engine && sameName(r.name, name) && r.name !== self);
  return c ? msg('rev.name.taken', { name: c.name, wf }) : null;
}

/** What Save does with a name: refuses it (said beside the field), asks to replace a record of the same name (whose
 *  own name is kept, C-02), or saves. */
export type SaveCheck = { refuse: Msg } | { replace: string; says: Msg } | { ok: string };
export function saveCheck(saved: Saved, as: 'rev' | 'wf', wf: string | null, engine: EngineId, typed: string): SaveCheck {
  const n = normName(typed).slice(0, NAME_MAX).trim();
  if (!n) return { refuse: msg('wf.name.empty') };
  if (as === 'rev' && wf) {
    if (FACTORY_REVISIONS.some(r => r.workflow === wf && r.engine === engine && sameName(r.name, n))) return { refuse: msg('rev.name.factory') };
    const c = saved.revisions.find(r => sameName(r.workflow, wf) && r.engine === engine && sameName(r.name, n));
    return c ? { replace: c.name, says: msg('rev.name.replace', { name: c.name, wf }) } : { ok: n };
  }
  if (FACTORY_WORKFLOWS.some(w => sameName(w.name, n))) return { refuse: msg('wf.name.factory') };
  const c = saved.workflows.find(w => sameName(w.name, n));
  return c ? { replace: c.name, says: msg('wf.name.replace', { name: c.name }) } : { ok: n };
}
