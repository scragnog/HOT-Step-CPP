import type { EngineId, Json, Revision, Workflow } from '../../definitions/types.ts';
import {
  cleanRevision, cleanStates, cleanValues, cleanWorkflow, fromReal, layoutOf, loadRevision,
  onOf, realState, revisionOf, roleKey, workflowOf, type Desk, type Index,
} from '../../derive.ts';

const object = (value: unknown): value is Record<string, unknown> =>
  !!value && typeof value === 'object' && !Array.isArray(value);

/** Classic loads the preset fields. Tiers also keeps the layout and exact desk values. */
export function profileData(ix: Index, desk: Desk, name: string, withContent: boolean, layout = workflowOf(ix, desk, name), revision = revisionOf(ix, desk, name, name, withContent)): Record<string, unknown> {
  const wired = realState(ix, desk);
  const trigger = roleKey(ix, 'trigger', desk.engine);
  const loraTrigger = trigger ? desk.vals[trigger] : undefined;
  const content = {
    ...wired.content,
    ...(typeof loraTrigger === 'string' ? { loraTrigger } : {}),
  };
  return {
    _format: 'hot-step-preset',
    _version: 2,
    ...wired.params,
    ...(Object.keys(wired.backendParams).length ? { backendParams: wired.backendParams } : {}),
    ...(withContent ? content : {}),
    _tiers: { layout, revision: {
      ...revision,
      ...(desk.state.seed !== undefined ? { state: { ...revision.state, seed: desk.state.seed } } : {}),
    } },
  };
}

export function legacyProfileData(ix: Index, desk: Desk, name: string, layout: Workflow, revision?: Revision): Record<string, unknown> {
  if (!revision) return { _format: 'hot-step-preset', _version: 2, _tiers: { layout } };
  const { mods, board } = layoutOf(ix, layout);
  const restored = loadRevision(ix, { ...desk, on: onOf(ix, mods, board) }, revision).desk;
  return profileData(ix, restored, name, revision.withContent === true, layout, revision);
}

export function readProfile(ix: Index, engine: EngineId, data: Record<string, unknown>) {
  const tiers = object(data._tiers) ? data._tiers : null;
  const layout = cleanWorkflow(ix, tiers?.layout);
  const revision = cleanRevision(ix, tiers?.revision)?.r;
  if (revision?.engine === engine || layout) return { layout, revision: revision?.engine === engine ? revision : null };

  // Classic's old presets used loraPath/loraScale. Its current caption is Tiers' prompt.
  const fields = {
    ...data,
    ...(object(data.backendParams) ? data.backendParams : {}),
    caption: data.caption ?? data.prompt,
    compose: { loraTrigger: data.loraTrigger },
    adapter: data.adapter ?? data.loraPath,
    adapterScale: data.adapterScale ?? data.loraScale,
  } as Record<string, Json>;
  const mapped = fromReal(ix, engine, fields);
  const auto = Object.fromEntries(Object.entries(mapped).filter(([key]) => ix.params.has(key)).map(([key, value]) => [key, value === null]));
  return { layout: null, revision: null, values: cleanValues(ix, mapped, auto), states: cleanStates(ix, mapped).state };
}
