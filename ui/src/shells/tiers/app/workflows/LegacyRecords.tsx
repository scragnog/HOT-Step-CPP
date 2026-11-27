import { useState } from 'react';
import { cleanSeeds, findWorkflow, readDesk, readSaved, type Saved } from '../../derive.ts';
import { ENGINE_IDS } from '../../definitions/engines.ts';
import type { Json } from '../../definitions/types.ts';
import { ui, useSay } from '../i18n/index.ts';
import { readPref, writePref } from '../kit/storage.ts';
import { ix } from '../model/index.ts';
import { service } from '../register/services.ts';
import { savedRecordsChanged } from '../services/changes.ts';
import { recordName, sameRecordName } from '../services/record-names.ts';
import { sharedSeedNumber } from '../services/seeds.ts';
import { DESK_KEY } from '../store/desk.ts';
import { readStored } from '../store/stored.ts';
import { WF_KEY } from '../store/workflows.ts';
import { saveFile } from './file.ts';
import { legacyProfileData } from './profile-data.ts';

const CHOICE_KEY = 'hotstep.create.saved-records-upload';
const suffixName = (name: string, max: number, n: number) => {
  const suffix = n === 1 ? '' : ` (${n})`;
  return name.slice(0, max - suffix.length) + suffix;
};

function originals() {
  if (readPref(CHOICE_KEY, false, value => value === true ? true : undefined)) return null;
  const workflows = readStored(WF_KEY);
  const desk = readStored(DESK_KEY);
  const storedDesk = readDesk(ix, desk.v)?.desk;
  const rawSeeds = (desk.v as { state?: { stars?: Json }; stars?: Json } | null)?.state?.stars
    ?? (desk.v as { stars?: Json } | null)?.stars ?? storedDesk?.state.stars;
  const saved = readSaved(ix, workflows.v);
  const hasSeeds = Array.isArray(rawSeeds) && rawSeeds.length > 0;
  const seeds = cleanSeeds(rawSeeds);
  const badWorkflows = workflows.raw ? (saved?.bad ?? 1) : 0;
  if (!hasSeeds && !badWorkflows && !saved?.saved.workflows.length && !saved?.saved.revisions.length) return null;
  return {
    workflows, desk, storedDesk,
    saved: saved?.saved,
    seeds,
    bad: badWorkflows + (Array.isArray(rawSeeds) ? rawSeeds.length - seeds.length : 0),
  };
}

async function uploadLocal(source: NonNullable<ReturnType<typeof originals>>) {
  const seeds = service('seeds'), profiles = service('profiles');
  if (seeds.kind !== 'server' || profiles.kind !== 'server') return { count: 0, skipped: 0 };
  let count = 0, skipped = source.bad;
  if (source.seeds.length) {
    const existing = await seeds.list();
    for (const seed of source.seeds) {
      const number = sharedSeedNumber(seed.v);
      if (number === null) { skipped++; continue; }
      const stem = recordName(seed.n, 200) || `seed_${number}`;
      const nameBase = stem.startsWith('_') ? `seed${stem}` : stem;
      for (let n = 1; ; n++) {
        const name = suffixName(nameBase, 200, n);
        const found = existing.find(row => sameRecordName(row.name, name));
        if (found) {
          if (found.seed !== number || found.description !== seed.d || JSON.stringify(found.tags) !== JSON.stringify(seed.tags)) continue;
          if (seed.star && !found.favorite) await seeds.favorite(found.name, true);
          break;
        }
        const record = { name, seed: number, description: seed.d, tags: seed.tags, favorite: !!seed.star };
        await seeds.save(record);
        existing.push(record);
        count++;
        break;
      }
    }
  }
  if (source.saved) {
    const { workflows, revisions } = source.saved;
    const initial = source.storedDesk ?? { engine: ENGINE_IDS[0]!, tier: 'studio' as const, vals: {}, auto: {}, state: {}, on: new Set<string>() };
    const empty: Saved = { workflows: [], revisions: [] };
    const records = [
      ...workflows.map(layout => ({ engine: initial.engine, name: layout.name, data: legacyProfileData(ix, initial, layout.name, layout) })),
      ...revisions.flatMap(revision => {
        const layout = findWorkflow(source.saved ?? empty, revision.workflow)?.w;
        if (!layout) { skipped++; return []; }
        const name = `${layout.name} - ${revision.name}`;
        const desk = { ...initial, engine: revision.engine, vals: {}, auto: {}, state: {} };
        return [{ engine: revision.engine, name, data: legacyProfileData(ix, desk, name, layout, revision) }];
      }),
    ];
    for (const engine of new Set(records.map(record => record.engine))) {
      const existing = await profiles.list(engine);
      for (const record of records.filter(r => r.engine === engine)) {
        const stem = recordName(record.name, 100);
        for (let n = 1; ; n++) {
          const name = suffixName(stem, 100, n);
          const found = existing.find(row => sameRecordName(row.name, name));
          if (found) {
            if (JSON.stringify(found.data) === JSON.stringify(record.data)) break;
            continue;
          }
          const profile = { name, data: record.data };
          await profiles.save(engine, profile);
          existing.push(profile);
          count++;
          break;
        }
      }
    }
  }
  return { count, skipped };
}

export function LegacyRecords() {
  const say = useSay();
  const [source, setSource] = useState(originals);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<{ count: number; skipped: number } | 'error' | null>(null);
  if (!source) return null;
  const close = () => {
    writePref(CHOICE_KEY, true);
    setSource(null);
  };
  const upload = async () => {
    setBusy(true);
    try {
      const result = await uploadLocal(source);
      writePref(CHOICE_KEY, true);
      setStatus(result);
    } catch {
      setStatus('error');
    } finally {
      savedRecordsChanged.dispatchEvent(new Event('seeds'));
      savedRecordsChanged.dispatchEvent(new Event('profiles'));
      setBusy(false);
    }
  };
  const finished = status !== null && status !== 'error';
  return <div className="legacy-records" role="region" aria-label={say(ui('records.import'))}>
    {!finished && <span>{say(ui('records.import'))}</span>}
    {status === 'error' && <span role="alert">{say(ui('records.writeError'))}</span>}
    {finished && <span role="status">{say(ui('records.imported', { count: status.count }))}
      {status.skipped > 0 && ` ${say(ui('records.skipped', { count: status.skipped }))}`}</span>}
    {!finished && <button type="button" className="small-btn" disabled={busy} onClick={() => void upload()}>{say(ui('records.upload'))}</button>}
    <button type="button" className="small-btn" onClick={() => saveFile('hot-step-tiers-local-records.json', JSON.stringify({
      workflows: source.workflows.raw, desk: source.desk.raw,
    }, null, 2))}>{say(ui('records.backup'))}</button>
    <button type="button" className="small-btn" disabled={busy} onClick={close}>{say(ui(finished ? 'records.close' : 'records.keepLocal'))}</button>
  </div>;
}
