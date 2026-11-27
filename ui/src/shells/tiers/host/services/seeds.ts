import { savedSeeds } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import { recordName, sameRecordName } from '../../app/services/record-names.ts';
import type { SeedRecord } from '../../app/services/seeds.ts';

async function list(): Promise<SeedRecord[]> {
  const { seeds } = await savedSeeds.list();
  return seeds.flatMap(({ seed, name, description, tags, favorite }) =>
    seed !== null && Number.isSafeInteger(seed) && seed >= 0
      ? [{ name, seed, description, tags, favorite }] : []);
}

const find = (rows: SeedRecord[], name: string) => rows.find(row => sameRecordName(row.name, name));
const sameData = (a: SeedRecord, b: SeedRecord) =>
  a.seed === b.seed && a.description === b.description && JSON.stringify(a.tags) === JSON.stringify(b.tags);

async function setFavorite(record: SeedRecord, desired: boolean): Promise<void> {
  if (record.favorite === desired) return;
  if (await savedSeeds.toggleFavorite(record.name) !== desired) {
    throw new Error('The favorite changed in another window. Try again.');
  }
}

let pending = Promise.resolve();
function serialize(write: () => Promise<void>): Promise<void> {
  const result = pending.then(write);
  pending = result.catch(() => {});
  return result;
}

export function registerSeeds(): void {
  defineService('seeds', {
    kind: 'server',
    list,
    save: (record, previous) => serialize(async () => {
      const name = recordName(record.name, 200);
      if (!name || name.startsWith('_')) throw new Error('Enter a seed name that does not start with an underscore.');
      const rows = await list();
      const original = previous && find(rows, previous.name);
      const target = find(rows, name);
      const sameFile = !!original && original === target;
      if (sameFile && original.name !== name) throw new Error('Use a name that differs by more than letter case.');
      if (previous && original && !sameData(original, previous)) throw new Error('The seed changed in another window. Reopen the form and try again.');
      if (previous && !original && !target) throw new Error('The seed was removed in another window.');
      if (target && !sameFile && !(previous && sameData(target, record))) throw new Error('A saved seed already uses that name.');

      // The seed API has no rename. Confirm the replacement and its favorite before removing the original.
      const saved = { ...record, name: target?.name ?? name };
      if (!target || sameFile) {
        const { name, seed, description, tags } = saved;
        await savedSeeds.save({ name, seed, description, tags });
      }
      await setFavorite({ ...saved, favorite: target?.favorite ?? false }, original?.favorite ?? record.favorite);
      if (original && !sameFile) await savedSeeds.remove(original.name);
    }),
    favorite: (name, value) => serialize(async () => {
      const row = find(await list(), name);
      if (!row) throw new Error('The seed was removed in another window.');
      await setFavorite(row, value);
    }),
    remove: name => serialize(() => savedSeeds.remove(name)),
  });
}
