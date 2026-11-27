import { savedProfiles } from '../../../../skin-api';
import { defineService } from '../../app/register/services.ts';
import { recordName, sameRecordName } from '../../app/services/record-names.ts';

const profileName = (name: string) => {
  const safe = recordName(name, 100);
  if (!safe) throw new Error('Enter a profile name.');
  return safe;
};

export function registerProfiles(): void {
  defineService('profiles', {
    kind: 'server',
    list: async engine => (await savedProfiles.list(engine)).profiles,
    async save(engine, profile, replace = false) {
      const name = profileName(profile.name);
      const { profiles } = await savedProfiles.list(engine);
      const existing = profiles.find(p => sameRecordName(p.name, name));
      if (existing && !replace) throw new Error('A saved profile already uses that name.');
      if (!existing && replace) throw new Error('The profile was removed in another window.');
      await savedProfiles.save(engine, existing?.name ?? name, profile.data);
    },
    async rename(engine, name, newName) {
      const safe = profileName(newName);
      if (safe !== name) await savedProfiles.rename(engine, name, safe);
    },
    remove: savedProfiles.remove,
  });
}
