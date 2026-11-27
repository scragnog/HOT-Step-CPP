import type { EngineId } from '../../definitions/types.ts';

export interface ProfileRecord {
  name: string;
  data: Record<string, unknown>;
}

/** Standalone keeps the concept's simulated workflows and revisions. */
export type ProfilesService = { kind: 'local' } | {
  kind: 'server';
  list(engine: EngineId): Promise<ProfileRecord[]>;
  save(engine: EngineId, profile: ProfileRecord, replace?: boolean): Promise<void>;
  rename(engine: EngineId, name: string, newName: string): Promise<void>;
  remove(engine: EngineId, name: string): Promise<void>;
};
