/** Standalone uses the desk's simulated records. The host supplies the server list by name. */
export interface SeedRecord {
  name: string;
  seed: number;
  description: string;
  tags: string[];
  favorite: boolean;
}

export function sharedSeedNumber(value: unknown): number | null {
  if (typeof value !== 'number' && typeof value !== 'string') return null;
  if (typeof value === 'string' && !/^\d+$/.test(value)) return null;
  const seed = Number(value);
  return Number.isSafeInteger(seed) && seed >= 0 ? seed : null;
}

export type SeedsService = { kind: 'local' } | {
  kind: 'server';
  list(): Promise<SeedRecord[]>;
  save(record: SeedRecord, previous?: SeedRecord): Promise<void>;
  remove(name: string): Promise<void>;
  favorite(name: string, value: boolean): Promise<void>;
};
