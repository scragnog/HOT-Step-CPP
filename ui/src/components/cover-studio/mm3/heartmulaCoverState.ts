export const MULACOVER_PACK = { name: 'MuLaCover', license: 'CC BY-NC 4.0' } as const;
export type HeartmulaCoverTags = Record<'topic' | 'genre' | 'instrument' | 'mood', string>;
export const EMPTY_HEARTMULA_TAGS: HeartmulaCoverTags = { topic: '', genre: '', instrument: '', mood: '' };
export const validHeartmulaTags = (tags: HeartmulaCoverTags) => Object.values(tags).every(value => value.length <= 512 && !/[[\];\r\n]/.test(value));
export const hasHeartmulaTags = (tags: HeartmulaCoverTags) => Object.values(tags).some(value => value.trim());
export const copyHeartmulaTags = (tags: HeartmulaCoverTags): HeartmulaCoverTags => ({ topic: tags.topic, genre: tags.genre, instrument: tags.instrument, mood: tags.mood });
export function heartmulaTagInputs<T extends object>(input: T, pool: readonly HeartmulaCoverTags[]) {
  return pool.map(tags => ({ ...structuredClone(input), heartmulaTags: copyHeartmulaTags(tags) }));
}
