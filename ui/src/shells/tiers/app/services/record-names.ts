/** Match the Classic routes' on-disk names before comparing or creating records. */
// eslint-disable-next-line no-control-regex -- The REST routes strip these filename characters.
export const recordName = (name: string, max: number): string => name.trim().replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').slice(0, max).trim();

export const sameRecordName = (left: string, right: string): boolean =>
  left.toLowerCase() === right.toLowerCase();
