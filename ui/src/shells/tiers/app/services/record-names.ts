/** Match the Classic routes' on-disk names before comparing or creating records. */
/** The REST routes strip these filename characters and control codes. */
const stripControl = (text: string): string =>
  Array.from(text, (ch) => (ch.charCodeAt(0) < 0x20 ? '_' : ch)).join('');

export const recordName = (name: string, max: number): string =>
  stripControl(name.trim()).replace(/[<>:"/\\|?*]/g, '_').slice(0, max).trim();

export const sameRecordName = (left: string, right: string): boolean =>
  left.toLowerCase() === right.toLowerCase();
