/** baseModels.ts — which DiT checkpoints are pristine bases.
 *
 *  A stem build must start from an unmodified base: a fine-tune would colour
 *  the separated tracks. Stem Builder and Stem Studio each carried their own
 *  copy of this filter, so the two lists could drift apart. */

const BASE_PREFIXES = ['acestep-v15-base-', 'acestep-v15-xl-base-'];

export function baseDitModels(ditModels: string[]): string[] {
  return ditModels.filter((model) =>
    BASE_PREFIXES.some((prefix) => model.toLowerCase().startsWith(prefix)),
  );
}
