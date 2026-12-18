// yue2Stages.ts — the server-owned YuE2 stage selection.
//
// Values rather than types, kept out of `types.ts` (which holds only shapes) so
// that module stays under the project's 400-line budget. `types.ts` re-exports
// these names, so no importer moved.

/** Stage selection and display order for the server-owned YuE2 operation. */
export const YUE2_STAGES = ['latents', 'codes', 'sheet', 'stems', 'align', 'nar', 'ar'] as const;
export type Yue2StageKey = (typeof YUE2_STAGES)[number];
/** A stage that is off is never started, even if its output is missing. */
export type Yue2StageSet = Record<Yue2StageKey, boolean>;
export const YUE2_ALL_STAGES: Yue2StageSet = {
  latents: true,
  codes: true,
  sheet: true,
  stems: true,
  align: true,
  nar: true,
  ar: true,
};
