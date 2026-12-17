// barKeys.ts — the bar's section ids and the store fields it reads itself.
//
// Every other section component selects its own params; these two are the ones
// the bar's headers need before a section is opened (the LM on/off switch and
// the post-processing switch live in the headers).

export type SectionId = 'models' | 'adapters' | 'generation' | 'lm' | 'postprocessing' | null;

// Fields this bar reads itself; every section component selects its own.
export const BAR_KEYS = [
  'skipLm',
  'setSkipLm',
  'postProcessingEnabled',
  'setPostProcessingEnabled',
] as const;
